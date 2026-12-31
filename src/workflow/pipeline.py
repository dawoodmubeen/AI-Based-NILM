"""Phase entry points used by every notebook. Outputs live under NILM_OUTPUT_DIR."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import shutil
import time
import tracemalloc
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from .config import Settings, data_dir, output_dir, load_settings, save_settings, write_json
from .data import inventory, household_files, load_csv, clean, resample, features, approved_mappings, prepare_house
from .models import candidates
from .metrics import score, constrain, macro_confidence


def save_table(name, rows):
    path = output_dir()/name
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def markdown_table(frame):
    # Avoid optional rendering dependencies in report generation.
    def cell(value):
        return str(value).replace('|','/').replace('\n',' ')
    header='| '+' | '.join(map(cell,frame.columns))+' |'
    divider='| '+' | '.join('---' for _ in frame.columns)+' |'
    body=['| '+' | '.join(map(cell,row))+' |' for row in frame.itertuples(index=False,name=None)]
    return '\n'.join([header,divider]+body)


def setup():
    output_dir().mkdir(parents=True, exist_ok=True)
    if not (output_dir()/'settings.json').exists():
        save_settings(Settings())
    environment = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                       sklearn=sklearn.__version__, settings=asdict(load_settings()),
                       data_dir=str(data_dir()), output_dir=str(output_dir()))
    import subprocess
    try:
        environment['git_commit']=subprocess.check_output(['git','rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):
        environment['git_commit']='unavailable in exported source'
    write_json(output_dir()/'environment.json', environment)
    print(json.dumps(environment, indent=2))
    return environment


def understand():
    houses, cols = inventory()
    print(houses.to_string(index=False))
    print('Review inventory/target_review.json before preprocessing. No target is auto-approved.')
    return houses, cols


def eda():
    import matplotlib.pyplot as plt
    dest = output_dir()/'eda'
    dest.mkdir(parents=True, exist_ok=True)
    summaries, quality = [], []
    for path in household_files():
        original = load_csv(path)
        df = clean(original)
        seconds = df.index.to_series().diff().dt.total_seconds()
        step = seconds[seconds > 0].median()
        # Integrate only valid native intervals; do not fill measurement interruptions.
        duration = df.index.to_series().shift(-1).sub(df.index.to_series()).dt.total_seconds()/3600
        duration = duration.where((duration > 0) & (duration <= step*1.5/3600))
        for c in df:
            s = df[c]
            summaries.append(dict(house=path.stem, column=c, mean=s.mean(), median=s.median(), std=s.std(),
                                  minimum=s.min(), maximum=s.max(), observed_kwh=(s*duration).sum(min_count=1),
                                  observed_hours=duration[s.notna()].sum()))
        daily = df.mul(duration, axis=0).resample('D').sum(min_count=1)
        daily.to_csv(dest/f'{path.stem}_daily_kwh.csv')
        df.groupby(df.index.hour).mean().to_csv(dest/f'{path.stem}_hourly_kw.csv')
        df.groupby(df.index.dayofweek).mean().to_csv(dest/f'{path.stem}_weekly_kw.csv')
        df.groupby(df.index.month).mean().to_csv(dest/f'{path.stem}_monthly_kw.csv')
        df.corr().to_csv(dest/f'{path.stem}_correlations.csv')
        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        df.resample('D').mean().plot(ax=axes[0,0], title='Daily mean power (kW)')
        daily.Usage_kW.plot(ax=axes[0,1], title='Daily observed aggregate energy (kWh)')
        df.groupby(df.index.hour).mean().plot(ax=axes[1,0], title='Hourly profile (kW)')
        df.isna().resample('D').mean().plot(ax=axes[1,1], title='Missing fraction')
        fig.tight_layout(); fig.savefig(dest/f'{path.stem}.png'); plt.close(fig)
        fig, ax = plt.subplots(figsize=(12,5))
        df.plot.box(ax=ax, rot=90, showfliers=False, title='Power distributions (outliers retained in data)')
        fig.tight_layout(); fig.savefig(dest/f'{path.stem}_boxplot.png'); plt.close(fig)
    save_table('eda/summary.csv', summaries)
    summary = pd.DataFrame(summaries)
    agg = summary[summary.column == 'Usage_kW']
    fig, ax = plt.subplots(figsize=(14,4))
    agg.set_index('house')['mean'].plot.bar(ax=ax,title='Household mean aggregate power (kW)')
    fig.tight_layout(); fig.savefig(dest/'household_comparison.png'); plt.close(fig)
    (dest/'report.md').write_text(
        '# EDA findings\n\n'+markdown_table(summary)+
        '\n\nEnergy covers observed native intervals only; long gaps and the final interval are excluded. '
        'Duplicates are averaged and invalid/negative readings masked for analysis. Original CSVs are unchanged. '
        'Compare the inventory to inspect all rejected values. Correlation does not establish causation. '
        'Room/circuit channels may overlap; contribution sums are not assumed to be exhaustive.\n', encoding='utf-8')
    return summary


def preprocess():
    settings = load_settings()
    mappings = approved_mappings()
    input_snapshot=[{'name':p.name,'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in household_files()]
    metadata_path=output_dir()/'processed/metadata.json'
    proposed={'settings':asdict(settings),'mappings':mappings,'input_snapshot':input_snapshot}
    if metadata_path.exists():
        previous=json.loads(metadata_path.read_text())
        if any(previous.get(k)!=v for k,v in proposed.items()):
            raise ValueError('Inputs, settings or mapping changed. Choose a fresh RUN_NAME/output directory to avoid stale checkpoints.')
    dest = output_dir()/'processed'
    dest.mkdir(parents=True, exist_ok=True)
    audit, splits = [], []
    for path in household_files():
        raw = clean(load_csv(path))
        for frequency in ('1min','5min','15min'):
            try:
                result = resample(raw, frequency)
            except ValueError as exc:
                audit.append(dict(house=path.stem, frequency=frequency, error=str(exc)))
                continue
            step = raw.index.to_series().diff().dt.total_seconds().median()/3600
            native_kwh = raw.Usage_kW.sum(min_count=1)*step
            resampled_kwh = result.Usage_kW.sum(min_count=1)*pd.Timedelta(frequency).total_seconds()/3600
            audit.append(dict(house=path.stem, frequency=frequency, native_observed_kwh=native_kwh,
                              resampled_observed_kwh=resampled_kwh,
                              relative_difference=(resampled_kwh-native_kwh)/native_kwh if native_kwh else np.nan,
                              valid_bins=int(result.Usage_kW.notna().sum()), total_bins=len(result)))
        frame = resample(raw, settings.frequency)
        x = features(frame.Usage_kW)
        n = len(frame)
        a, b = int(n*settings.train_fraction), int(n*(settings.train_fraction+settings.validation_fraction))
        labels = np.full(n, 'test', dtype=object)
        labels[:a], labels[a:b] = 'train', 'validation'
        table = x.copy()
        table['split'] = labels
        for r in [r for r in mappings if r['house'] == path.stem]:
            table['target__'+r['target']] = frame[r['column']]
        table.to_pickle(dest/f'{path.stem}.pkl')
        for split in ('train','validation','test'):
            idx = table.index[table.split == split]
            splits.append(dict(house=path.stem, split=split, start=str(idx.min()), end=str(idx.max()), rows=len(idx)))
    save_table('processed/resampling_audit.csv', audit)
    save_table('processed/splits.csv', splits)
    write_json(dest/'metadata.json', {**proposed,
                                     'policy':'No imputation; >=80% bin coverage; right-edge causal bins; warmup dropped per target'})
    return pd.DataFrame(audit)


def datasets():
    settings = load_settings()
    metadata = json.loads((output_dir()/'processed/metadata.json').read_text())
    if metadata['settings'] != asdict(settings) or metadata['mappings'] != approved_mappings():
        raise ValueError('Settings or target review changed. Rerun notebook 03 and use a fresh output folder for experiments.')
    current=[{'name':p.name,'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in household_files()]
    if current!=metadata['input_snapshot']:
        raise ValueError('Raw data changed since preprocessing. Use a new output run folder.')
    return {p.stem: pd.read_pickle(p) for p in sorted((output_dir()/'processed').glob('House*.pkl'))}


def target_data(tables, target, split, houses=None, cap=False):
    parts = []
    settings = load_settings()
    for house, table in tables.items():
        col = 'target__'+target
        if (houses is not None and house not in houses) or col not in table:
            continue
        selected = table[table.split == split].drop(columns=[c for c in table if c.startswith('target__') and c != col]).dropna()
        if len(selected) < settings.min_target_rows:
            continue
        if cap and len(selected) > settings.max_train_rows_per_house:
            # Uniform deterministic chronological subsample; not favorable time selection.
            selected = selected.iloc[np.linspace(0,len(selected)-1,settings.max_train_rows_per_house,dtype=int)]
        selected = selected.assign(house=house)
        parts.append(selected)
    if not parts:
        raise ValueError(f'No eligible rows for {target}/{split}')
    data = pd.concat(parts)
    x = data.drop(columns=[col,'split','house'])
    return x, data[col], data.house


def experiment(baselines=False):
    settings, tables = load_settings(), datasets()
    hours = pd.Timedelta(settings.frequency).total_seconds()/3600
    targets = sorted({c[8:] for t in tables.values() for c in t if c.startswith('target__')})
    root = output_dir()/('baselines' if baselines else 'experiments')
    root.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for target in targets:
        x, y, houses = target_data(tables, target, 'train', cap=True)
        xv, yv, hv = target_data(tables, target, 'validation')
        for name, model in candidates(settings.seed, baselines).items():
            dest = root/target/name
            result_path = dest/'validation.json'
            if result_path.exists() and (dest/'model.joblib').exists():
                all_rows.append(json.loads(result_path.read_text()))
                continue
            dest.mkdir(parents=True, exist_ok=True)
            tracemalloc.start(); start = time.perf_counter()
            model.fit(x,y)
            fit_seconds = time.perf_counter()-start
            _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
            start = time.perf_counter(); pred = model.predict(xv); latency = (time.perf_counter()-start)/len(xv)
            # Score each household independently; aggregate means, never row-weighted selection.
            per_house = [score(yv.to_numpy()[hv.to_numpy()==h], pred[hv.to_numpy()==h], hours) for h in sorted(hv.unique())]
            result = dict(target=target, model=name, validation_macro_mae=float(np.mean([r['mae'] for r in per_house])),
                          fit_seconds=fit_seconds, python_peak_bytes=peak, seconds_per_prediction=latency,
                          training_houses=sorted(houses.unique()), training_rows=len(x), validation_houses=sorted(hv.unique()),
                          settings=asdict(settings), features=list(x.columns), tuning='fixed initial parameters; chronological ridge search in selection')
            joblib.dump(model, dest/'model.joblib', compress=3)
            result['artifact_bytes'] = (dest/'model.joblib').stat().st_size
            write_json(result_path, result)
            save_table(str(dest.relative_to(output_dir())/'per_house.csv'), per_house)
            all_rows.append(result)
            print(target, name, result['validation_macro_mae'])
    save_table(str(root.relative_to(output_dir())/'comparison.csv'), all_rows)
    return pd.DataFrame(all_rows)


def loho():
    settings, tables = load_settings(), datasets()
    comparison = pd.read_csv(output_dir()/'experiments/comparison.csv')
    rows, exclusions = [], []
    hours = pd.Timedelta(settings.frequency).total_seconds()/3600
    for target in comparison.target.unique():
        # Selection uses training-house chronological validation inside every fold.
        eligible = []
        for house in tables:
            try:
                for split in ('train','validation','test'):
                    target_data(tables,target,split,[house])
                eligible.append(house)
            except ValueError as exc:
                exclusions.append(dict(target=target,house=house,reason=str(exc)))
        for held in eligible:
            train_houses = [h for h in eligible if h != held]
            if len(train_houses) < settings.min_training_houses:
                exclusions.append(dict(target=target,house=held,reason='Insufficient other training households'))
                continue
            checkpoint = output_dir()/f'loho/{target}/{held}.json'
            if checkpoint.exists():
                rows.append(json.loads(checkpoint.read_text())); continue
            x,y,_ = target_data(tables,target,'train',train_houses,cap=True)
            xv,yv,hv = target_data(tables,target,'validation',train_houses)
            xt,yt,_ = target_data(tables,target,'test',[held])
            best, best_loss, best_name = None, float('inf'), None
            # All families evaluated without observing the held-out household labels.
            for name, model in {**candidates(settings.seed,True),**candidates(settings.seed)}.items():
                model.fit(x,y); p = model.predict(xv)
                loss = np.mean([np.abs(yv.to_numpy()[hv.to_numpy()==h]-p[hv.to_numpy()==h]).mean() for h in hv.unique()])
                if loss < best_loss:
                    best, best_loss, best_name = model, loss, name
            p = best.predict(xt)
            raw = score(yt,p,hours)
            clipped,_ = constrain(p,xt.aggregate_kw.to_numpy())
            result = dict(target=target,house=held,selected_model=best_name,training_houses=train_houses,
                          **raw, projected_mae=score(yt,clipped[:,0],hours)['mae'],
                          evaluation='strict unseen household; held household final chronological 20%')
            write_json(checkpoint,result); rows.append(result)
            print('LOHO', target, held, raw['mae'])
    save_table('loho/results.csv',rows)
    save_table('loho/exclusions.csv',exclusions)
    summary = {t: macro_confidence([r['mae'] for r in rows if r['target']==t],settings.seed)
               for t in sorted({r['target'] for r in rows})}
    write_json(output_dir()/'loho/macro_mae_confidence.json',summary)
    if not rows:
        raise ValueError('No valid LOHO folds; inspect loho/exclusions.csv and target eligibility')
    return pd.DataFrame(rows)


def select():
    settings, tables = load_settings(), datasets()
    comparisons = pd.concat([pd.read_csv(output_dir()/f'{folder}/comparison.csv') for folder in ('baselines','experiments')])
    loho_results = pd.read_csv(output_dir()/'loho/results.csv')
    registry = []
    for target in comparisons.target.unique():
        ranked = comparisons[comparisons.target==target].sort_values(['validation_macro_mae','artifact_bytes'])
        best = ranked.iloc[0]
        source = 'baselines' if best.model in candidates(baselines=True) else 'experiments'
        model = joblib.load(output_dir()/f'{source}/{target}/{best.model}/model.joblib')
        x,y,h = target_data(tables,target,'train',cap=True)
        # Optional tuning entirely within one training household chronological folds.
        # Its held validation must beat the existing winner to replace it.
        first = sorted(h.unique())[0]
        mask = h.to_numpy()==first
        tune = GridSearchCV(candidates(settings.seed)['ridge'], {'ridge__alpha':[.1,1,10,100]},
                            cv=TimeSeriesSplit(n_splits=3,gap=12), scoring='neg_mean_absolute_error', n_jobs=1)
        tune.fit(x.iloc[np.flatnonzero(mask)],y.iloc[np.flatnonzero(mask)])
        tuned = clone(tune.best_estimator_).fit(x,y)
        xv,yv,hv = target_data(tables,target,'validation')
        pv = tuned.predict(xv)
        tuned_loss = np.mean([np.abs(yv.to_numpy()[hv.to_numpy()==house]-pv[hv.to_numpy()==house]).mean() for house in hv.unique()])
        selected_name = best.model
        if tuned_loss < best.validation_macro_mae:
            model, selected_name = tuned, 'tuned_ridge'
        dest = output_dir()/f'selected/{target}'
        dest.mkdir(parents=True,exist_ok=True)
        joblib.dump(model,dest/'model.joblib',compress=3)
        fold = loho_results[loho_results.target==target]
        registry.append(dict(target=target,model=selected_name,features=list(x.columns),training_houses=sorted(h.unique()),
                             frequency=settings.frequency,validation_mae=float(min(tuned_loss,best.validation_macro_mae)),
                             loho_macro_mae=float(fold.mae.mean()) if len(fold) else None,
                             loho_note='Nested family-selection procedure; not a score for the exact final fitted artifact',
                             artifact=str(dest/'model.joblib'),tuning_parameters=tune.best_params_,
                             version='1', status='selected_on_validation'))
    write_json(output_dir()/'selected/registry.json',registry)
    return registry


def evaluate():
    import matplotlib.pyplot as plt
    settings,tables = load_settings(),datasets()
    registry = json.loads((output_dir()/'selected/registry.json').read_text())
    hours = pd.Timedelta(settings.frequency).total_seconds()/3600
    rows = []
    for item in registry:
        target=item['target']
        model=joblib.load(output_dir()/f'selected/{target}/model.joblib')
        x,y,h=target_data(tables,target,'test')
        p=model.predict(x); projected,_=constrain(p,x.aggregate_kw.to_numpy())
        for house in sorted(h.unique()):
            mask=h.to_numpy()==house
            for kind,pred in [('raw',p),('projected_individual',projected[:,0])]:
                rows.append(dict(target=target,house=house,kind=kind,**score(y.to_numpy()[mask],pred[mask],hours)))
        dest=output_dir()/f'evaluation/{target}'
        dest.mkdir(parents=True,exist_ok=True)
        fig,axes=plt.subplots(1,3,figsize=(15,4))
        n=min(1000,len(y)); axes[0].plot(y.to_numpy()[:n],label='Actual'); axes[0].plot(p[:n],label='Predicted'); axes[0].legend()
        axes[1].scatter(y.iloc[::max(1,len(y)//1000)],p[::max(1,len(y)//1000)],s=2)
        axes[1].set(xlabel='Actual kW',ylabel='Predicted kW')
        axes[2].hist(y.to_numpy()-p,bins=60); axes[2].set_title('Raw residuals (kW)')
        fig.tight_layout();fig.savefig(dest/'diagnostics.png');plt.close(fig)
    save_table('evaluation/test_metrics.csv',rows)
    return pd.DataFrame(rows)


def explain():
    tables=datasets();rows=[]
    registry=json.loads((output_dir()/'selected/registry.json').read_text())
    for item in registry:
        model=joblib.load(output_dir()/f'selected/{item["target"]}/model.joblib')
        x,y,_=target_data(tables,item['target'],'validation')
        step=max(1,len(x)//2000); x,y=x.iloc[::step],y.iloc[::step]
        result=permutation_importance(model,x,y,scoring='neg_mean_absolute_error',n_repeats=5,random_state=42,n_jobs=1)
        for f,m,s in zip(x.columns,result.importances_mean,result.importances_std):
            rows.append(dict(target=item['target'],feature=f,increase_mae=float(m),std=float(s)))
    save_table('explainability/permutation_importance.csv',rows)
    return pd.DataFrame(rows)


def deployment(targets=None):
    """Export reviewed disjoint targets only; no fitting or model selection here."""
    settings=load_settings()
    registry=json.loads((output_dir()/'selected/registry.json').read_text())
    metrics=pd.read_csv(output_dir()/'evaluation/test_metrics.csv')
    targets=targets or [r['target'] for r in registry]
    mappings=approved_mappings()
    chosen=[r for r in registry if r['target'] in targets]
    if not chosen or set(targets)!={r['target'] for r in chosen}:
        raise ValueError('Unknown or empty deployment target set')
    if len(chosen)>1:
        # Operator certifies that all exported channels are pairwise disjoint.
        groups={r.get('disjoint_group','') for r in mappings if r['target'] in targets}
        if len(groups)!=1 or '' in groups:
            raise ValueError('Multiple outputs require a single reviewed nonempty disjoint_group on all selected mappings')
    dest=output_dir()/'deployment';dest.mkdir(parents=True,exist_ok=True)
    metadata=dict(status='frozen',version='1',frequency=settings.frequency,features=chosen[0]['features'],
                  targets=[r['target'] for r in chosen],registry=chosen,
                  target_semantics={r['target']:r['kind'] for r in mappings if r['target'] in targets},
                  sklearn_version=sklearn.__version__,numpy_version=np.__version__,
                  postprocessing='nonnegative radial scaling to aggregate; unassigned residual is not an appliance',
                  test_metrics=metrics[metrics.target.isin(targets)].replace({np.nan:None}).to_dict('records'),
                  limitations=['Observational estimates; not billing measurements','Only reviewed targets supported',
                               'LOHO evaluates a nested selection procedure, not a refitted frozen artifact',
                               'Warmup and missing bins excluded; energy covers predicted intervals only'])
    models={r['target']:joblib.load(output_dir()/f'selected/{r["target"]}/model.joblib') for r in chosen}
    joint_rows=[]
    for house,table in datasets().items():
        columns=['target__'+t for t in targets]
        if not set(columns)<=set(table):
            continue
        shared=table[table.split=='test'].drop(columns=[c for c in table if c.startswith('target__') and c not in columns]).dropna()
        if len(shared)<settings.min_target_rows:
            continue
        x=shared[metadata['features']]
        raw=np.column_stack([models[t].predict(x) for t in targets])
        projected,_=constrain(raw,x.aggregate_kw.to_numpy())
        for i,t in enumerate(targets):
            for label,pred in [('raw',raw[:,i]),('projected_joint',projected[:,i])]:
                joint_rows.append(dict(target=t,house=house,kind=label,
                                       **score(shared['target__'+t],pred,pd.Timedelta(settings.frequency).total_seconds()/3600)))
    if not joint_rows:
        raise ValueError('No common test rows for selected deployment targets; export a smaller set')
    save_table('deployment/joint_test_metrics.csv',joint_rows)
    metadata['joint_test_metrics']=joint_rows
    joblib.dump({'metadata':metadata,'models':models},dest/'bundle.joblib',compress=3)
    write_json(dest/'manifest.json',metadata)
    shutil.make_archive(str(output_dir()/'deployment_bundle'),'zip',dest)
    print('Exported',dest,'Download deployment_bundle.zip and install its two files in models/deployment/.')
    return metadata


def report():
    dest=output_dir()/'final_report.md'
    sections=['# AI-Based NILM: generated experimental report',
              'Results below come only from saved run outputs. Read docs/methodology.md for metric definitions and limitations.']
    for title,path in [('Dataset inventory','inventory/households.csv'),('Resampling audit','processed/resampling_audit.csv'),
                       ('Baseline validation','baselines/comparison.csv'),('Model validation','experiments/comparison.csv'),
                       ('Unseen household evaluation','loho/results.csv'),('Frozen test evaluation','evaluation/test_metrics.csv'),
                       ('Explainability','explainability/permutation_importance.csv')]:
        file=output_dir()/path
        sections.append('## '+title+'\n\n'+(markdown_table(pd.read_csv(file)) if file.exists() else 'Not run; no result claimed.'))
    sections.append('## Discussion\n\nReview target availability, missingness, fold exclusions and raw versus projected errors. '
                    'Energy comparisons cover observed bins only. Household bootstrap confidence intervals appear in loho/macro_mae_confidence.json. '
                    'Record interpretation and conclusions after inspecting actual results. No accuracy claim is prewritten.')
    dest.write_text('\n\n'.join(sections),encoding='utf-8')
    return dest


STAGES={'setup':setup,'understand':understand,'eda':eda,'preprocess':preprocess,
        'baselines':lambda:experiment(True),'train':experiment,'loho':loho,'select':select,
        'evaluate':evaluate,'explain':explain,'deployment':deployment,'report':report}


def run(stage):
    result=STAGES[stage]()
    write_json(output_dir()/f'completed/{stage}.json',{'stage':stage,'completed_at':pd.Timestamp.now(tz='UTC').isoformat()})
    return result


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=STAGES)
    run(parser.parse_args().stage)
