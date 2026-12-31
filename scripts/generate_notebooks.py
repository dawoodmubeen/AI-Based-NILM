"""Generate clean, output-free Colab interfaces using only the Python standard library."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BRANCH='feature/complete-colab-pipeline'


def markdown(text):
    return {'cell_type':'markdown','metadata':{},'source':text.splitlines(keepends=True)}


def code(text):
    return {'cell_type':'code','execution_count':None,'outputs':[],'metadata':{},'source':text.splitlines(keepends=True)}


BOOTSTRAP='''# Mount Drive and checkout the exact branch containing these notebooks.
from google.colab import drive
drive.mount('/content/drive')
import os, sys, subprocess
from pathlib import Path
REPO_URL = 'https://github.com/dawoodmubeen/AI-Based-NILM.git'
BRANCH = 'feature/complete-colab-pipeline'
REPO_DIR = Path('/content/AI-Based-NILM-workflow')
if not (REPO_DIR / '.git').exists():
    subprocess.run(['git','clone','--branch',BRANCH,REPO_URL,str(REPO_DIR)],check=True)
else:
    if subprocess.check_output(['git','status','--porcelain'],cwd=REPO_DIR,text=True).strip():
        raise RuntimeError('Checkout has local edits. Save them before updating.')
    subprocess.run(['git','fetch','origin',BRANCH],cwd=REPO_DIR,check=True)
    subprocess.run(['git','checkout',BRANCH],cwd=REPO_DIR,check=True)
    subprocess.run(['git','merge','--ff-only','origin/'+BRANCH],cwd=REPO_DIR,check=True)
os.chdir(REPO_DIR)
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0,str(REPO_DIR))
DRIVE_ROOT = Path('/content/drive/MyDrive/NILM-Project')
os.environ['NILM_DATA_DIR'] = str(DRIVE_ROOT / 'raw_data_csv')
# Keep this value identical across all notebooks in one immutable experiment.
# Use a new folder name if you change inputs, target mapping or settings.
RUN_NAME = 'workflow_v1'
os.environ['NILM_OUTPUT_DIR'] = str(DRIVE_ROOT / 'outputs' / RUN_NAME)
print('Git commit:',subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
print('Data:',os.environ['NILM_DATA_DIR'])
print('Outputs:',os.environ['NILM_OUTPUT_DIR'])
'''

INSTALL='''# Install before importing the project. If Colab requests a runtime restart,
# restart once, then rerun the mount/setup and import cells.
import subprocess, sys
subprocess.run([sys.executable,'-m','pip','install','-q','-r','requirements-colab.txt'],check=True)
'''

IMPORT='''from src.workflow.pipeline import run
from src.workflow.config import output_dir, data_dir
from IPython.display import display
'''


def save(name,title,cells):
    all_cells=[markdown('# '+title+'\n\nRun cells in order. Outputs and checkpoints go to Google Drive. This notebook contains no precomputed results. CPU is sufficient.\n'),code(BOOTSTRAP),code(INSTALL),code(IMPORT)]+cells
    notebook={'nbformat':4,'nbformat_minor':5,
              'metadata':{'colab':{'name':name},'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.12'}},
              'cells':all_cells}
    for i,cell in enumerate(notebook['cells']):cell['id']=f'cell-{i:03d}'
    dest=ROOT/'notebooks'/name
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(notebook,indent=2)+'\n',encoding='utf-8')


save('00_data_acquisition.ipynb','00 — Environment and Google Sheets acquisition',[
    code("run('setup')"),
    markdown('If all 42 CSVs already exist in Drive, leave DOWNLOAD_FROM_SHEETS=False. Otherwise enable it. Multi-tab Sheets require explicit choices. Google access is read-only; original spreadsheets are never modified.'),
    code('''DOWNLOAD_FROM_SHEETS = False
WORKSHEET_CHOICES = {}  # Example: {'House1': 'Sheet1'} after inspecting the error listing tabs.
if DOWNLOAD_FROM_SHEETS:
    from google.colab import auth
    import google.auth
    from googleapiclient.discovery import build
    from src.workflow.acquisition import acquire
    auth.authenticate_user()
    credentials,_ = google.auth.default(scopes=[
        'https://www.googleapis.com/auth/drive.readonly',
        'https://www.googleapis.com/auth/spreadsheets.readonly'])
    drive_api=build('drive','v3',credentials=credentials,cache_discovery=False)
    sheets_api=build('sheets','v4',credentials=credentials,cache_discovery=False)
    acquire(drive_api,sheets_api,WORKSHEET_CHOICES)
from src.workflow.data import household_files
files=household_files()
assert len(files)==42 and all(p.stat().st_size>0 for p in files)
print('Verified 42 nonempty household files. Notebook 01 performs content validation.')
'''),
    code("subprocess.run([sys.executable,'-m','pytest','-q'],check=True)")])

save('00_colab_launcher.ipynb','00 — Master Colab launcher',[
    markdown('Run notebooks 00_data_acquisition through 11_streamlit_deployment in filename order. Each notebook works in a fresh Colab runtime. The optional batch runner below resumes completed phases after you have acquired data, approved mappings and chosen settings. It deliberately stops at prerequisites rather than inventing labels.'),
    code("run('setup')"),
    code('''# Open a phase directly from GitHub in Colab.
from IPython.display import Markdown
for name in [
    '00_data_acquisition','01_dataset_understanding','02_exploratory_data_analysis',
    '03_preprocessing_feature_engineering','04_baseline_models','05_model_training',
    '06_cross_household_evaluation','07_final_model_selection','08_model_explainability',
    '09_deployment_preparation','10_research_report','11_streamlit_deployment']:
    display(Markdown(f'- [{name}](https://colab.research.google.com/github/dawoodmubeen/AI-Based-NILM/blob/{BRANCH}/notebooks/{name}.ipynb)'))
'''),
    code('''RUN_BATCH = False
if RUN_BATCH:
    # Never batch past human review unless completed in notebooks 01 and 03.
    from src.workflow.data import household_files, approved_mappings
    household_files(); approved_mappings()
    for stage in ['understand','eda','preprocess','baselines','train','loho','select','evaluate','explain','report']:
        checkpoint=output_dir()/f'completed/{stage}.json'
        if checkpoint.exists():
            print('Completed phase, skipping:',stage)
        else:
            display(run(stage))
    print('Use notebook 09 to explicitly choose and export deployment targets.')
''')])

save('01_dataset_understanding.ipynb','01 — Dataset inventory and target review',[
    code("houses,columns=run('understand')\ndisplay(houses)\ndisplay(columns)"),
    markdown('Inspect the mapping report. Confirm power units from the dataset source and inspect each target column. Explicitly list reviewed (house,column) pairs below; no target is auto-approved. Use disjoint_group only for a set of mutually exclusive channels that can safely be summed. Mixed/circuit targets retain their names and types.'),
    code('''import json
path=output_dir()/'inventory/target_review.json'
review=json.loads(path.read_text())
display(review)
'''),
    code('''# EDIT AFTER REVIEW. Example pairs show syntax only; do not approve blindly.
CONFIRM_UNITS_KW = False
APPROVED_PAIRS = []  # [('House1','Kitchen_kW'), ...]
DISJOINT_GROUP = ''  # Optional, only after verifying all approved targets do not overlap.
SAVE_REVIEW = False
if SAVE_REVIEW:
    from src.workflow.config import write_json
    pairs=set(map(tuple,APPROVED_PAIRS))
    known={(r['house'],r['column']) for r in review['mappings']}
    assert pairs <= known, 'Unknown mapping pair'
    review['units_confirmed']=CONFIRM_UNITS_KW
    for row in review['mappings']:
        row['approved']=(row['house'],row['column']) in pairs
        row['disjoint_group']=DISJOINT_GROUP if row['approved'] else ''
    write_json(path,review)
    print('Saved explicit review:',path)
'''),
    code('''assert len(houses)==42
from src.workflow.data import approved_mappings
approved=approved_mappings()
display(approved)
print('Approved target mappings:',len(approved))
''')])

save('02_exploratory_data_analysis.ipynb','02 — All-household exploratory analysis',[
    code("summary=run('eda')\ndisplay(summary)"),
    code('''from IPython.display import Image
display(Image(filename=str(output_dir()/'eda/household_comparison.png')))
assert len(list((output_dir()/'eda').glob('House*_daily_kwh.csv')))==42
print('Inspect per-household figures, hourly/weekly/monthly tables and eda/report.md before continuing.')
''')])

save('03_preprocessing_feature_engineering.ipynb','03 — Causal preprocessing and interval audit',[
    markdown('Review all interval energy differences. Default 5min is provisional. Choose settings before any training; use a fresh RUN_NAME for a later change. Native data is assumed kW only after notebook 01 confirmation.'),
    code('''from src.workflow.config import Settings,save_settings,load_settings
# Change before your first preprocessing run if required.
FREQUENCY='5min'
settings=Settings(frequency=FREQUENCY)
save_settings(settings)
display(settings)
audit=run('preprocess')
display(audit)
'''),
    code('''import pandas as pd
splits=pd.read_csv(output_dir()/'processed/splits.csv')
display(splits)
for house,group in splits.groupby('house'):
    bounds={r.split:(pd.Timestamp(r.start),pd.Timestamp(r.end)) for r in group.itertuples()}
    assert bounds['train'][1]<bounds['validation'][0]<bounds['test'][0]
assert len(list((output_dir()/'processed').glob('House*.pkl')))==42
subprocess.run([sys.executable,'-m','pytest','-q'],check=True)
''')])

save('04_baseline_models.ipynb','04 — Baseline comparisons',[
    markdown('Zero, mean and proportional models fit training data only. Appliance persistence is not valid for aggregate-only deployment, so it is not silently used.'),
    code("results=run('baselines')\ndisplay(results)\nassert set(results.model)=={'zero','mean','proportional'}")])

save('05_model_training.ipynb','05 — Classical models and MLP',[
    markdown('Eight model families use identical target-specific splits. Models checkpoint individually on Drive. Large 42-house studies can take hours. Python tracemalloc is reported separately from native library memory; it is not total RAM usage. Neural TCN/LSTM and third-party boosting are deferred until benchmark evidence justifies their cost.'),
    code("results=run('train')\ndisplay(results)\nassert results.groupby('target').model.nunique().eq(8).all()")])

save('06_cross_household_evaluation.ipynb','06 — Strict unseen-household evaluation',[
    markdown('Each held household is completely excluded from fit and family selection. Selection runs on remaining households’ validation partitions; the held household final 20% is evaluated. Checkpoints resume per fold. This is the most expensive notebook.'),
    code("results=run('loho')\ndisplay(results)\nassert all(r.house not in r.training_houses for r in results.itertuples())"),
    code("print((output_dir()/'loho/macro_mae_confidence.json').read_text())\nprint('Inspect loho/exclusions.csv for unavailable targets and insufficient households.')")])

save('07_final_model_selection.ipynb','07 — Validation selection and frozen test evaluation',[
    markdown('Models are selected on validation MAE, with size as a tiebreaker. Ridge tuning uses chronological training folds. Test errors are measured only after selection; do not rerun selection based on test outcomes.'),
    code("registry=run('select')\ndisplay(registry)"),
    code("metrics=run('evaluate')\ndisplay(metrics)\nassert {'raw','projected_individual'} <= set(metrics.kind)")])

save('08_model_explainability.ipynb','08 — Validation permutation importance',[
    code("importance=run('explain')\ndisplay(importance.sort_values('increase_mae',ascending=False))\nassert not importance.empty"),
    markdown('Importance is descriptive and affected by correlated causal lags. Do not interpret these rankings as causal appliance effects.')])

save('09_deployment_preparation.ipynb','09 — Export a trusted frozen model bundle',[
    markdown('Choose targets explicitly. Exporting more than one requires a shared reviewed disjoint_group. Exported estimates are projected to aggregate and include unassigned residual. Only operator-trusted joblib artifacts may be installed.'),
    code('''import json
registry=json.loads((output_dir()/'selected/registry.json').read_text())
display(registry)
DEPLOY_TARGETS=[]  # EDIT: one or more reviewed names from registry, e.g. ['water_pump']
assert DEPLOY_TARGETS, 'Choose DEPLOY_TARGETS from the registry after reviewing semantics and LOHO results'
from src.workflow.pipeline import deployment
manifest=deployment(DEPLOY_TARGETS)
display(manifest)
'''),
    code('''from src.workflow.inference import load_bundle,predict_frame
from src.workflow.data import household_files
import pandas as pd
bundle=load_bundle(output_dir()/'deployment')
# Actual aggregate input, not ground-truth target features.
sample=pd.read_csv(household_files()[0],usecols=['Date_Time','Usage_kW'],nrows=10000)
predictions=predict_frame(sample,bundle)
display(predictions.head())
assert (predictions[DEPLOY_TARGETS].sum(axis=1)<=predictions.Usage_kW+1e-9).all()
assert (predictions[DEPLOY_TARGETS]>=0).all().all()
from google.colab import files
files.download(str(output_dir()/'deployment_bundle.zip'))
''')])

save('10_research_report.ipynb','10 — Assemble measured research results',[
    code("from IPython.display import Markdown\npath=run('report')\ndisplay(Markdown(path.read_text()))"),
    markdown('Review the actual findings, add interpretation and verified literature citations, then write the thesis and presentation. The generated report never fills missing experiments with invented metrics.'),
    code("from google.colab import files\nfiles.download(str(path))")])

save('11_streamlit_deployment.ipynb','11 — Streamlit deployment handoff',[
    markdown('1. Download deployment_bundle.zip from notebook 09.\n2. Put bundle.joblib and manifest.json in models/deployment/ in the same GitHub branch. Do not upload raw data.\n3. Run the local smoke check below after installing the bundle.\n4. In Streamlit Community Cloud choose this repo and branch, entry point app/streamlit_app.py and Python 3.12. Dependencies come from root requirements.txt.\n5. Test an actual aggregate-only CSV and invalid uploads; verify downloads and observed-hours coverage.\n\nPrivate Google Drive files are not automatically available in Streamlit Cloud. Source delivery does not deploy the app or train its model.'),
    code('''# Validate the Drive export without committing anything from Colab.
from src.workflow.inference import load_bundle
bundle=load_bundle(output_dir()/'deployment')
print('Bundle ready:',bundle['metadata']['targets'])
print('Local app command: python -m streamlit run app/streamlit_app.py')
subprocess.run([sys.executable,'-m','pytest','-q'],check=True)
''')])

print('Generated 13 clean Colab notebooks.')
