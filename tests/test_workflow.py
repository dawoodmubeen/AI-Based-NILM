"""Synthetic fixtures test correctness only, never reported as household results."""
import json
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from src.workflow.config import Settings
from src.workflow.data import timestamps,clean,resample,features,load_csv
from src.workflow.schema import classify
from src.workflow.metrics import constrain,score
from src.workflow.inference import predict_frame,energy_summaries,load_bundle
from src.workflow.acquisition import column_letter,request


def frame(n=120):
    return pd.DataFrame({'Date_Time':pd.date_range('2020-01-01',periods=n,freq='min'),
                         'Usage_kW':np.linspace(1,2,n),'Refrigerator_kW':np.full(n,.2)})


def test_serial_and_iso_dates():
    result=timestamps(pd.Series(['43100','2018-07-15 00:00:00','bad']))
    assert result.notna().tolist()==[True,True,False]
    assert result.iloc[1]==pd.Timestamp('2018-07-15')


def test_load_missing_and_invalid(tmp_path):
    path=tmp_path/'data.csv';frame().to_csv(path,index=False)
    assert len(load_csv(path))==120
    pd.DataFrame({'bad':[1]}).to_csv(path,index=False)
    with pytest.raises(ValueError):load_csv(path)


def test_cleaning_duplicates_and_negatives():
    df=frame();df.loc[1,'Date_Time']=df.loc[0,'Date_Time'];df.loc[5,'Usage_kW']=-1
    result=clean(df)
    assert result.index.is_unique
    assert len(result)==119
    assert result.Usage_kW.isna().sum()==1


def test_resampling_energy_and_gap():
    df=frame();df['Usage_kW']=1
    result=resample(clean(df),'5min')
    assert result.Usage_kW.sum()*5/60==pytest.approx(2)
    df=df.drop(index=range(30,60));result=resample(clean(df),'5min')
    assert result.Usage_kW.isna().sum()>=6
    assert features(result.Usage_kW).loc['2020-01-01 01:00'].isna().any()


def test_feature_causality_and_no_target_leakage():
    df=resample(clean(frame()),'5min');before=features(df.Usage_kW)
    altered=df.Usage_kW.copy();altered.iloc[17:]=10000
    pd.testing.assert_frame_equal(before.iloc[:17],features(altered).iloc[:17])
    assert not any('Refrigerator' in c for c in before)
    assert before.iloc[:12].isna().any(axis=1).all()


def test_target_semantics():
    assert classify('Ref_WM_kW')[1]=='combined'
    assert classify('AC_UPS_kW')[1]=='combined'
    assert classify('LR_kW')[1]=='circuit'
    assert classify('unknown_kW')[1]=='ambiguous'


def test_projection():
    predictions,residual=constrain([[-1,4],[3,5],[0,0]],[2,3,0])
    assert (predictions>=0).all()
    np.testing.assert_allclose(predictions.sum(axis=1)+residual,[2,3,0])
    assert (predictions.sum(axis=1)<=np.array([2,3,0])+1e-12).all()


def test_metric_zero_denominators():
    result=score(np.zeros(5),np.zeros(5),1/12)
    assert result['mae']==0 and result['nde'] is None and result['mape_nonzero'] is None


def bundle():
    df=frame(300);x=features(resample(clean(df),'5min').Usage_kW).dropna()
    model=DummyRegressor(strategy='constant',constant=.4).fit(x,np.ones(len(x)))
    return {'models':{'test_target':model},'metadata':{'frequency':'5min','features':list(x.columns),'targets':['test_target']}}


def test_inference_aggregate_only_and_energy():
    result=predict_frame(frame(300)[['Date_Time','Usage_kW']],bundle())
    assert result.shape[1]==3 and result.shape[0]>0
    np.testing.assert_allclose(result.test_target+result.unassigned_kw,result.Usage_kW)
    daily,summary=energy_summaries(result,'5min')
    assert summary.loc['test_target','kWh']==pytest.approx(result.test_target.sum()/12)


def test_bad_uploads():
    df=frame(300);df.loc[5,'Usage_kW']=-1
    with pytest.raises(ValueError):predict_frame(df,bundle())
    with pytest.raises(ValueError):predict_frame(frame(5),bundle())
    df=frame(300);df.loc[1,'Date_Time']=df.loc[0,'Date_Time']
    with pytest.raises(ValueError):predict_frame(df,bundle())


def test_bundle_roundtrip(tmp_path):
    import joblib
    b=bundle();b['metadata']['status']='frozen'
    (tmp_path/'manifest.json').write_text(json.dumps(b['metadata']))
    joblib.dump(b,tmp_path/'bundle.joblib')
    assert load_bundle(tmp_path)['metadata']['status']=='frozen'


def test_settings_and_sheet_columns():
    with pytest.raises(ValueError):Settings(frequency='10s')
    with pytest.raises(ValueError):Settings(train_fraction=.9,validation_fraction=.4)
    assert [column_letter(n) for n in [1,26,27,702]]==['A','Z','AA','ZZ']


def test_api_nonretryable_error():
    class Call:
        def execute(self):raise ValueError('bad request')
    with pytest.raises(ValueError):request(Call())


def test_chronological_target_separation(monkeypatch,tmp_path):
    from src.workflow.pipeline import target_data
    monkeypatch.setenv('NILM_OUTPUT_DIR',str(tmp_path))
    (tmp_path/'settings.json').write_text(json.dumps({'min_target_rows':2}))
    index=pd.date_range('2020',periods=20,freq='5min')
    table=pd.DataFrame({'aggregate_kw':1.,'target__test':.2,'split':['train']*12+['validation']*4+['test']*4},index=index)
    x,y,_=target_data({'House1':table},'test','train')
    xt,yt,_=target_data({'House1':table},'test','test')
    assert x.index.max()<xt.index.min()
    assert not set(x.columns)&{'split','house','target__test'}
