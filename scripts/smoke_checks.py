"""Offline-compatible functional checks. Fixture data never enters research reports."""
import json
import tempfile
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from src.workflow.data import timestamps,clean,resample,features
from src.workflow.metrics import constrain,score
from src.workflow.inference import load_bundle,predict_frame,energy_summaries
from src.workflow.schema import classify


def main():
    checked=[]
    def passed(name):checked.append(name);print('PASS',name)
    ts=timestamps(pd.Series(['43100','2018-07-15 00:00:00','bad']))
    assert ts.notna().tolist()==[True,True,False];passed('mixed serial and ISO timestamps')
    frame=pd.DataFrame({'Date_Time':pd.date_range('2020',periods=300,freq='min'),'Usage_kW':1.,'Ref_WM_kW':.2})
    sampled=resample(clean(frame),'5min')
    assert np.isclose(sampled.Usage_kW.sum()/12,5);passed('energy-preserving complete-bin resampling')
    x=features(sampled.Usage_kW)
    altered=sampled.Usage_kW.copy();altered.iloc[25:]=999
    pd.testing.assert_frame_equal(x.iloc[:25],features(altered).iloc[:25]);passed('feature causality')
    assert not any('Ref_WM' in c for c in x);passed('aggregate-only feature schema')
    gap=frame.drop(index=range(30,60))
    g=resample(clean(gap),'5min')
    assert g.Usage_kW.isna().sum()>=6;passed('gaps remain missing')
    assert classify('Ref_WM_kW')[1]=='combined' and classify('LR_kW')[1]=='circuit';passed('conservative target semantics')
    p,r=constrain([[-1,5],[3,4],[0,0]],[2,3,0])
    np.testing.assert_allclose(p.sum(axis=1)+r,[2,3,0]);assert (p>=0).all();passed('joint physical projection and residual')
    assert score(np.zeros(4),np.zeros(4),1/12)['nde'] is None;passed('zero-safe metrics')
    valid=x.dropna()
    model=DummyRegressor(strategy='constant',constant=.2).fit(valid,np.ones(len(valid)))
    b={'models':{'fixture':model},'metadata':{'status':'frozen','frequency':'5min','features':list(valid.columns),'targets':['fixture']}}
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)
        joblib.dump(b,path/'bundle.joblib');(path/'manifest.json').write_text(json.dumps(b['metadata']))
        b=load_bundle(path);passed('trusted bundle serialization roundtrip')
        pred=predict_frame(frame[['Date_Time','Usage_kW']],b)
        assert len(pred)>0 and len(pred.columns)==3
        np.testing.assert_allclose(pred.fixture+pred.unassigned_kw,pred.Usage_kW);passed('aggregate-only inference')
        daily,summary=energy_summaries(pred,'5min')
        assert np.isclose(summary.loc['fixture','kWh'],pred.fixture.sum()/12);passed('exported energy summaries')
        invalid=frame.copy();invalid.loc[5,'Usage_kW']=-1
        try:predict_frame(invalid,b)
        except ValueError:pass
        else:raise AssertionError('Negative input accepted')
        passed('invalid upload rejection')
    print(f'{len(checked)} functional smoke checks passed using test fixtures only.')


if __name__=='__main__':main()
