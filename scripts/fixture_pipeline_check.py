"""Small fixture-only end-to-end check. Does not touch private household inputs."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from src.workflow import data,pipeline
from src.workflow.config import Settings,save_settings,write_json
from src.workflow.inference import load_bundle,predict_frame


def main():
    with tempfile.TemporaryDirectory() as directory:
        root=Path(directory);raw=root/'fixture-input';out=root/'fixture-output';raw.mkdir()
        os.environ['NILM_DATA_DIR']=str(raw);os.environ['NILM_OUTPUT_DIR']=str(out)
        paths=[]
        for h in range(1,4):
            t=np.arange(1200)
            aggregate=1+h*.1+.2*np.sin(t/70)
            pd.DataFrame({'Date_Time':pd.date_range('2020',periods=len(t),freq='min'),
                          'Usage_kW':aggregate,'Refrigerator_kW':aggregate*.2}).to_csv(raw/f'House{h}.csv',index=False)
            paths.append(raw/f'House{h}.csv')
        # Explicitly limit this functional test to three synthetic houses.
        original_data,original_pipeline=data.household_files,pipeline.household_files
        data.household_files=lambda strict=True:paths
        pipeline.household_files=lambda strict=True:paths
        try:
            save_settings(Settings(min_target_rows=10,max_train_rows_per_house=200))
            pipeline.setup();pipeline.understand()
            path=out/'inventory/target_review.json';review=json.loads(path.read_text())
            review['units_confirmed']=True
            for row in review['mappings']:row['approved']=True
            write_json(path,review)
            pipeline.eda();pipeline.preprocess();pipeline.experiment(True);pipeline.experiment()
            loho=pipeline.loho()
            assert len(loho)==3 and all(r.house not in r.training_houses for r in loho.itertuples())
            pipeline.select();metrics=pipeline.evaluate();pipeline.explain()
            assert not metrics.empty
            pipeline.deployment(['refrigerator'])
            bundle=load_bundle(out/'deployment')
            result=predict_frame(pd.read_csv(paths[0])[['Date_Time','Usage_kW']],bundle)
            assert len(result)>0
            assert pipeline.report().is_file()
            print('PASS fixture-only pipeline: inventory, EDA, preprocessing, baselines, eight model families, three LOHO folds, selection, evaluation, explainability, joint export and inference.')
        finally:
            data.household_files=original_data;pipeline.household_files=original_pipeline


if __name__=='__main__':main()
