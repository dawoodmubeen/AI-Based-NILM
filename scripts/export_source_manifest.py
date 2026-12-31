"""Emit only the explicit new workflow source set for atomic GitHub tree upload."""
import json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
files=set()
for directory in ['src/workflow','tests','scripts','docs']:
    for path in (root/directory).rglob('*'):
        if path.is_file() and path.suffix in ('.py','.md','.txt','.ps1') and '__pycache__' not in path.parts:
            files.add(path)
for pattern in ['00_colab_launcher','00_data_acquisition','01_dataset_understanding','02_exploratory_data_analysis',
                '03_preprocessing_feature_engineering','04_baseline_models','05_model_training','06_cross_household_evaluation',
                '07_final_model_selection','08_model_explainability','09_deployment_preparation','10_research_report','11_streamlit_deployment']:
    files.add(root/'notebooks'/f'{pattern}.ipynb')
for name in ['src/__init__.py','README.md','.gitignore','requirements.txt','requirements-workflow.txt','requirements-colab.txt',
             'requirements-dev.txt','runtime.txt','pytest.ini','app/streamlit_app.py','.github/workflows/workflow-tests.yml']:
    files.add(root/name)
entries=[]
for path in sorted(files):
    assert path.is_file(),path
    entries.append({'path':path.relative_to(root).as_posix(),'mode':'100644','type':'blob','content':path.read_text(encoding='utf-8-sig')})
print(json.dumps(entries))
