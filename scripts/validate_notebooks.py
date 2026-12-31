"""Validate all new notebook structures and compile code without Colab access."""
import ast
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
names=['00_colab_launcher','00_data_acquisition','01_dataset_understanding','02_exploratory_data_analysis',
       '03_preprocessing_feature_engineering','04_baseline_models','05_model_training','06_cross_household_evaluation',
       '07_final_model_selection','08_model_explainability','09_deployment_preparation','10_research_report','11_streamlit_deployment']
for name in names:
    path=root/'notebooks'/f'{name}.ipynb'
    notebook=json.loads(path.read_text(encoding='utf-8'))
    assert notebook['nbformat']==4 and len(notebook['cells'])>=5
    try:
        import nbformat
    except ImportError:
        nbformat=None
    if nbformat:nbformat.validate(nbformat.from_dict(notebook))
    for cell in notebook['cells']:
        if cell['cell_type']=='code':
            assert cell['outputs']==[] and cell['execution_count'] is None
            ast.parse(''.join(cell['source']),filename=str(path))
print(f'Validated structure and code syntax for {len(names)} notebooks.')
