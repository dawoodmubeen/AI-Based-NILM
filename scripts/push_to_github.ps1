param(
    [string]$RepositoryUrl = 'https://github.com/dawoodmubeen/AI-Based-NILM.git',
    [string]$Branch = 'feature/complete-colab-pipeline'
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $projectRoot
try {
    if (-not (Test-Path -LiteralPath '.git')) {
        throw 'Run this script from a Git clone of the repository, not an extracted ZIP.'
    }
    $remote = git remote get-url origin
    if ($LASTEXITCODE -ne 0 -or $remote.Trim() -ne $RepositoryUrl) {
        throw 'Origin URL differs from the expected repository. Review it before pushing.'
    }
    $currentBranch = git branch --show-current
    if ($currentBranch.Trim() -ne $Branch) { throw "Checkout $Branch first." }
    python scripts/validate_notebooks.py
    if ($LASTEXITCODE -ne 0) { throw 'Notebook validation failed.' }
    python -m pytest -q
    if ($LASTEXITCODE -ne 0) { throw 'Tests failed.' }
    # Explicit source-only paths; never stage raw household CSVs or Drive outputs.
    git add -- src/workflow app tests scripts notebooks/00_colab_launcher.ipynb notebooks/00_data_acquisition.ipynb notebooks/01_dataset_understanding.ipynb notebooks/02_exploratory_data_analysis.ipynb notebooks/03_preprocessing_feature_engineering.ipynb notebooks/04_baseline_models.ipynb notebooks/05_model_training.ipynb notebooks/06_cross_household_evaluation.ipynb notebooks/07_final_model_selection.ipynb notebooks/08_model_explainability.ipynb notebooks/09_deployment_preparation.ipynb notebooks/10_research_report.ipynb notebooks/11_streamlit_deployment.ipynb docs .github/workflows/workflow-tests.yml .gitignore README.md requirements.txt requirements-workflow.txt requirements-colab.txt requirements-dev.txt runtime.txt pytest.ini
    if ($LASTEXITCODE -ne 0) { throw 'Staging failed.' }
    $staged = @(git diff --cached --name-only)
    if ($staged | Where-Object { $_ -match '(^|/)(House\d+\.csv|secrets\.toml|\.env)$|\.(pem|key)$|(^|/)outputs/' }) {
        throw 'Review staged data or secret paths before committing.'
    }
    if ($staged.Count -gt 0) {
        git commit -m 'Add complete reproducible Colab NILM workflow and Streamlit handoff'
        if ($LASTEXITCODE -ne 0) { throw 'Commit failed.' }
    }
    git push -u origin $Branch
    if ($LASTEXITCODE -ne 0) { throw 'Push failed. Check GitHub authentication.' }
} finally { Pop-Location }
