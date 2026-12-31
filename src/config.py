"""
config.py
---------
Cross-platform path configuration for local execution, Google Colab
(with Google Drive), and Streamlit Community Cloud.

Environment Variables:
  NILM_DATA_DIR   : Directory containing raw PRECON House*.csv files.
                    Defaults to PROJECT_ROOT locally.
  NILM_OUTPUT_DIR : Base directory for models/, reports/, dataset/processed/,
                    and checkpoints/. Defaults to PROJECT_ROOT locally.
"""

import os
from pathlib import Path


PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]


def get_data_dir() -> Path:
    """Return directory containing raw PRECON House*.csv files."""
    env_val = os.environ.get("NILM_DATA_DIR", "").strip()
    return Path(env_val).expanduser().resolve() if env_val else PROJECT_ROOT


def get_output_dir() -> Path:
    """Return base directory for generated artifacts, reports, and checkpoints."""
    env_val = os.environ.get("NILM_OUTPUT_DIR", "").strip()
    return Path(env_val).expanduser().resolve() if env_val else PROJECT_ROOT


def get_house_csv(house_id: str) -> Path:
    """Resolve path to a household CSV (e.g. 'House31' -> House31.csv)."""
    fname = house_id if house_id.endswith(".csv") else f"{house_id}.csv"
    data_dir = get_data_dir()
    direct = data_dir / fname
    if direct.exists():
        return direct
    raw_sub = data_dir / "dataset" / "raw" / fname
    if raw_sub.exists():
        return raw_sub
    return direct


def get_models_dir() -> Path:
    """Return directory for trained model artifacts."""
    return get_output_dir() / "models"


def get_reports_dir() -> Path:
    """Return directory for generated reports and tables."""
    return get_output_dir() / "reports"


def get_checkpoints_dir() -> Path:
    """Return directory for incremental experiment checkpoints."""
    return get_output_dir() / "checkpoints"
