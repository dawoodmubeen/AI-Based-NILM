import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from .config import Settings
from .data import clean, resample, features, timestamps
from .metrics import constrain


def load_bundle(directory):
    """Load only operator-installed trusted artifacts; never accept user pickle uploads."""
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    if manifest.get('status') != 'frozen':
        raise ValueError('Deployment bundle is not frozen')
    bundle = joblib.load(directory / 'bundle.joblib')
    if bundle['metadata'] != manifest:
        raise ValueError('Artifact metadata does not match manifest')
    import sklearn
    if manifest.get('sklearn_version',sklearn.__version__) != sklearn.__version__:
        raise ValueError('scikit-learn version differs from training; install the pinned training version')
    return bundle


def predict_frame(frame, bundle):
    if not {'Date_Time', 'Usage_kW'}.issubset(frame.columns):
        raise ValueError('CSV must contain Date_Time and Usage_kW')
    df = frame[['Date_Time', 'Usage_kW']].copy()
    df['Date_Time'] = timestamps(df.Date_Time)
    df['Usage_kW'] = pd.to_numeric(df.Usage_kW, errors='coerce')
    if df.isna().any().any() or not np.isfinite(df.Usage_kW).all() or (df.Usage_kW < 0).any():
        raise ValueError('Input contains invalid timestamps, missing, nonfinite or negative power')
    if df.Date_Time.duplicated().any():
        raise ValueError('Input contains duplicate timestamps')
    metadata = bundle['metadata']
    series = resample(clean(df), metadata['frequency']).Usage_kW
    x = features(series).dropna()
    if x.empty:
        raise ValueError('Insufficient continuous history: provide at least 13 complete sampling bins')
    if list(x.columns) != metadata['features']:
        raise ValueError('Feature schema does not match the frozen model')
    names = metadata['targets']
    raw = np.column_stack([bundle['models'][name].predict(x) for name in names])
    projected, residual = constrain(raw, series.loc[x.index].to_numpy())
    out = pd.DataFrame(projected, index=x.index, columns=names)
    out['Usage_kW'] = series.loc[x.index]
    out['unassigned_kw'] = residual
    out.index.name = 'Date_Time'
    out.attrs['input_rows'] = len(frame)
    out.attrs['warmup_or_missing_bins'] = len(series)-len(out)
    return out


def energy_summaries(predictions, frequency):
    hours = pd.Timedelta(frequency).total_seconds()/3600
    daily = predictions.resample('D').sum(min_count=1)*hours
    daily['observed_hours'] = predictions.Usage_kW.resample('D').count()*hours
    summary = (predictions.sum()*hours).rename('kWh').to_frame()
    return daily, summary
