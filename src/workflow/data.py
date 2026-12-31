import json
from pathlib import Path
import numpy as np
import pandas as pd
from .config import data_dir, output_dir, write_json
from .schema import classify


def timestamps(values):
    numeric = pd.to_numeric(values, errors='coerce')
    is_serial = numeric.between(20000, 80000)
    result = pd.to_datetime(values.where(~is_serial), errors='coerce', format='mixed')
    result.loc[is_serial] = pd.to_datetime(numeric[is_serial], unit='D', origin='1899-12-30')
    return result


def load_csv(path):
    df = pd.read_csv(path)
    if not {'Date_Time', 'Usage_kW'}.issubset(df.columns):
        raise ValueError(f'{path}: required columns Date_Time and Usage_kW missing')
    df['Date_Time'] = timestamps(df['Date_Time'])
    for c in df.columns.difference(['Date_Time']):
        df[c] = pd.to_numeric(df[c], errors='coerce').replace([np.inf, -np.inf], np.nan)
    return df


def household_files(strict=True):
    expected = [data_dir() / f'House{i}.csv' for i in range(1, 43)]
    missing = [p.name for p in expected if not p.is_file()]
    if strict and missing:
        raise FileNotFoundError(f'Missing household files: {missing}. Run notebook 00 or copy CSVs to {data_dir()}')
    return [p for p in expected if p.is_file()]


def inventory(strict=True):
    rows, columns = [], []
    for path in household_files(strict):
        df = load_csv(path)
        raw = pd.read_csv(path, dtype=str)
        ts = df.Date_Time.dropna().sort_values()
        dt = ts.diff().dt.total_seconds()
        seconds = float(dt[dt > 0].median()) if (dt > 0).any() else None
        rows.append(dict(house=path.stem, rows=len(df), columns=len(df.columns),
                         start=str(ts.min()), end=str(ts.max()), sampling_seconds=seconds,
                         invalid_timestamps=int(df.Date_Time.isna().sum()),
                         duplicate_timestamps=int(df.Date_Time.dropna().duplicated().sum()),
                         interruptions=int((dt > seconds * 3).sum()) if seconds else 0))
        for c in df.columns.difference(['Date_Time']):
            target, kind = classify(c)
            columns.append(dict(house=path.stem, column=c, target=target, kind=kind,
                                missing=int(raw[c].isna().sum()),
                                invalid_numeric=int((raw[c].notna() & df[c].isna()).sum()),
                                negative=int((df[c] < 0).sum()), zero=int((df[c] == 0).sum()),
                                valid=int(df[c].notna().sum())))
    dest = output_dir() / 'inventory'
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(dest / 'households.csv', index=False)
    col = pd.DataFrame(columns)
    col.to_csv(dest / 'columns.csv', index=False)
    col.pivot_table(index='house', columns='target', values='valid', aggfunc='sum').to_csv(dest / 'availability.csv')
    # Require human confirmation of semantics, units and overlap before modeling.
    review = dest / 'target_review.json'
    if not review.exists():
        write_json(review, {'units': 'kW', 'units_confirmed': False,
                           'mappings': [{**r, 'approved': False, 'disjoint_group': '', 'notes': ''}
                                        for r in col[['house', 'column', 'target', 'kind']].to_dict('records')
                                        if r['kind'] not in ('aggregate', 'ambiguous')]})
    return pd.DataFrame(rows), col


def approved_mappings():
    path = output_dir() / 'inventory/target_review.json'
    review = json.loads(path.read_text())
    if review.get('units') != 'kW' or not review.get('units_confirmed'):
        raise ValueError(f'Confirm kW units and target semantics in {path} first')
    mappings = [r for r in review['mappings'] if r.get('approved')]
    if not mappings:
        raise ValueError('No reviewed targets approved. Inspect inventory/columns.csv first.')
    pairs = [(r['house'], r['target']) for r in mappings]
    if len(pairs) != len(set(pairs)):
        raise ValueError('Multiple columns mapped to one target in one house; explicit aggregation is required')
    for r in mappings:
        if r['kind'] in ('aggregate', 'ambiguous') or r['column'] == 'Usage_kW':
            raise ValueError('Aggregate or ambiguous targets cannot be approved')
    semantics = {}
    for r in mappings:
        semantics.setdefault(r['target'], set()).add(r['kind'])
    if any(len(v) > 1 for v in semantics.values()):
        raise ValueError('Target semantics differ across houses')
    return mappings


def clean(df):
    """Documented modeling policy: invalid/negative -> missing; duplicates -> mean."""
    df = df.dropna(subset=['Date_Time']).set_index('Date_Time').sort_index()
    df = df.mask(df < 0)
    return df.groupby(level=0).mean()


def resample(df, frequency):
    # A bin is usable only with >=80% of its expected samples. Never bridge gaps.
    step = df.index.to_series().diff().dt.total_seconds()
    source_seconds = step[step > 0].median()
    bin_seconds = pd.Timedelta(frequency).total_seconds()
    if not np.isfinite(source_seconds) or source_seconds > bin_seconds:
        raise ValueError('Requested interval finer than observed sampling, or insufficient timestamps')
    expected = max(1, round(bin_seconds / source_seconds))
    grouped = df.resample(frequency, label='right', closed='left')
    return grouped.mean().where(grouped.count() >= np.ceil(expected * .8))


def features(aggregate):
    """Only current/past aggregate and clock values. Input must be a regular grid."""
    x = pd.DataFrame({'aggregate_kw': aggregate})
    for lag in (1, 2, 3, 6, 12):
        x[f'lag_{lag}'] = aggregate.shift(lag)
    x['difference'] = aggregate.diff()
    for w in (3, 6, 12):
        roll = aggregate.rolling(w, min_periods=w)
        for stat in ('mean', 'std', 'min', 'max'):
            x[f'{stat}_{w}'] = getattr(roll, stat)()
    hour = aggregate.index.hour + aggregate.index.minute / 60
    day = aggregate.index.dayofweek
    x['hour_sin'], x['hour_cos'] = np.sin(2*np.pi*hour/24), np.cos(2*np.pi*hour/24)
    x['day_sin'], x['day_cos'] = np.sin(2*np.pi*day/7), np.cos(2*np.pi*day/7)
    x['month'], x['weekend'] = aggregate.index.month, (day >= 5).astype(int)
    return x


def prepare_house(path, settings):
    raw = clean(load_csv(path))
    frame = resample(raw, settings.frequency)
    return frame, features(frame.Usage_kW)
