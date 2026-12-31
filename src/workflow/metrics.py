import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def score(actual, predicted, interval_hours):
    a, p = np.asarray(actual), np.asarray(predicted)
    if not len(a) or not np.isfinite(a).all() or not np.isfinite(p).all():
        raise ValueError('Metrics require nonempty finite pairs')
    energy_a, energy_p = a.sum()*interval_hours, p.sum()*interval_hours
    denominator = np.square(a).sum()
    nonzero = np.abs(a) > .01
    return dict(mae=float(mean_absolute_error(a, p)), rmse=float(np.sqrt(mean_squared_error(a, p))),
                r2=float(r2_score(a, p)) if len(a)>1 and np.var(a)>0 else None,
                mape_nonzero=float(np.mean(np.abs((a[nonzero]-p[nonzero])/a[nonzero]))*100) if nonzero.any() else None,
                mape_coverage=float(nonzero.mean()), nde=float(np.square(a-p).sum()/denominator) if denominator else None,
                actual_kwh=float(energy_a), predicted_kwh=float(energy_p),
                energy_error_kwh=float(energy_p-energy_a),
                relative_energy_error=float(abs(energy_p-energy_a)/energy_a) if energy_a else None,
                evaluated_rows=len(a))


def constrain(predictions, aggregate):
    p = np.asarray(predictions, dtype=float)
    if p.ndim == 1:
        p = p[:, None]
    a = np.asarray(aggregate, dtype=float)
    if not np.isfinite(p).all() or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError('Physical projection requires finite predictions and nonnegative aggregate')
    p = np.maximum(p, 0)
    total = p.sum(axis=1)
    factor = np.minimum(1, np.divide(a, total, out=np.ones_like(a), where=total>0))
    p *= factor[:, None]
    return p, np.maximum(0, a-p.sum(axis=1))


def macro_confidence(rows, seed=42):
    """Bootstrap households, never autocorrelated individual time samples."""
    values = np.asarray(rows, dtype=float)
    if len(values) < 3:
        return {'mean': float(values.mean()), 'lower': None, 'upper': None, 'houses': len(values)}
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, (2000, len(values)), replace=True).mean(axis=1)
    return dict(mean=float(values.mean()), lower=float(np.quantile(draws, .025)),
                upper=float(np.quantile(draws, .975)), houses=len(values))
