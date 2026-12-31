import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class Proportional(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        self.ratio_ = float(np.sum(y)/max(np.sum(X['aggregate_kw']), 1e-12))
        return self

    def predict(self, X):
        return X['aggregate_kw'].to_numpy()*self.ratio_


def candidates(seed=42, baselines=False):
    if baselines:
        return {'mean': DummyRegressor(), 'zero': DummyRegressor(strategy='constant', constant=0),
                'proportional': Proportional()}
    return {
        'linear': LinearRegression(),
        'ridge': make_pipeline(StandardScaler(), Ridge(alpha=1)),
        'random_forest': RandomForestRegressor(n_estimators=80, max_depth=16, min_samples_leaf=5, n_jobs=-1, random_state=seed),
        'extra_trees': ExtraTreesRegressor(n_estimators=80, max_depth=16, min_samples_leaf=5, n_jobs=-1, random_state=seed),
        'knn': make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=10, n_jobs=-1)),
        'gradient_boosting': GradientBoostingRegressor(n_estimators=80, max_depth=3, random_state=seed),
        'hist_gradient_boosting': HistGradientBoostingRegressor(max_iter=100, random_state=seed),
        'mlp': make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64,32), max_iter=150,
                                                          shuffle=False, early_stopping=False, random_state=seed)),
    }
