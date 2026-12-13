"""Gaussian process surrogate for observed electrolyte measurements."""
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class GPRSurrogate:
    def __init__(self, seed=0):
        kernel = ConstantKernel() * Matern(length_scale=5, nu=2.5) + WhiteKernel(0.1)
        self.pipeline = Pipeline([
            ("scale", StandardScaler()),
            ("gp", GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                            random_state=seed)),
        ])

    def fit(self, X_train, y_train):
        self.pipeline.fit(X_train, np.asarray(y_train).reshape(-1))
        return self

    def predict(self, X_pool):
        """Return predictive means and standard deviations in target units."""
        mu, sigma = self.pipeline.predict(X_pool, return_std=True)
        return mu.ravel(), sigma.ravel()


class RandomForestSurrogate:
    """Use raw features and tree disagreement as a heuristic uncertainty."""
    def __init__(self, n_estimators=200, random_state=0):
        from sklearn.ensemble import RandomForestRegressor
        self.model = RandomForestRegressor(n_estimators=n_estimators,
                                           random_state=random_state)

    def fit(self, X_train, y_train):
        self.model.fit(np.asarray(X_train), np.asarray(y_train).ravel())
        return self

    def predict(self, X_pool):
        X = np.asarray(X_pool)
        predictions = np.stack([tree.predict(X) for tree in self.model.estimators_])
        return predictions.mean(axis=0), np.std(predictions, axis=0)
