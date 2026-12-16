"""Fit pilot-only blends of the two scores on a common candidate pool."""

import numpy as np

from .data import SEED


Z_WEIGHTS = {"z_4_1": (4, 1), "z_2_1": (2, 1), "z_1_1": (1, 1), "z_1_2": (1, 2)}
CALIBRATION_FOLDS = 5
LOGISTIC_L2 = 0.01


def query_zscore(scores):
    values = np.asarray(scores, dtype=np.float64)
    centered = values - values.mean(axis=1, keepdims=True)
    scale = centered.std(axis=1, keepdims=True)
    return np.divide(centered, scale, out=np.zeros_like(centered), where=scale > 1e-12)


def fit_logistic(features, labels):
    from scipy.optimize import minimize
    from scipy.special import expit

    x = features.reshape(-1, features.shape[-1])
    y = labels.ravel().astype(np.float64)

    def objective(params):
        margin = params[0] + x @ params[1:]
        error = expit(margin) - y
        loss = (np.logaddexp(0.0, margin) - y * margin).mean()
        loss += 0.5 * LOGISTIC_L2 * (params[1:] @ params[1:])
        gradient = np.r_[error.mean(), x.T @ error / len(y) + LOGISTIC_L2 * params[1:]]
        return loss, gradient

    if not y.any() or y.all():
        raise ValueError("Calibration requires positive and negative candidate pairs")
    result = minimize(objective, np.zeros(x.shape[1] + 1), method="L-BFGS-B", jac=True)
    if not result.success:
        raise ValueError(f"Pilot logistic blend did not converge: {result.message}")
    return result.x


def logistic_pilot_scores(features, labels):
    """Cross-fit whole query groups for the pilot and fit its final coefficients."""
    groups = np.random.default_rng(SEED).permutation(len(labels))
    oof = np.empty(labels.shape, dtype=np.float64)
    for held in np.array_split(groups, CALIBRATION_FOLDS):
        use = np.ones(len(groups), dtype=bool)
        use[held] = False
        weights = fit_logistic(features[use], labels[use])
        oof[held] = weights[0] + features[held] @ weights[1:]
    return oof, fit_logistic(features, labels)
