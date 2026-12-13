"""Batch acquisition rules operating on pool positions only."""
import numpy as np


def select_ucb(mu, sigma, batch_size, beta=1.0):
    """Return selected pool positions and corresponding descending UCB scores."""
    mu, sigma = np.asarray(mu), np.asarray(sigma)
    if mu.ndim != 1 or sigma.shape != mu.shape or not 0 < batch_size <= len(mu):
        raise ValueError("Expected matching vectors and a valid batch size")
    scores = mu + beta * sigma
    indices = np.argsort(-scores, kind="stable")[:batch_size]
    return indices, scores[indices]


def select_random(n_pool, batch_size, rng):
    """Draw distinct positions uniformly from the remaining pool."""
    return rng.choice(n_pool, size=batch_size, replace=False)


def select_ei(mu, sigma, y_best, batch_size, xi=0.01):
    """Rank pool positions by expected improvement for maximization."""
    from scipy.stats import norm
    mu, sigma = np.asarray(mu), np.asarray(sigma)
    if mu.ndim != 1 or sigma.shape != mu.shape or not 0 < batch_size <= len(mu):
        raise ValueError("Expected matching vectors and a valid batch size")
    scores = np.zeros(mu.shape, dtype=float)
    valid = sigma > 1e-12
    gain = mu[valid] - y_best - xi
    z = gain / sigma[valid]
    scores[valid] = gain * norm.cdf(z) + sigma[valid] * norm.pdf(z)
    indices = np.argsort(-scores, kind="stable")[:batch_size]
    return indices, scores[indices]
