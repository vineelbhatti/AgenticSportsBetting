"""Generic estimators shared by the agent models.

All of them shrink toward a league baseline so players with little data get
sensible estimates, and all of them return an uncertainty measure so each
simulation can draw its own plausible version of a player's tendencies.
"""
from __future__ import annotations

import numpy as np
from scipy import optimize, sparse


def mm_choice_weights(
    chosen: np.ndarray,
    options: np.ndarray,
    n_items: int,
    prior_shape: float = 3.0,
    iters: int = 200,
    tol: float = 1e-7,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate "who gets chosen" weights from repeated choices among small groups.

    Each row i is one event where `chosen[i]` was picked out of the candidates in
    `options[i]` (e.g. the 5 players on the floor). Model:
        P(j chosen | group) = w_j / sum(w_k for k in group)
    with a Gamma(prior_shape, prior_shape) prior on each w (mean 1), fit by the
    MM algorithm. Players with no data stay near 1 (league average).

    `weights` (optional, per row) down-weights older events.
    Returns weights, plus posterior Gamma (shape, rate) for sampling uncertainty.
    """
    a = prior_shape
    rw = np.ones(len(chosen)) if weights is None else np.asarray(weights, dtype=float)
    counts = np.bincount(chosen, weights=rw, minlength=n_items).astype(float)
    w = np.ones(n_items)
    flat = options.ravel()
    if len(chosen) == 0:
        return w, counts + a, np.full(n_items, a)
    for _ in range(iters):
        group_sum = w[options].sum(axis=1)
        exposure = np.bincount(flat, weights=np.repeat(rw / group_sum, options.shape[1]), minlength=n_items)
        w_new = (counts + a - 1) / (exposure + a)
        if np.max(np.abs(w_new - w) / w) < tol:
            w = w_new
            break
        w = w_new
    group_sum = w[options].sum(axis=1)
    exposure = np.bincount(flat, weights=np.repeat(rw / group_sum, options.shape[1]), minlength=n_items)
    return w, counts + a, exposure + a


def shrunk_rates(successes: np.ndarray, trials: np.ndarray, prior_mean, strength: float):
    """Beta-binomial shrinkage. Returns (mean, alpha, beta) of the posterior."""
    alpha = successes + strength * prior_mean
    beta = trials - successes + strength * (1 - prior_mean)
    return alpha / (alpha + beta), alpha, beta


def ridge_logistic(
    X: sparse.csr_matrix, y: np.ndarray, penalty: np.ndarray, weights: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Logistic regression with a per-coefficient ridge penalty (0 = unpenalized).

    Returns coefficients and approximate posterior standard deviations
    (diagonal Laplace approximation).
    """
    X = sparse.csr_matrix(X)
    sw = np.ones(len(y)) if weights is None else weights

    def f(beta):
        z = X @ beta
        # log(1 + exp(z)) computed stably
        loss = np.sum(sw * (np.logaddexp(0, z) - y * z)) + 0.5 * np.sum(penalty * beta**2)
        p = 1 / (1 + np.exp(-z))
        grad = X.T @ (sw * (p - y)) + penalty * beta
        return loss, grad

    res = optimize.minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B",
                            options={"maxiter": 2000})
    beta = res.x
    p = 1 / (1 + np.exp(-(X @ beta)))
    h = X.multiply(X).T @ (sw * p * (1 - p)) + penalty
    return beta, 1 / np.sqrt(np.maximum(h, 1e-9))


def rate_ratio(events: np.ndarray, expected: np.ndarray, strength: float):
    """Shrunk multiplier = (observed + k) / (expected + k). Gamma posterior (shape, rate)."""
    shape = events + strength
    rate = expected + strength
    return shape / rate, shape, rate
