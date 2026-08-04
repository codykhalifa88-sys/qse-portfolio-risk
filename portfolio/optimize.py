"""Minimum-variance portfolios, and whether denoising the covariance helps.

THE PAYOFF TEST. The RMT and clustering results say the QSE has one factor and
noise. If that is true, it has a concrete consequence: a minimum-variance
optimiser fed the raw sample covariance will chase noise, concentrate into
spurious low-variance directions, and underperform out of sample. Feeding it a
denoised or shrunk matrix should do better.

That is a falsifiable prediction, and this module tests it by walk-forward:
estimate on a training window, hold the weights fixed, measure realised
volatility on the next unseen window, roll forward. No peeking.

FOUR ESTIMATORS, chosen so the comparison isolates one thing at a time:
  equal weight     the null. Famously hard to beat, and the benchmark any
                   optimiser must clear to justify its existence.
  sample           the naive optimiser -- the thing that fails.
  Ledoit-Wolf      shrinks the sample matrix toward a scaled identity, with the
                   shrinkage intensity chosen analytically rather than tuned.
  RMT-denoised     replaces sub-noise-threshold eigenvalues with their mean.

Long-only with weights capped is deliberate: unconstrained min-variance takes
enormous offsetting long/short positions that are pure noise-fitting, and no
allocator could hold them. Constraining it is not a simplification, it is the
realistic case.
"""

import numpy as np

from structure.rmt import denoise_correlation


def ledoit_wolf_shrinkage(returns: np.ndarray) -> tuple[np.ndarray, float]:
    """Shrink the sample covariance toward a scaled identity.

    The intensity is derived, not tuned: it is the value minimising expected
    squared error between the estimate and the true covariance, which is what
    makes this an estimator rather than a hyperparameter.
    """
    X = np.asarray(returns, dtype=np.float64)
    t, n = X.shape
    Xc = X - X.mean(axis=0)
    S = Xc.T @ Xc / t
    mu = np.trace(S) / n
    target = mu * np.eye(n)

    d2 = np.sum((S - target) ** 2)
    b2_raw = sum(np.sum((np.outer(Xc[i], Xc[i]) - S) ** 2) for i in range(t)) / (t**2)
    b2 = min(b2_raw, d2)
    intensity = float(b2 / d2) if d2 > 0 else 0.0
    return (1 - intensity) * S + intensity * target, intensity


def project_to_capped_simplex(v: np.ndarray, cap: float) -> np.ndarray:
    """Euclidean projection onto {w : sum(w)=1, 0 <= w <= cap}.

    Written properly because the obvious shortcut is wrong. Clipping to [0,cap]
    and then dividing by the sum does NOT project onto this set: the division
    pushes clipped weights back above the cap. An earlier version did exactly
    that and produced a 0.264 weight under a 0.25 cap, plus a degenerate
    all-in-one-asset solution -- both caught by tests rather than by reading.

    The correct method solves for the dual variable tau in
    w_i = clip(v_i - tau, 0, cap) such that sum(w) = 1, by bisection. sum(w) is
    monotone decreasing in tau, so bisection is guaranteed to converge.
    """
    v = np.asarray(v, dtype=np.float64)
    n = len(v)
    if cap * n < 1 - 1e-12:
        raise ValueError(f"cap {cap} too small: {n} assets cannot sum to 1")

    lo, hi = v.min() - 1.0, v.max()
    for _ in range(200):
        tau = (lo + hi) / 2
        s = np.clip(v - tau, 0.0, cap).sum()
        if s > 1:
            lo = tau
        else:
            hi = tau
    return np.clip(v - (lo + hi) / 2, 0.0, cap)


def min_variance_weights(cov: np.ndarray, max_weight: float = 0.25,
                         iters: int = 20000) -> np.ndarray:
    """Long-only, capped minimum variance by projected gradient descent.

    A closed form exists only without constraints, and the unconstrained
    solution is the one that takes huge offsetting positions no allocator could
    hold. Projection keeps every iterate feasible.
    """
    C = np.asarray(cov, dtype=np.float64)
    n = C.shape[0]
    w = project_to_capped_simplex(np.full(n, 1.0 / n), max_weight)
    lmax = float(np.linalg.eigvalsh(C).max())
    step = 1.0 / (2 * lmax) if lmax > 0 else 1.0
    for _ in range(iters):
        w_new = project_to_capped_simplex(w - step * (2 * C @ w), max_weight)
        if np.max(np.abs(w_new - w)) < 1e-12:
            w = w_new
            break
        w = w_new
    return w


def sample_covariance(returns: np.ndarray) -> np.ndarray:
    X = np.asarray(returns, dtype=np.float64)
    Xc = X - X.mean(axis=0)
    return Xc.T @ Xc / X.shape[0]


def rmt_covariance(returns: np.ndarray) -> np.ndarray:
    """Denoise the correlation matrix, then re-apply the sample volatilities.

    Volatilities are estimated far more reliably than correlations (one number
    per asset, not N^2/2), so only the correlation matrix is denoised.
    """
    X = np.asarray(returns, dtype=np.float64)
    sd = X.std(axis=0, ddof=1)
    C = denoise_correlation(np.corrcoef(X.T), X.shape[0])
    return C * np.outer(sd, sd)


ESTIMATORS = {
    "equal_weight": None,
    "sample": sample_covariance,
    "ledoit_wolf": lambda X: ledoit_wolf_shrinkage(X)[0],
    "rmt_denoised": rmt_covariance,
}


def walk_forward(returns: np.ndarray, train: int = 500, test: int = 60,
                 max_weight: float = 0.25) -> dict:
    """Out-of-sample realised volatility per estimator.

    Weights are fixed at the start of each test window and held. Re-optimising
    inside the window would leak future information, which is the error that
    makes every covariance estimator look excellent.
    """
    X = np.asarray(returns, dtype=np.float64)
    T, n = X.shape
    results: dict[str, list[float]] = {k: [] for k in ESTIMATORS}
    windows = 0
    start = 0
    while start + train + test <= T:
        tr = X[start:start + train]
        te = X[start + train:start + train + test]
        for name, fn in ESTIMATORS.items():
            w = np.full(n, 1.0 / n) if fn is None else min_variance_weights(fn(tr), max_weight)
            results[name].append(float(np.std(te @ w, ddof=1) * np.sqrt(252)))
        windows += 1
        start += test

    out = {"n_windows": windows, "train": train, "test": test, "estimators": {}}
    for name, vols in results.items():
        v = np.array(vols)
        out["estimators"][name] = {
            "mean_oos_vol": float(v.mean()),
            "std_oos_vol": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "windows": [float(x) for x in v],
        }
    base = out["estimators"]["equal_weight"]["mean_oos_vol"]
    for name in out["estimators"]:
        out["estimators"][name]["vs_equal_weight_pct"] = float(
            100 * (out["estimators"][name]["mean_oos_vol"] / base - 1)
        )
    return out
