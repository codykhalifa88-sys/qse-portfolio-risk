"""Random matrix theory: telling real correlation structure from sampling noise.

THE PROBLEM THIS SOLVES. With N assets and T observations you estimate N(N+1)/2
covariance parameters from NT numbers. Here N=19 and T~1,900, so the ratio is
comfortable — but the intuition matters more than this particular case: as N/T
grows, the sample correlation matrix contains eigenvalues that look like
structure and are pure noise. A portfolio optimiser handed that matrix will
concentrate aggressively into whatever the noise says is a low-variance
direction, and then underperform out of sample. This is the single most common
way quantitative portfolio construction fails.

MARCHENKO-PASTUR gives the answer analytically. If returns were completely
independent, the eigenvalues of the sample correlation matrix would still not
all equal 1 — they would spread across a known interval:

    lambda_min = (1 - sqrt(N/T))^2 ,  lambda_max = (1 + sqrt(N/T))^2

Anything INSIDE that band is indistinguishable from noise. Only eigenvalues
ABOVE lambda_max carry information. So "how many real factors drive this
market?" has a principled answer rather than a scree-plot eyeball.

The largest eigenvalue is almost always the market mode — every stock loading
with the same sign. Its size measures how much of the market moves as one
thing, which is exactly the diversification question an allocator asks.

Everything here is hand-rolled numpy and checked against scikit-learn's PCA in
the tests; sklearn is a dev dependency only.
"""

import numpy as np


def correlation_matrix(returns: np.ndarray) -> np.ndarray:
    """Pearson correlation across columns (assets)."""
    R = np.asarray(returns, dtype=np.float64)
    if R.ndim != 2:
        raise ValueError("returns must be 2-D (observations x assets)")
    return np.corrcoef(R.T)


def marchenko_pastur_bounds(n_assets: int, n_obs: int) -> tuple[float, float]:
    """(lambda_min, lambda_max) for a pure-noise correlation matrix."""
    if n_obs <= n_assets:
        raise ValueError(
            f"n_obs ({n_obs}) must exceed n_assets ({n_assets}); otherwise the sample "
            f"correlation matrix is singular and the bound does not apply"
        )
    q = n_assets / n_obs
    return (1 - np.sqrt(q)) ** 2, (1 + np.sqrt(q)) ** 2


def eigen_spectrum(corr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues descending, with matching eigenvectors as columns."""
    vals, vecs = np.linalg.eigh(np.asarray(corr, dtype=np.float64))
    order = np.argsort(vals)[::-1]
    return vals[order], vecs[:, order]


def significant_factors(corr: np.ndarray, n_obs: int) -> dict:
    """How many eigenvalues exceed the Marchenko-Pastur noise bound."""
    vals, vecs = eigen_spectrum(corr)
    n = corr.shape[0]
    lo, hi = marchenko_pastur_bounds(n, n_obs)
    above = vals > hi
    return {
        "n_assets": n,
        "n_obs": n_obs,
        "mp_lower": lo,
        "mp_upper": hi,
        "eigenvalues": [float(v) for v in vals],
        "n_significant": int(above.sum()),
        "signal_variance_share": float(vals[above].sum() / vals.sum()),
        "market_mode_share": float(vals[0] / vals.sum()),
        "noise_eigenvalue_count": int(((vals >= lo) & (vals <= hi)).sum()),
    }


def market_mode(corr: np.ndarray) -> dict:
    """The first eigenvector — the direction everything moves together.

    Its loadings are sign-normalised so the majority are positive: an
    eigenvector is only defined up to sign, and leaving it arbitrary makes the
    chart flip between runs for no reason.
    """
    vals, vecs = eigen_spectrum(corr)
    v = vecs[:, 0]
    if (v > 0).sum() < len(v) / 2:
        v = -v
    return {
        "eigenvalue": float(vals[0]),
        "variance_share": float(vals[0] / vals.sum()),
        "loadings": [float(x) for x in v],
        "loading_dispersion": float(v.std(ddof=1)),
    }


def effective_bets(corr: np.ndarray) -> float:
    """Effective number of independent bets, from eigenvalue entropy.

    exp(H) where H is the Shannon entropy of the normalised eigenvalues. Equals
    N when assets are independent and 1 when they move as a single asset. It is
    the honest answer to "how diversified is this really?" — counting positions
    is not.
    """
    vals, _ = eigen_spectrum(corr)
    p = vals / vals.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def denoise_correlation(corr: np.ndarray, n_obs: int) -> np.ndarray:
    """Rebuild the correlation matrix keeping only above-noise eigenvalues.

    Eigenvalues inside the Marchenko-Pastur band are replaced by their average,
    which preserves the trace (total variance) while removing the spurious
    spread. The result is far better conditioned, which is what a portfolio
    optimiser actually needs — inverting a noisy matrix is where the damage
    happens.
    """
    vals, vecs = eigen_spectrum(corr)
    _, hi = marchenko_pastur_bounds(corr.shape[0], n_obs)
    noise = vals <= hi
    if noise.any():
        vals = vals.copy()
        vals[noise] = vals[noise].mean()
    C = vecs @ np.diag(vals) @ vecs.T
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)
