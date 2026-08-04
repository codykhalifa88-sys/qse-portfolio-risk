"""RMT, clustering and portfolio construction, checked against sklearn oracles."""

import numpy as np
import pytest

from portfolio.optimize import (ledoit_wolf_shrinkage, min_variance_weights,
                                sample_covariance, walk_forward)
from structure.clustering import (adjusted_rand_index, average_linkage,
                                  correlation_distance, cut_tree)
from structure.rmt import (correlation_matrix, denoise_correlation, effective_bets,
                           eigen_spectrum, marchenko_pastur_bounds, market_mode,
                           significant_factors)


@pytest.fixture
def one_factor():
    """A market with one true factor plus idiosyncratic noise -- the structure
    the QSE analysis actually finds."""
    rng = np.random.default_rng(0)
    T, N = 1200, 15
    f = rng.normal(0, 0.01, T)
    return np.column_stack([0.7 * f + rng.normal(0, 0.012, T) for _ in range(N)])


def test_mp_bounds_bracket_one():
    lo, hi = marchenko_pastur_bounds(20, 1000)
    assert lo < 1 < hi


def test_mp_band_widens_as_observations_shrink():
    """Fewer observations means more sampling noise means a wider band."""
    w_many = np.subtract(*reversed(marchenko_pastur_bounds(20, 5000)))
    w_few = np.subtract(*reversed(marchenko_pastur_bounds(20, 200)))
    assert w_few > w_many


def test_mp_rejects_short_panels():
    with pytest.raises(ValueError, match="must exceed"):
        marchenko_pastur_bounds(50, 30)


def test_pure_noise_yields_at_most_a_marginal_significant_eigenvalue():
    """The null case, with the caveat that makes it honest.

    Marchenko-Pastur describes the BULK of the spectrum asymptotically. The
    largest eigenvalue fluctuates above the bulk edge even under pure noise --
    its limiting law is Tracy-Widom, not a hard cutoff. So the correct null
    expectation is "at most one marginal exceedance, barely above the edge",
    not "exactly zero". An earlier version of this test asserted zero and
    failed, which is the test being wrong rather than the method.
    """
    rng = np.random.default_rng(1)
    X = rng.normal(0, 0.01, (3000, 12))
    s = significant_factors(correlation_matrix(X), X.shape[0])
    assert s["n_significant"] <= 1
    assert s["market_mode_share"] < 0.20, "pure noise must not concentrate variance"
    if s["n_significant"] == 1:
        assert s["eigenvalues"][0] < s["mp_upper"] * 1.15, "marginal, not structural"


def test_one_factor_data_yields_exactly_one_significant_eigenvalue(one_factor):
    s = significant_factors(correlation_matrix(one_factor), one_factor.shape[0])
    assert s["n_significant"] == 1
    # Well clear of the noise band, and far above the pure-noise case (<0.20).
    assert s["market_mode_share"] > 0.25
    assert s["eigenvalues"][0] > s["mp_upper"] * 2


def test_eigen_spectrum_is_descending_and_matches_sklearn(one_factor):
    from sklearn.decomposition import PCA

    C = correlation_matrix(one_factor)
    vals, _ = eigen_spectrum(C)
    assert np.all(np.diff(vals) <= 1e-12)
    Z = (one_factor - one_factor.mean(0)) / one_factor.std(0, ddof=1)
    ref = PCA().fit(Z).explained_variance_ratio_
    np.testing.assert_allclose(vals / vals.sum(), ref, atol=1e-6)


def test_market_mode_sign_is_normalised(one_factor):
    """An eigenvector is defined up to sign; leaving it arbitrary flips charts."""
    m = market_mode(correlation_matrix(one_factor))
    assert sum(1 for x in m["loadings"] if x > 0) > len(m["loadings"]) / 2


def test_effective_bets_bounds():
    """N for independent assets, 1 for perfectly correlated ones."""
    rng = np.random.default_rng(2)
    indep = correlation_matrix(rng.normal(0, 1, (4000, 8)))
    assert effective_bets(indep) == pytest.approx(8, rel=0.05)
    f = rng.normal(0, 1, 2000)
    same = correlation_matrix(np.column_stack([f + rng.normal(0, 1e-8, 2000) for _ in range(8)]))
    assert effective_bets(same) < 1.5


def test_denoising_preserves_trace_and_improves_conditioning(one_factor):
    C = correlation_matrix(one_factor)
    D = denoise_correlation(C, one_factor.shape[0])
    assert np.trace(D) == pytest.approx(np.trace(C), rel=1e-6)
    assert np.linalg.cond(D) < np.linalg.cond(C)
    np.testing.assert_allclose(np.diag(D), 1.0, atol=1e-9)


# ------------------------------------------------------------------ clustering


def test_correlation_distance_is_a_metric():
    """sqrt(2(1-rho)) satisfies the triangle inequality; 1-rho does not."""
    rng = np.random.default_rng(3)
    C = correlation_matrix(rng.normal(0, 1, (500, 6)))
    D = correlation_distance(C)
    assert np.allclose(np.diag(D), 0)
    assert np.allclose(D, D.T)
    for i in range(6):
        for j in range(6):
            for k in range(6):
                assert D[i, j] <= D[i, k] + D[k, j] + 1e-9


def test_adjusted_rand_matches_sklearn():
    from sklearn.metrics import adjusted_rand_score

    a = [0, 0, 1, 1, 2, 2, 2, 3]
    b = [0, 0, 1, 2, 2, 2, 2, 3]
    assert adjusted_rand_index(a, b) == pytest.approx(adjusted_rand_score(a, b), abs=1e-12)


def test_adjusted_rand_is_one_for_identical_labellings():
    assert adjusted_rand_index([0, 0, 1, 1], [1, 1, 0, 0]) == pytest.approx(1.0)


def test_adjusted_rand_near_zero_for_random_labellings():
    rng = np.random.default_rng(4)
    vals = [adjusted_rand_index(list(rng.integers(0, 4, 60)), list(rng.integers(0, 4, 60)))
            for _ in range(40)]
    assert abs(np.mean(vals)) < 0.06


def test_clustering_recovers_planted_groups():
    """Sanity: if groups genuinely exist, the method must find them."""
    rng = np.random.default_rng(5)
    T = 1500
    fa, fb = rng.normal(0, 0.01, T), rng.normal(0, 0.01, T)
    X = np.column_stack(
        [fa + rng.normal(0, 0.002, T) for _ in range(5)]
        + [fb + rng.normal(0, 0.002, T) for _ in range(5)]
    )
    merges = average_linkage(correlation_distance(correlation_matrix(X)))
    labels = cut_tree(merges, 10, 2)
    assert adjusted_rand_index(labels, [0] * 5 + [1] * 5) == pytest.approx(1.0)


def test_cut_tree_rejects_impossible_k():
    merges = average_linkage(correlation_distance(np.eye(4)))
    with pytest.raises(ValueError):
        cut_tree(merges, 4, 9)


# ------------------------------------------------------------------- portfolio


def test_ledoit_wolf_matches_sklearn(one_factor):
    from sklearn.covariance import LedoitWolf

    mine, intensity = ledoit_wolf_shrinkage(one_factor)
    ref = LedoitWolf(assume_centered=False).fit(one_factor)
    assert intensity == pytest.approx(ref.shrinkage_, rel=0.05)
    np.testing.assert_allclose(mine, ref.covariance_, rtol=0.05)


def test_shrinkage_intensity_is_a_fraction(one_factor):
    _, i = ledoit_wolf_shrinkage(one_factor)
    assert 0.0 <= i <= 1.0


def test_projection_respects_the_cap_and_sums_to_one():
    """Regression for a real bug: clip-then-renormalise violated the cap."""
    from portfolio.optimize import project_to_capped_simplex

    rng = np.random.default_rng(9)
    for _ in range(50):
        v = rng.normal(0, 1, 12)
        w = project_to_capped_simplex(v, 0.25)
        assert w.sum() == pytest.approx(1.0, abs=1e-9)
        assert w.max() <= 0.25 + 1e-9
        assert (w >= -1e-12).all()


def test_projection_rejects_an_infeasible_cap():
    from portfolio.optimize import project_to_capped_simplex

    with pytest.raises(ValueError, match="too small"):
        project_to_capped_simplex(np.ones(10), 0.05)


def test_min_variance_weights_are_a_valid_long_only_portfolio(one_factor):
    w = min_variance_weights(sample_covariance(one_factor), max_weight=0.25)
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert (w >= -1e-9).all()
    assert w.max() <= 0.25 + 1e-6


def test_min_variance_beats_equal_weight_in_sample(one_factor):
    """It must, by construction -- if it does not, the solver is broken."""
    C = sample_covariance(one_factor)
    w = min_variance_weights(C, max_weight=1.0)
    eq = np.full(len(w), 1 / len(w))
    assert w @ C @ w <= eq @ C @ eq + 1e-12


def test_walk_forward_holds_weights_fixed_within_a_window(one_factor):
    r = walk_forward(one_factor, train=400, test=100)
    assert r["n_windows"] >= 1
    assert set(r["estimators"]) == {"equal_weight", "sample", "ledoit_wolf", "rmt_denoised"}
    for v in r["estimators"].values():
        assert v["mean_oos_vol"] > 0
