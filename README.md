# Qatar Exchange — Portfolio Risk Structure

**How many independent bets does the Qatar Stock Exchange actually offer?**

Random matrix theory separates real correlation structure from sampling noise, hierarchical
clustering tests whether sector labels carry risk information, and a walk-forward backtest
asks whether any of it improves a portfolio. 19 listings, **1,650 common trading days**.

![Dashboard](docs/screenshots/dashboard.png)

## Three findings, and they agree

### 1. The exchange has exactly one detectable factor

Marchenko-Pastur gives the eigenvalue range you would observe if returns were completely
independent. Anything inside that band is indistinguishable from sampling noise.

```
noise band          [0.80, 1.23]
eigenvalues         5.37, 1.19, 1.03, 0.96, 0.92, 0.88, ...
                     ^^^^  └────── all inside the band ──────┘
```

**One of 19** eigenvalues exceeds the bound. The second-largest (1.19) sits inside it.
The market mode explains **28.3%** of total variance, and its loadings are near-identical
across every sector — dispersion **0.045**. Banks, telecoms, utilities and real estate all
load on the market by essentially the same amount.

### 2. Sector labels carry almost no risk information

Cluster the assets on return correlation alone, cut into 8 groups to match the 8 published
sectors, and compare:

**Adjusted Rand index = 0.108** — where 0 is chance and 1 is identical.

One cluster absorbs **11 of 19** names spanning banking, real estate, industrials, telecom,
utilities and energy. The remaining clusters are mostly singletons. Diversifying across QSE
sectors is not doing what an allocator would assume it does.

### 3. But minimum variance still beats equal weight — by 9.5%

| estimator | out-of-sample ann. vol | vs equal weight |
|---|---|---|
| **sample covariance** | **9.99%** | **−9.5%** |
| Ledoit-Wolf shrinkage | 10.00% | −9.4% |
| RMT-denoised | 10.04% | −9.1% |
| equal weight | 11.04% | — |

Walk-forward: estimate on 500 days, hold weights fixed, measure realised volatility on the
next 60 unseen days, roll forward. 19 windows.

The nuance worth stating: the three covariance estimators land within **0.05pp** of each
other. With 19 assets and 500 observations the sample matrix is already well conditioned,
so shrinkage and denoising have nearly nothing to add. **RMT denoising earns its keep when
assets approach or outnumber observations — not here.** Reporting it as a win would be
overselling a technique that did no work.

So the optimiser gains come from exploiting *volatility* differences, not correlation
structure — which is exactly what you would predict from findings 1 and 2.

## The finding that matters most: a bug that produced a publishable wrong answer

`min_variance_weights` originally projected by **clipping to [0, cap] then dividing by the
sum**. That is not a projection onto `{w : Σw=1, 0 ≤ w ≤ cap}` — the division pushes
clipped weights back above the cap. Symptoms:

```
weight cap 0.25    ->  produced 0.264
min-var solution   ->  collapsed to a single asset
```

With that bug, the walk-forward said **equal weight wins**:

| | buggy | correct |
|---|---|---|
| equal weight | **11.04% (won)** | 11.04% |
| min-variance | 11.23% | **9.99%** |

"Equal weight beats optimisation" is a **famous published result** (DeMiguel, Garlappi &
Uppal, 2009, *Optimal Versus Naive Diversification*). It is widely cited, it is exactly what
one would expect in a market this concentrated, and it fit the narrative findings 1 and 2
had already established. It looked like a clean replication.

**The wrong answer was more believable than the right one.**

What caught it was a **property test** — minimum variance cannot have higher in-sample
variance than equal weight, by construction — rather than a test asserting an expected
number. Value tests would have passed. Full write-up:
[`docs/evidence/01`](docs/evidence/01_solver_bug.md).

The fix is a dual-variable bisection, which is guaranteed to converge because the clipped
sum is monotone in the dual. The regression test checks the projection over 50 random
inputs rather than one.

## Method notes

**Inner join on dates, never forward-fill.** A filled price yields a zero return, and zeros
bias every correlation toward zero — which is precisely the quantity this project measures.
Fabricating it would invalidate the analysis. 1,650 of 1,897 dates (87%) survive; the cost
is stated rather than hidden.

**Only the correlation matrix is denoised**, then sample volatilities are re-applied.
Volatilities are estimated far more reliably than correlations — one number per asset
rather than N²/2 — so denoising them would discard good information.

**Long-only with a 25% cap.** Unconstrained minimum variance takes large offsetting
positions that are pure noise-fitting and that no allocator could hold. Constraining it is
the realistic case, not a simplification. Even so, only **15 of 19** names hold more than
1%, and the top three carry **52%**.

**Correlation distance is √(2(1−ρ))**, which is a true metric. The common shortcut 1−ρ is
not, and average-linkage on a non-metric can produce dendrogram inversions.

**Adjusted Rand, not plain Rand.** Random labellings of 19 items into 8 groups agree on most
*pairs* simply by both saying "different"; the adjustment subtracts that chance agreement.

## Verification

Everything is hand-rolled numpy and checked against an independent implementation:

| component | oracle |
|---|---|
| eigen-decomposition | `sklearn.decomposition.PCA` explained-variance ratios |
| Ledoit-Wolf shrinkage | `sklearn.covariance.LedoitWolf` |
| adjusted Rand index | `sklearn.metrics.adjusted_rand_score`, to 1e-12 |
| correlation distance | triangle inequality checked over all triples |
| clustering | recovers planted groups at ARI = 1.0 |
| Marchenko-Pastur | pure-noise null, and the Tracy-Widom caveat below |

scikit-learn is a **dev dependency only** — the estimators are the deliverable.

One honesty note in the tests: an early version asserted that pure noise yields *exactly
zero* eigenvalues above the bound, and it failed. Marchenko-Pastur describes the **bulk** of
the spectrum asymptotically; the largest eigenvalue fluctuates above the bulk edge even
under pure noise, following Tracy-Widom rather than a hard cutoff. The test now asserts "at
most one marginal exceedance" — the test was wrong, not the method.

## Running it

```bash
pip install -r requirements-dev.txt
python3 -m ingestion.fetch       # 19 tickers, cached
python3 -m curation.build        # log returns, common-day alignment
PYTHONPATH=. python3 scripts/export_dashboard.py
cd dashboard && python3 -m http.server 8905
```

```bash
pytest tests/ -v     # 22 tests
ruff check .
```

## Limitations

- **Corporate actions are not adjusted.** Prices are raw closes from an unofficial endpoint;
  a dividend appears as a one-day negative return. This affects return levels more than
  correlations, which are driven by co-movement.
- **19 names is a small universe**, chosen for liquidity and history. The RMT result would
  strengthen with more names, since N/T rises and the noise band widens.
- **Baladna listed in 2019**, which shortens the common window for everyone. Dropping it
  would bias the universe toward survivors, so it was kept and the cost stated.
- **No transaction costs or turnover constraints.** The walk-forward rebalances every 60
  days at zero cost, which flatters every optimiser equally but flatters them all.
- Not investment advice.

## Disclaimer

Independent analysis using public market data. **Not affiliated with, endorsed by, or
reviewed by the Qatar Stock Exchange or any listed company.** Tickers and company names are
used descriptively; no logos or marks are reproduced.
