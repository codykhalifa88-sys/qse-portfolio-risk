"""Computes every dashboard number in Python. No statistic in JavaScript."""

import json
import logging
import pathlib

import numpy as np

from curation.build import load_matrix
from ingestion.universe import UNIVERSE
from portfolio.optimize import ESTIMATORS, ledoit_wolf_shrinkage, min_variance_weights, walk_forward
from structure.clustering import (
    adjusted_rand_index,
    average_linkage,
    correlation_distance,
    cut_tree,
)
from structure.rmt import correlation_matrix, effective_bets, market_mode, significant_factors

ROOT = pathlib.Path(__file__).parent.parent
OUT = ROOT / "dashboard" / "data.json"
log = logging.getLogger(__name__)


def build() -> dict:
    M, tickers, dates = load_matrix()
    names = [UNIVERSE[t][0] for t in tickers]
    sectors = [UNIVERSE[t][1] for t in tickers]
    C = correlation_matrix(M)
    T, N = M.shape
    out: dict = {}

    spec = significant_factors(C, T)
    out["spectrum"] = {**spec, "effective_bets": effective_bets(C),
                       "n_assets": N, "n_obs": T}
    mm = market_mode(C)
    out["market_mode"] = {**mm, "tickers": tickers, "names": names, "sectors": sectors}

    merges = average_linkage(correlation_distance(C))
    k = len(set(sectors))
    labels = cut_tree(merges, N, k)
    from collections import Counter
    out["clustering"] = {
        "k": k, "labels": labels, "sectors": sectors, "tickers": tickers, "names": names,
        "adjusted_rand": adjusted_rand_index(labels, sectors),
        "largest_cluster_size": max(Counter(labels).values()),
        "merge_distances": [m["distance"] for m in merges],
    }

    out["correlation"] = {
        "tickers": tickers, "names": names, "sectors": sectors,
        "matrix": [[float(v) for v in row] for row in C],
        "mean_offdiag": float((C.sum() - N) / (N * N - N)),
    }

    wf = walk_forward(M, train=500, test=60)
    out["portfolio"] = wf
    _, intensity = ledoit_wolf_shrinkage(M[:500])
    out["portfolio"]["shrinkage_intensity"] = float(intensity)

    # Weights from the full sample, for the composition view.
    comp = {}
    for name, fn in ESTIMATORS.items():
        w = np.full(N, 1 / N) if fn is None else min_variance_weights(fn(M))
        comp[name] = [{"ticker": t, "name": n, "weight": float(x)}
                      for t, n, x in zip(tickers, names, w)]
    out["weights"] = comp

    ann = {t: {"ann_vol": float(M[:, i].std(ddof=1) * np.sqrt(252)),
               "ann_ret": float(M[:, i].mean() * 252),
               "name": names[i], "sector": sectors[i]}
           for i, t in enumerate(tickers)}
    out["assets"] = ann

    out["_meta"] = {"start": dates[0], "end": dates[-1], "n_obs": T, "n_assets": N,
                    "sectors": sorted(set(sectors))}
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s export %(message)s")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(build(), indent=1, default=float))
    log.info("wrote %s (%.0f KB)", OUT, OUT.stat().st_size / 1024)
