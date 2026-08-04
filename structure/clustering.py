"""Hierarchical clustering of return correlations, and whether it recovers sectors.

THE TEST. Exchanges publish a sector taxonomy and allocators diversify across
it. That assumes sector membership carries risk information -- that two banks
co-move more than a bank and a telecom. It is an assumption, and it is testable:
cluster the assets on return correlation alone, then measure agreement with the
published sectors using the adjusted Rand index.

Adjusted Rand rather than plain Rand because plain Rand is high by default --
random labellings of 19 items into 8 groups agree on most PAIRS simply by both
saying "different". The adjusted version subtracts that chance agreement, so 0
means "no better than random" and 1 means identical.

Distance is sqrt(2(1-rho)), the standard correlation metric. It is a true
metric (satisfies the triangle inequality) whereas 1-rho is not, and single- or
average-linkage on a non-metric can produce inversions in the dendrogram.
"""

import numpy as np


def correlation_distance(corr: np.ndarray) -> np.ndarray:
    """sqrt(2(1 - rho)). Zero for perfectly correlated, 2 for perfectly opposed."""
    C = np.clip(np.asarray(corr, dtype=np.float64), -1.0, 1.0)
    D = np.sqrt(2 * (1 - C))
    np.fill_diagonal(D, 0.0)
    return D


def average_linkage(dist: np.ndarray) -> list[dict]:
    """Agglomerative average-linkage clustering, hand-rolled.

    Returns the merge sequence: each step records which two clusters joined and
    at what distance, which is what a dendrogram needs.
    """
    D = np.array(dist, dtype=np.float64, copy=True)
    n = D.shape[0]
    members = {i: [i] for i in range(n)}
    active = set(range(n))
    merges = []
    next_id = n

    while len(active) > 1:
        best, pair = np.inf, None
        for i in sorted(active):
            for j in sorted(active):
                if j <= i:
                    continue
                d = np.mean([D[a, b] for a in members[i] for b in members[j]])
                if d < best:
                    best, pair = d, (i, j)
        i, j = pair
        members[next_id] = members[i] + members[j]
        merges.append({"left": i, "right": j, "distance": float(best),
                       "size": len(members[next_id]), "id": next_id})
        active.discard(i)
        active.discard(j)
        active.add(next_id)
        next_id += 1
    return merges


def cut_tree(merges: list[dict], n_leaves: int, k: int) -> list[int]:
    """Cluster labels from cutting the dendrogram into k groups."""
    if k < 1 or k > n_leaves:
        raise ValueError(f"k must be in [1, {n_leaves}]")
    members = {i: [i] for i in range(n_leaves)}
    active = set(range(n_leaves))
    for m in merges:
        if len(active) <= k:
            break
        members[m["id"]] = members[m["left"]] + members[m["right"]]
        active.discard(m["left"])
        active.discard(m["right"])
        active.add(m["id"])
    labels = [0] * n_leaves
    for c, cid in enumerate(sorted(active)):
        for leaf in members[cid]:
            labels[leaf] = c
    return labels


def adjusted_rand_index(a: list, b: list) -> float:
    """Chance-corrected agreement between two labellings.

    0 = no better than random, 1 = identical. Hand-rolled from the contingency
    table definition and checked against sklearn in the tests.
    """
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise ValueError("labellings must be the same length")
    la, lb = sorted(set(a)), sorted(set(b))
    table = np.zeros((len(la), len(lb)), dtype=np.int64)
    for x, y in zip(a, b):
        table[la.index(x), lb.index(y)] += 1

    def c2(x):
        return x * (x - 1) / 2

    sum_ij = c2(table).sum()
    sum_i = c2(table.sum(axis=1)).sum()
    sum_j = c2(table.sum(axis=0)).sum()
    n = c2(len(a))
    expected = sum_i * sum_j / n if n else 0.0
    maximum = (sum_i + sum_j) / 2
    return float((sum_ij - expected) / (maximum - expected)) if maximum != expected else 0.0
