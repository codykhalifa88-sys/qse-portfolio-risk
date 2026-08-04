# The bug that produced a publishable-looking wrong answer

Date: 2026-08-04

## What happened

`min_variance_weights` used projected gradient descent, and the projection step was
written as **clip to [0, cap], then divide by the sum**. That is not a projection onto
`{w : sum(w)=1, 0 <= w <= cap}` — dividing by the sum pushes previously-clipped weights
back above the cap, and the iteration can converge to a corner.

Two symptoms, both caught by tests rather than by reading the code:

```
assert w.max() <= 0.25          ->  0.264 under a 0.25 cap
assert min_var <= equal_weight  ->  solver returned [0,0,1,0,...] (all-in-one-asset)
```

## Why it mattered so much

With the broken solver, the walk-forward comparison said:

| estimator | OOS ann vol | vs equal weight |
|---|---|---|
| **equal_weight** | **11.04%** | — |
| rmt_denoised | 11.16% | +1.1% |
| ledoit_wolf | 11.23% | +1.7% |
| sample | 11.23% | +1.7% |

**Equal weight won.** That is a well-known published result (DeMiguel, Garlappi & Uppal,
2009, *Optimal Versus Naive Diversification*), it is widely cited, and it is exactly what
one would expect to find in a market this concentrated. It looked like a clean replication.

With a correct projection — bisection on the dual variable, which is guaranteed to converge
because the clipped sum is monotone in the dual — the result **reverses**:

| estimator | OOS ann vol | vs equal weight |
|---|---|---|
| **sample** | **9.99%** | **−9.5%** |
| ledoit_wolf | 10.00% | −9.4% |
| rmt_denoised | 10.04% | −9.1% |
| equal_weight | 11.04% | — |

Minimum variance beats equal weight by **9.5%** in out-of-sample volatility.

## The lesson

The wrong answer was *more* believable than the right one. It agreed with a famous paper,
it fit the narrative the RMT analysis had already established, and it would have survived
review by anyone who found the citation persuasive. Nothing about it looked like a bug.

What caught it was a test asserting a property the solver must satisfy by construction —
that minimum variance cannot have higher in-sample variance than equal weight — rather than
a test asserting an expected number. Property tests catch this class of error; value tests
do not.

The regression test is `test_projection_respects_the_cap_and_sums_to_one`, which checks the
projection over 50 random inputs rather than one.
