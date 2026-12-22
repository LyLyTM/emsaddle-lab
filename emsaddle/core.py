"""Population / empirical EM for univariate Gaussian mixtures, known variance.

Reconstruction inspired by the abstract of arXiv:2612.34252 (Balanov &
Bendory, submitted 21 Dec 2026): with fixed mixture weights EM can converge
to suboptimal population local maxima even for well separated components,
while treating the weights as free eliminates suboptimal population local
maxima (fitted components >= true components), leaving strict saddles.

Only the abstract was read, so this is an explicit reconstruction, not the
paper's construction or numbers.  The population is a fine trapezoid grid
over the true density (refinement is checked in the tests); the empirical
version uses seeded samples.  Standard library only.
"""

import math
import random

SQRT_2PI = math.sqrt(2.0 * math.pi)


def population_grid(true_weights, true_means, h=0.02, tail=7.0):
    """Weighted grid approximating the true population distribution."""
    lo = min(true_means) - tail
    hi = max(true_means) + tail
    xs, ws = [], []
    n = int(round((hi - lo) / h))
    for i in range(n + 1):
        x = lo + i * h
        p = sum(w * math.exp(-0.5 * (x - m) ** 2)
                for w, m in zip(true_weights, true_means)) / SQRT_2PI
        xs.append(x)
        ws.append(p * h)
    s = sum(ws)
    return xs, [w / s for w in ws]


def loglik(xs, ws, means, weights):
    """Weighted log-likelihood E[log f_fit(X)] (variance fixed at 1)."""
    total = 0.0
    for x, p in zip(xs, ws):
        f = sum(w * math.exp(-0.5 * (x - m) ** 2)
                for w, m in zip(weights, means)) / SQRT_2PI
        total += p * math.log(f)
    return total


def em_step(xs, ws, means, weights, free_weights):
    """One EM iteration.  Means always update; weights only if free."""
    k = len(means)
    num = [0.0] * k
    den = [0.0] * k
    for x, p in zip(xs, ws):
        dens = [w * math.exp(-0.5 * (x - m) ** 2)
                for w, m in zip(weights, means)]
        s = sum(dens)
        for j in range(k):
            r = p * dens[j] / s
            den[j] += r
            num[j] += r * x
    new_means = [num[j] / den[j] for j in range(k)]
    new_weights = den if free_weights else list(weights)
    return new_means, new_weights


def run_em(xs, ws, means, weights, free_weights, max_iter=3000, tol=1e-11):
    """Run EM to a fixed point (max parameter change < tol)."""
    means, weights = list(means), list(weights)
    for it in range(1, max_iter + 1):
        new_means, new_weights = em_step(xs, ws, means, weights, free_weights)
        change = max(
            [abs(new_means[j] - means[j]) for j in range(len(means))]
            + [abs(new_weights[j] - weights[j]) for j in range(len(means))]
        )
        means, weights = new_means, new_weights
        if change < tol:
            return {"means": means, "weights": weights, "iters": it,
                    "ll": loglik(xs, ws, means, weights), "converged": True}
    return {"means": means, "weights": weights, "iters": max_iter,
            "ll": loglik(xs, ws, means, weights), "converged": False}


def stationary_residual(xs, ws, means, weights, free_weights):
    """Max parameter change of one EM step: 0 iff stationary."""
    new_means, new_weights = em_step(xs, ws, means, weights, free_weights)
    return max(
        [abs(new_means[j] - means[j]) for j in range(len(means))]
        + [abs(new_weights[j] - weights[j]) for j in range(len(means))]
    )


def true3(a):
    return [1 / 3, 1 / 3, 1 / 3], [-a, 0.0, a]


def merged_split_init(a):
    """One fitted component covering two true ones, two splitting the third."""
    return [-a / 2, a - 0.1, a + 0.1], [2 / 3, 1 / 6, 1 / 6]


def duplicate_stationary(a, h=0.02):
    """Free-weight stationary point with a duplicated component.

    Starting EM (free weights) from means (-a/2, a, a) keeps the duplicate
    pair identical forever, so it converges to an effective two-component
    fit: means (-m, m, m), weights (1/2, 1/4, 1/4).  It is stationary in
    the full free-weight parameterisation yet strictly suboptimal.
    """
    tw, tm = true3(a)
    xs, ws = population_grid(tw, tm, h=h)
    res = run_em(xs, ws, [-a / 2, a, a], [2 / 3, 1 / 6, 1 / 6],
                 free_weights=True, tol=1e-13)
    res["global_ll"] = loglik(xs, ws, tm, tw)
    res["xs"], res["ws"] = xs, ws
    return res


def clustered_census(a=3.0, trials=40, seed=11, h=0.05):
    """Random merged/split initialisations: fixed vs free success counts."""
    tw, tm = true3(a)
    xs, ws = population_grid(tw, tm, h=h)
    global_ll = loglik(xs, ws, tm, tw)
    out = {}
    for free in (False, True):
        rng = random.Random(seed)
        success, gaps = 0, []
        for _ in range(trials):
            means = [-a / 2 + rng.uniform(-0.4, 0.4),
                     a + rng.uniform(-0.4, 0.4),
                     a + rng.uniform(-0.4, 0.4)]
            if abs(means[1] - means[2]) < 0.05:
                means[2] += 0.1
            res = run_em(xs, ws, means, [2 / 3, 1 / 6, 1 / 6],
                         free_weights=free, max_iter=800, tol=1e-10)
            gap = global_ll - res["ll"]
            gaps.append(gap)
            success += gap < 1e-3
        out[free] = {"success": success, "trials": trials,
                     "max_gap": max(gaps)}
    return out


def empirical_stuck(a, n, seeds=range(20), max_iter=800):
    """Free-weight EM on finite samples from the merged/split init.

    Returns how many seeds end far from the true means (a finite-sample
    local maximum / very slow saddle neighbourhood), although the same
    initialisation always escapes at population level.
    """
    stuck = 0
    seeds = list(seeds)
    for seed in seeds:
        rng = random.Random(500 + seed)
        sample = [rng.choice([-a, 0.0, a]) + rng.gauss(0.0, 1.0)
                  for _ in range(n)]
        means, weights = merged_split_init(a)
        res = run_em(sample, [1.0 / n] * n, means, weights,
                     free_weights=True, max_iter=max_iter, tol=1e-10)
        ms = sorted(res["means"])
        if max(abs(ms[0] + a), abs(ms[1]), abs(ms[2] - a)) > 0.6:
            stuck += 1
    return stuck, len(seeds)


def split_pair_delta(a, iters_list=(10, 100, 500, 1000, 2000), h=0.02):
    """Overparameterised fit (true 2, fitted 3): split-pair half-gap decay.

    Free weights converge to (1/2, 1/4, 1/4) quickly, but the duplicated
    pair around +a merges only algebraically, delta ~ 1/sqrt(2 t).
    """
    xs, ws = population_grid([0.5, 0.5], [-a, a], h=h)
    means, weights = [-a, a - 0.1, a + 0.1], [1 / 3, 1 / 3, 1 / 3]
    out = {}
    wanted = set(iters_list)
    for it in range(1, max(iters_list) + 1):
        means, weights = em_step(xs, ws, means, weights, True)
        if it in wanted:
            out[it] = (means[2] - means[1]) / 2
    return out
