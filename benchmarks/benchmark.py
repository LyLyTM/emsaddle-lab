"""Benchmark tables for emsaddle-lab (population grid, stdlib only)."""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from emsaddle import (
    clustered_census,
    duplicate_stationary,
    em_step,
    empirical_stuck,
    loglik,
    merged_split_init,
    population_grid,
    run_em,
    split_pair_delta,
    stationary_residual,
    true3,
)


def fmt(xs, nd=4):
    return "(" + ", ".join(f"{x:.{nd}f}" for x in xs) + ")"


print("== 1. True 3 components (-a,0,a), merged/split init: fixed vs free ==")
for a in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0):
    tw, tm = true3(a)
    xs, ws = population_grid(tw, tm)
    gll = loglik(xs, ws, tm, tw)
    means, weights = merged_split_init(a)
    fixed = run_em(xs, ws, means, weights, free_weights=False)
    free = run_em(xs, ws, means, weights, free_weights=True)
    print(f"a={a}: fixed gap={gll - fixed['ll']:.6f} means={fmt(fixed['means'])}"
          f" | free gap={gll - free['ll']:.2e} iters={free['iters']}")

print("\n== 2. Overparameterised: true 2, fitted 3, fixed equal weights ==")
for a in (2.0, 3.0, 4.0):
    xs, ws = population_grid([0.5, 0.5], [-a, a])
    gll = loglik(xs, ws, [-a, a], [0.5, 0.5])
    init_m, init_w = [-a, a - 0.1, a + 0.1], [1 / 3] * 3
    fixed = run_em(xs, ws, init_m, init_w, free_weights=False)
    free = run_em(xs, ws, init_m, init_w, free_weights=True, tol=1e-10)
    print(f"a={a}: fixed gap={gll - fixed['ll']:.6f} means={fmt(fixed['means'])}"
          f" | free gap={gll - free['ll']:.2e} w={fmt(free['weights'])}")

print("\n== 3. Clustered census a=3, 40 random merged/split inits ==")
out = clustered_census(a=3.0, trials=40)
for free in (False, True):
    label = "free " if free else "fixed"
    print(f"{label}: success {out[free]['success']}/{out[free]['trials']}"
          f" max_gap={out[free]['max_gap']:.4f}")

print("\n== 4. Duplicate stationary point: strict saddle (free weights) ==")
for a in (2.0, 3.0, 4.0):
    res = duplicate_stationary(a)
    xs, ws, m, w = res["xs"], res["ws"], res["means"], res["weights"]
    base = res["ll"]
    d = 0.05
    split = loglik(xs, ws, [m[0], m[1] - d, m[2] + d], w) - base
    wshift = loglik(xs, ws, m, [w[0] - d, w[1] + d / 2, w[2] + d / 2]) - base
    mshift = loglik(xs, ws, [m[0] + d, m[1], m[2]], w) - base
    print(f"a={a}: means={fmt(m)} w={fmt(w)} gap={res['global_ll'] - base:.6f}"
          f" residual={stationary_residual(xs, ws, m, w, True):.2e}")
    print(f"      ll change split={split:+.3e} weight-shift={wshift:+.3e}"
          f" mean-shift={mshift:+.3e}  (split coeff {split / d ** 2:.3f}/delta^2)")

print("\n== 5. Escape iterations from duplicate saddle (split delta) ==")
for a in (2.0, 2.5, 3.0, 3.5, 4.0):
    res = duplicate_stationary(a)
    m = res["means"]
    row = []
    for delta in (0.5, 0.1, 0.01, 0.001):
        esc = run_em(res["xs"], res["ws"], [m[0], m[1] - delta, m[2] + delta],
                     res["weights"], True)
        row.append(f"delta={delta:g}:{esc['iters']}")
    print(f"a={a}: " + "  ".join(row))

print("\n== 6. Split-pair merging is algebraic: delta^2 * t ~ const ==")
for a in (2.0, 3.0, 4.0):
    deltas = split_pair_delta(a)
    cells = "  ".join(f"t={t}:delta={deltas[t]:.5f},d2t={deltas[t] ** 2 * t:.3f}"
                       for t in sorted(deltas))
    print(f"a={a}: {cells}")

print("\n== 7. Collapsed saddle +-delta (true +-a): escape ~ log(1/delta) ==")
for a in (2.0, 3.0):
    xs, ws = population_grid([0.5, 0.5], [-a, a])
    for delta in (1e-1, 1e-3, 1e-6, 1e-9, 1e-12):
        means, weights, it = [-delta, delta], [0.5, 0.5], 0
        while means[1] < a / 2 and it < 10000:
            means, weights = em_step(xs, ws, means, weights, True)
            it += 1
        pred = math.log((a / 2) / delta) / math.log(1 + a * a)
        print(f"a={a} delta={delta:g}: iters={it} predicted={pred:.1f}")

print("\n== 8. Finite samples: free-weight EM stuck fraction (20 seeds) ==")
for a in (2.0, 3.0, 4.0):
    cells = []
    for n in (30, 100, 300, 1000):
        stuck, total = empirical_stuck(a, n)
        cells.append(f"n={n}:{stuck}/{total}")
    print(f"a={a}: " + "  ".join(cells))
