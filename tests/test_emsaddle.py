import math
import unittest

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


class TestGridAndStep(unittest.TestCase):
    def test_grid_weights_sum_to_one(self):
        xs, ws = population_grid([1 / 3] * 3, [-3.0, 0.0, 3.0])
        self.assertAlmostEqual(sum(ws), 1.0, places=12)
        self.assertEqual(len(xs), len(ws))

    def test_grid_refinement_ll_stable(self):
        tw, tm = true3(3.0)
        lls = []
        for h in (0.04, 0.02, 0.01):
            xs, ws = population_grid(tw, tm, h=h)
            lls.append(loglik(xs, ws, [-1.5, 2.9, 3.1], [2 / 3, 1 / 6, 1 / 6]))
        self.assertLess(abs(lls[0] - lls[2]), 1e-5)
        self.assertLess(abs(lls[1] - lls[2]), 1e-6)

    def test_em_step_weights_sum_and_fixed_unchanged(self):
        xs, ws = population_grid([1 / 3] * 3, [-3.0, 0.0, 3.0], h=0.05)
        _, w_free = em_step(xs, ws, [-1.5, 2.9, 3.1], [2 / 3, 1 / 6, 1 / 6], True)
        _, w_fixed = em_step(xs, ws, [-1.5, 2.9, 3.1], [2 / 3, 1 / 6, 1 / 6], False)
        self.assertAlmostEqual(sum(w_free), 1.0, places=12)
        self.assertEqual(w_fixed, [2 / 3, 1 / 6, 1 / 6])

    def test_ll_monotone_along_em(self):
        tw, tm = true3(3.0)
        xs, ws = population_grid(tw, tm, h=0.05)
        means, weights = merged_split_init(3.0)
        prev = loglik(xs, ws, means, weights)
        for _ in range(60):
            means, weights = em_step(xs, ws, means, weights, True)
            cur = loglik(xs, ws, means, weights)
            self.assertGreaterEqual(cur, prev - 1e-12)
            prev = cur

    def test_true_parameters_are_stationary(self):
        tw, tm = true3(3.0)
        xs, ws = population_grid(tw, tm)
        self.assertLess(stationary_residual(xs, ws, tm, tw, True), 1e-9)


class TestFixedVsFree(unittest.TestCase):
    def test_fixed_stuck_free_escapes_true3(self):
        for a in (2.0, 3.0, 4.0):
            tw, tm = true3(a)
            xs, ws = population_grid(tw, tm)
            global_ll = loglik(xs, ws, tm, tw)
            means, weights = merged_split_init(a)
            fixed = run_em(xs, ws, means, weights, free_weights=False)
            free = run_em(xs, ws, means, weights, free_weights=True)
            self.assertGreater(global_ll - fixed["ll"], 0.05, f"a={a}")
            self.assertLess(global_ll - free["ll"], 1e-9, f"a={a}")
            for got, want in zip(sorted(free["means"]), tm):
                self.assertAlmostEqual(got, want, places=6)

    def test_fixed_stationary_is_not_free_stationary(self):
        # The fixed-weight local maximum is not even stationary once the
        # weights are freed: one free step moves the weights a lot.
        a = 3.0
        tw, tm = true3(a)
        xs, ws = population_grid(tw, tm)
        means, weights = merged_split_init(a)
        fixed = run_em(xs, ws, means, weights, free_weights=False)
        self.assertLess(
            stationary_residual(xs, ws, fixed["means"], weights, False), 1e-9)
        self.assertGreater(
            stationary_residual(xs, ws, fixed["means"], weights, True), 0.1)

    def test_overparameterised_fixed_stuck_free_escapes(self):
        # True 2 components, fitted 3, fixed equal weights: stuck.
        for a in (2.0, 3.0):
            xs, ws = population_grid([0.5, 0.5], [-a, a])
            global_ll = loglik(xs, ws, [-a, a], [0.5, 0.5])
            init_m, init_w = [-a, a - 0.1, a + 0.1], [1 / 3] * 3
            fixed = run_em(xs, ws, init_m, init_w, free_weights=False)
            free = run_em(xs, ws, init_m, init_w, free_weights=True,
                          max_iter=2000, tol=1e-10)
            self.assertGreater(global_ll - fixed["ll"], 0.04, f"a={a}")
            self.assertLess(global_ll - free["ll"], 1e-6, f"a={a}")
            self.assertAlmostEqual(free["weights"][0], 0.5, places=3)

    def test_clustered_census(self):
        out = clustered_census(a=3.0, trials=40)
        self.assertEqual(out[False]["success"], 0)
        self.assertEqual(out[True]["success"], 40)


class TestSaddle(unittest.TestCase):
    def test_duplicate_stationary_is_suboptimal_and_stationary(self):
        for a in (2.0, 3.0, 4.0):
            res = duplicate_stationary(a)
            self.assertLess(
                stationary_residual(res["xs"], res["ws"],
                                    res["means"], res["weights"], True), 1e-10)
            self.assertGreater(res["global_ll"] - res["ll"], 0.02)
            # Effective two-component fit: symmetric means, weights 1/2,1/4,1/4.
            m = res["means"]
            self.assertAlmostEqual(m[1], m[2], places=12)
            self.assertAlmostEqual(m[0], -m[1], places=6)
            self.assertAlmostEqual(res["weights"][0], 0.5, places=6)

    def test_split_direction_increases_ll_other_directions_decrease(self):
        res = duplicate_stationary(3.0)
        xs, ws, m, w = res["xs"], res["ws"], res["means"], res["weights"]
        base = res["ll"]
        for delta in (0.01, 0.05, 0.1):
            split = loglik(xs, ws, [m[0], m[1] - delta, m[2] + delta], w)
            self.assertGreater(split, base)
            # Quadratic growth along the unstable direction.
            self.assertAlmostEqual((split - base) / delta ** 2, 0.238,
                                   delta=0.01)
            weight_shift = loglik(
                xs, ws, m, [w[0] - delta, w[1] + delta / 2, w[2] + delta / 2])
            self.assertLess(weight_shift, base)
            mean_shift = loglik(xs, ws, [m[0] + delta, m[1], m[2]], w)
            self.assertLess(mean_shift, base)

    def test_exact_duplicate_never_escapes_but_perturbed_does(self):
        res = duplicate_stationary(3.0)
        xs, ws = res["xs"], res["ws"]
        stuck = run_em(xs, ws, res["means"], res["weights"], True, max_iter=50)
        self.assertAlmostEqual(stuck["means"][1], stuck["means"][2], places=12)
        m = res["means"]
        escaped = run_em(xs, ws, [m[0], m[1] - 0.01, m[2] + 0.01],
                         res["weights"], True)
        self.assertLess(res["global_ll"] - escaped["ll"], 1e-9)

    def test_escape_faster_when_separation_larger(self):
        iters = {}
        for a in (2.0, 4.0):
            res = duplicate_stationary(a)
            m = res["means"]
            esc = run_em(res["xs"], res["ws"],
                         [m[0], m[1] - 0.1, m[2] + 0.1], res["weights"], True)
            iters[a] = esc["iters"]
        self.assertGreater(iters[2.0], 10 * iters[4.0])


class TestSlowRegimes(unittest.TestCase):
    def test_split_pair_merges_algebraically(self):
        deltas = split_pair_delta(3.0)
        self.assertLess(deltas[2000], deltas[100])
        # delta^2 * t stays roughly constant (algebraic, not exponential).
        prod = [deltas[t] ** 2 * t for t in (500, 1000, 2000)]
        self.assertLess(max(prod) / min(prod), 1.3)
        for p in prod:
            self.assertAlmostEqual(p, 0.53, delta=0.1)

    def test_collapsed_saddle_escape_log_in_delta(self):
        # True +-a, fitted +-delta: symmetric map multiplier 1 + a^2.
        a = 3.0
        xs, ws = population_grid([0.5, 0.5], [-a, a])
        counts = {}
        for delta in (1e-3, 1e-9):
            means, weights, it = [-delta, delta], [0.5, 0.5], 0
            while means[1] < a / 2 and it < 1000:
                means, weights = em_step(xs, ws, means, weights, True)
                it += 1
            counts[delta] = it
            predicted = math.log((a / 2) / delta) / math.log(1 + a * a)
            self.assertAlmostEqual(it, predicted, delta=1.5)
        self.assertGreater(counts[1e-9], counts[1e-3])


class TestEmpirical(unittest.TestCase):
    def test_finite_sample_stuck_fraction_shrinks_with_n(self):
        stuck_small, total = empirical_stuck(2.0, 100, seeds=range(12))
        stuck_large, _ = empirical_stuck(2.0, 1000, seeds=range(12))
        self.assertGreaterEqual(stuck_small, 6)
        self.assertLessEqual(stuck_large, 2)
        self.assertLess(stuck_large, stuck_small)


if __name__ == "__main__":
    unittest.main()
