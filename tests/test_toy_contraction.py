from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "theory" / "code"))

import toy_contraction as toy  # noqa: E402


class ToyContractionTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.x_true, self.A, self.b = toy.make_instances(rng, 64)
        self.x = np.exp(1j * rng.uniform(-np.pi, np.pi, self.x_true.shape))
        self.rng = rng

    def test_operator_is_a_scaled_isometry(self):
        gram = np.einsum("bmn,bmk->bnk", self.A.conj(), self.A)
        np.testing.assert_allclose(gram, toy.N_MASKS * np.eye(toy.N_PIX)[None] * np.ones((64, 1, 1)), atol=1e-12)

    def test_lyapunov_is_the_phase_invariant_distance(self):
        phis = np.linspace(0, 2 * np.pi, 20001)[:, None, None]
        brute = np.sum(np.abs(self.x[None] - np.exp(1j * phis) * self.x_true[None]) ** 2, axis=-1).min(axis=0)
        np.testing.assert_allclose(toy.lyapunov(self.x, self.x_true), brute, atol=1e-6)
        e = toy.aligned_error(self.x, self.x_true)
        np.testing.assert_allclose(np.sum(np.abs(e) ** 2, axis=-1), toy.lyapunov(self.x, self.x_true), atol=1e-12)

    def test_gradients_match_finite_differences(self):
        """g_d is the gradient in real coordinates: f(x + t h) - f(x - t h) = 2 t Re<g, h> + O(t^3)."""
        y = self.b**2

        def losses(x):
            mag = np.abs(toy.forward(self.A, x))
            return {"WF": 0.25 * np.mean((mag**2 - y) ** 2, axis=-1), "AF": 0.5 * np.mean((mag - self.b) ** 2, axis=-1)}

        h = self.rng.normal(size=self.x.shape) + 1j * self.rng.normal(size=self.x.shape)
        t = 1e-6
        plus, minus = losses(self.x + t * h), losses(self.x - t * h)
        for kind in ("WF", "AF"):
            g = toy.gradient(kind, self.x, self.A, self.b)
            analytic = np.sum(g.conj() * h, axis=-1).real
            np.testing.assert_allclose((plus[kind] - minus[kind]) / (2 * t), analytic, rtol=1e-5, atol=1e-8)

    def test_solution_is_a_fixed_point_and_coordinates_round_trip(self):
        for kind in toy.KINDS:
            np.testing.assert_allclose(toy.apply(kind, 1.0, self.x_true, self.A, self.b), self.x_true, atol=1e-10)
        delta = self.rng.uniform(-3, 3, (5, 2))
        x = toy.from_coords(delta, self.x_true[0])
        np.testing.assert_allclose(toy.phase_coords(x, self.x_true[0]), delta, atol=1e-12)

    def test_certificate_bounds_the_quotient(self):
        """Q_d <= q_d (Eq. (expansion) of the paper) and the certificate equals 1 - 2 eta mu of Proposition 1."""
        etas = {"WF": 2.6, "TWF": 1.3, "AF": 5.2, "RAF": 29.0}
        Q, q = toy.quotients(self.x, self.x_true, self.A, self.b, etas)
        self.assertTrue(np.all(Q <= q + 1e-10))
        v = toy.lyapunov(self.x, self.x_true)
        e = toy.aligned_error(self.x, self.x_true)
        for j, kind in enumerate(toy.KINDS):
            G = (self.x - toy.apply(kind, etas[kind], self.x, self.A, self.b)) / etas[kind]  # gradient mapping
            mu = (np.sum(G.conj() * e, axis=-1).real - 0.5 * etas[kind] * np.sum(np.abs(G) ** 2, axis=-1)) / v
            np.testing.assert_allclose(q[j], 1 - 2 * etas[kind] * mu, atol=1e-10)

    def test_oracle_is_at_least_as_good_as_every_operator_at_each_state(self):
        etas = {"WF": 2.6, "TWF": 1.3, "AF": 5.2, "RAF": 29.0}
        x0 = toy.spectral_init(self.A, self.b)
        v, picks, xs = toy.rollout("oracle", x0, self.x_true, self.A, self.b, etas, k_max=5)
        for k in range(len(picks)):
            Q, _ = toy.quotients(xs[k], self.x_true, self.A, self.b, etas)
            active = picks[k] >= 0
            np.testing.assert_allclose((v[k + 1] / np.maximum(v[k], 1e-300))[active], Q.min(axis=0)[active], rtol=1e-9)

    def test_region_certificates_bound_the_rollouts_that_start_inside(self):
        """The distance of the grid points is that of the model; the suprema are nondecreasing in the radius; a
        rollout that starts in a certified ball contracts at every step and needs at most the certified bound."""
        etas = {"WF": 2.6, "TWF": 1.3, "AF": 5.2, "RAF": 29.0}
        delta, r, step = toy.region_points(91)
        np.testing.assert_allclose(r**2, toy.lyapunov(toy.from_coords(delta, self.x_true[0]), self.x_true[0]), atol=1e-9)
        r_tab, sup, radius = toy.region_certificates(self.x_true, self.A, self.b, etas, delta, r, step)
        self.assertTrue(np.all(sup[:, :, 1:] >= sup[:, :, :-1]))  # inf where an instance is no longer evaluated
        self.assertTrue(np.all(radius[0] <= radius[1] + 1e-12))  # Q <= q: the actual quotient fails no earlier
        self.assertTrue(np.all(radius[0][:, -1] >= radius[0][:, :-1].max(axis=1) - 1e-12))  # the oracle's ball is largest
        x0 = toy.spectral_init(self.A, self.b)
        v0 = toy.lyapunov(x0, self.x_true)
        for j, name in enumerate(toy.POLICIES):
            inside = np.sqrt(v0) < radius[0][:, j]
            v = toy.rollout(name, x0[inside], self.x_true[inside], self.A[inside], self.b[inside], etas)[0]
            self.assertTrue(np.all(v[1:][v[:-1] > toy.TOL] < v[:-1][v[:-1] > toy.TOL]))
            bound = toy.envelope_iterations(r_tab, sup[inside, j], v0[inside], step)
            self.assertTrue(np.all(toy.iterations(v) <= bound))

    def test_envelope_of_a_constant_factor(self):
        """With rho = 0.09 everywhere, V_0 = 1 is at 3.9e-10 after 9 iterations and at 3.5e-11 after 10."""
        its = toy.envelope_iterations(np.array([0.5, 3.0]), np.full((1, 2), 0.09), np.array([1.0]), margin=0.0)
        self.assertEqual(its[0], 10)


if __name__ == "__main__":
    unittest.main()
