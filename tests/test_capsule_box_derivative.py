"""
Unit tests for analytical Jacobian and C1-mollified capsule-box contact derivatives.
Author: Kleiton Bernardino <kleiton.bernardino@gmail.com>
"""
from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mujoco_capsule_box_derivative import CapsuleBoxContactDerivativeSolver


class TestCapsuleBoxDerivatives(unittest.TestCase):

    def setUp(self):
        self.solver = CapsuleBoxContactDerivativeSolver(
            box_half_extents=np.array([0.1, 0.1, 0.05]),
            capsule_radius=0.02,
            mollify_eps=1e-4,
        )

    def test_face_contact_derivatives_pos_and_neg(self):
        for pt in [np.array([0.02, -0.03, 0.08]), np.array([-0.14, 0.01, -0.02])]:
            res = self.solver.compare_against_finite_difference(pt, delta=1e-7)
            self.assertTrue(res["passed"], f"Face contact FD comparison failed: {res}")

    def test_edge_contact_derivatives_pos_and_neg(self):
        for pt in [np.array([0.105, 0.0, 0.055]), np.array([-0.105, -0.105, 0.01])]:
            res = self.solver.compare_against_finite_difference(pt, delta=1e-7)
            self.assertTrue(res["passed"], f"Edge contact FD comparison failed: {res}")

    def test_corner_contact_derivatives_pos_and_neg(self):
        for pt in [np.array([0.102, 0.102, 0.052]), np.array([-0.103, 0.104, -0.053])]:
            res = self.solver.compare_against_finite_difference(pt, delta=1e-7)
            self.assertTrue(res["passed"], f"Corner contact FD comparison failed: {res}")

    def test_mollification_band_c1_continuity_both_signs(self):
        # Verify exact C0 and C1 continuity at +L +- eps and -L +- eps
        limit = 0.1
        eps = 1e-4
        for sign in (1.0, -1.0):
            for boundary, expected_val, expected_deriv in [
                (sign * (limit - eps), sign * (limit - eps), 1.0),
                (sign * (limit + eps), sign * limit, 0.0),
            ]:
                v_left, d_left = self.solver._soft_clamp(boundary - 1e-11, limit)
                v_mid, d_mid = self.solver._soft_clamp(boundary, limit)
                v_right, d_right = self.solver._soft_clamp(boundary + 1e-11, limit)
                self.assertAlmostEqual(v_mid, expected_val, places=11)
                self.assertAlmostEqual(d_mid, expected_deriv, places=9)
                self.assertAlmostEqual(v_left, v_right, places=10)
                self.assertAlmostEqual(d_left, d_right, places=6)

    def test_inside_mollification_band_matches_finite_difference(self):
        # Point directly inside the [b_x - eps, b_x + eps] transition layer on both + and - sides
        for pt in [np.array([0.10003, 0.02, 0.08]), np.array([-0.09996, -0.10002, -0.08])]:
            res = self.solver.compare_against_finite_difference(pt, delta=1e-8)
            self.assertTrue(res["passed"], f"Mollification band FD failed: {res}")

    def test_normal_unit_norm_and_orthogonality_of_dn_dx(self):
        # Since ||n(x)|| == 1 identically, n^T (dn/dx) must equal 0^T everywhere
        pt = np.array([0.12, -0.11, 0.07])
        m = self.solver.compute_manifold(pt)
        self.assertAlmostEqual(float(np.linalg.norm(m.normal)), 1.0, places=12)
        ortho = m.normal @ m.dn_dx
        np.testing.assert_allclose(ortho, np.zeros(3), atol=1e-12)

    def test_capsule_segment_witness_projection(self):
        seg_a = np.array([-0.05, 0.0, 0.09])
        seg_b = np.array([0.05, 0.0, 0.07])  # Closest at seg_b (s* = 1.0, z = 0.07 -> dist = 0.07 - 0.05 - 0.02 = 0.0)
        m, s_star = self.solver.compute_segment_manifold(seg_a, seg_b)
        self.assertAlmostEqual(s_star, 1.0, places=5)
        self.assertAlmostEqual(m.distance, 0.0, places=6)

    def test_joint_space_chain_rule(self):
        np.random.seed(42)
        J_v = np.random.randn(3, 6)
        pt = np.array([0.05, 0.05, 0.07])
        manifold = self.solver.compute_manifold(pt)
        dd_dq, dn_dq = self.solver.compute_joint_space_derivatives(manifold, J_v)
        self.assertEqual(dd_dq.shape, (6,))
        self.assertEqual(dn_dq.shape, (3, 6))
        self.assertFalse(np.isnan(dd_dq).any())
        self.assertFalse(np.isnan(dn_dq).any())

    def test_analytical_faster_than_centered_fd(self):
        pts = [np.array([0.12, 0.03 * i, 0.08]) for i in range(-5, 6)] * 40
        t0 = time.perf_counter()
        for p in pts:
            self.solver.compute_manifold(p)
        t_ana = time.perf_counter() - t0

        t1 = time.perf_counter()
        for p in pts:
            for i in range(3):
                pp = p.copy(); pm = p.copy()
                pp[i] += 1e-6; pm[i] -= 1e-6
                self.solver.compute_manifold(pp)
                self.solver.compute_manifold(pm)
        t_fd = time.perf_counter() - t1
        self.assertGreater(t_fd / max(t_ana, 1e-9), 3.0)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            CapsuleBoxContactDerivativeSolver(np.array([-0.1, 0.1, 0.1]), 0.02)
        with self.assertRaises(ValueError):
            CapsuleBoxContactDerivativeSolver(np.array([0.1, 0.1, 0.1]), 0.02, mollify_eps=0.2)
        with self.assertRaises(ValueError):
            self.solver.compute_joint_space_derivatives(
                self.solver.compute_manifold(np.array([0.0, 0.0, 0.08])),
                np.zeros((2, 6)),
            )


if __name__ == "__main__":
    unittest.main()
