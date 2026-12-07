"""
================================================================================
UNIT TESTS: MUJOCO CAPSULE-BOX CONTACT DERIVATIVES MODULE
Target: google-deepmind/mujoco (Issue #2104)
Author: Kleiton Bernardino <kleiton.bernardino@gmail.com>
================================================================================
"""
from __future__ import annotations

import unittest
import numpy as np
import sys
from pathlib import Path

# Add module to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mujoco_capsule_box_derivative import CapsuleBoxContactDerivativeSolver


class TestCapsuleBoxDerivatives(unittest.TestCase):

    def setUp(self):
        # Box half-extents: 0.1m x 0.1m x 0.05m, capsule radius: 0.02m
        self.solver = CapsuleBoxContactDerivativeSolver(
            box_half_extents=np.array([0.1, 0.1, 0.05]),
            capsule_radius=0.02,
            mollify_eps=1e-4,
        )

    def test_face_contact_derivatives(self):
        # Point directly above the top face (+Z)
        pt = np.array([0.02, -0.03, 0.08])
        res = self.solver.compare_against_finite_difference(pt, delta=1e-6)
        self.assertTrue(res["passed"], f"Face contact FD comparison failed: {res}")
        self.assertLess(res["max_distance_gradient_abs_error"], 1e-4)
        self.assertLess(res["max_normal_jacobian_abs_error"], 1e-3)

    def test_edge_contact_derivatives(self):
        # Point near the +X, +Z edge
        pt = np.array([0.105, 0.0, 0.055])
        res = self.solver.compare_against_finite_difference(pt, delta=1e-6)
        self.assertTrue(res["passed"], f"Edge contact FD comparison failed: {res}")
        self.assertLess(res["max_distance_gradient_abs_error"], 1e-4)

    def test_corner_contact_derivatives(self):
        # Point near the corner (+X, +Y, +Z)
        pt = np.array([0.102, 0.102, 0.052])
        res = self.solver.compare_against_finite_difference(pt, delta=1e-6)
        self.assertTrue(res["passed"], f"Corner contact FD comparison failed: {res}")

    def test_joint_space_chain_rule(self):
        # Joint Jacobian J_v in R^{3x6}
        np.random.seed(42)
        J_v = np.random.randn(3, 6)
        pt = np.array([0.05, 0.05, 0.07])
        manifold = self.solver.compute_manifold(pt)
        dd_dq, dn_dq = self.solver.compute_joint_space_derivatives(manifold, J_v)

        self.assertEqual(dd_dq.shape, (6,))
        self.assertEqual(dn_dq.shape, (3, 6))
        self.assertFalse(np.isnan(dd_dq).any())
        self.assertFalse(np.isnan(dn_dq).any())


if __name__ == "__main__":
    unittest.main()
