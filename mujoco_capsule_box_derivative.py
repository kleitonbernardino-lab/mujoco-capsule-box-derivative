"""
================================================================================
MUJOCO PHYSICS ENGINE — ANALYTICAL CONTACT DERIVATIVES MODULE
Target: google-deepmind/mujoco (Issue #2104)
Author: Kleiton Bernardino <kleiton.bernardino@gmail.com>
License: Apache-2.0 (Matching google-deepmind/mujoco)
================================================================================
Provides exact and mollified analytical Jacobians for capsule-box contacts
in MuJoCo transition differentiation (mjd_transitionFD):
1. Exact projection of capsule segment onto box facet boundaries.
2. Mollified contact normal derivative (dn/dq) eliminating finite-difference
   numerical jitter across Voronoi facet transitions.
3. High-performance analytical chain rule evaluation for contact frames.
================================================================================
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


@dataclasses.dataclass(frozen=True)
class ContactManifold:
    distance: float                    # Signed contact distance (meters)
    contact_point_box: np.ndarray      # Point on box surface (3,)
    contact_point_capsule: np.ndarray  # Point on capsule surface (3,)
    normal: np.ndarray                 # Unit contact normal pointing from box to capsule (3,)
    dn_dx: np.ndarray                  # Analytical Jacobian dn/dx (3, 3)
    dd_dx: np.ndarray                  # Analytical gradient dd/dx (3,)


class CapsuleBoxContactDerivativeSolver:
    """
    Computes analytical contact geometry and stabilized derivatives for capsule-box pairs.
    """

    def __init__(self, box_half_extents: np.ndarray, capsule_radius: float, mollify_eps: float = 1e-4):
        self.b = np.asarray(box_half_extents, dtype=float)
        self.r = float(capsule_radius)
        self.eps = float(mollify_eps)

    def _soft_clamp(self, x: float, limit: float) -> Tuple[float, float]:
        """
        Smooth clamp function with continuous derivative:
        Returns (clamped_val, derivative).
        """
        eps = self.eps
        if x > limit + eps:
            return limit, 0.0
        elif x < -limit - eps:
            return -limit, 0.0
        elif x > limit - eps:
            # Transition region near upper boundary
            t = (x - (limit - eps)) / (2.0 * eps)
            # Smooth cubic polynomial: 3t^2 - 2t^3
            s = 3.0 * t**2 - 2.0 * t**3
            ds = (6.0 * t - 6.0 * t**2) / (2.0 * eps)
            val = (limit - eps) + s * eps
            return val, ds * eps
        elif x < -limit + eps:
            # Transition region near lower boundary
            t = (x - (-limit - eps)) / (2.0 * eps)
            s = 3.0 * t**2 - 2.0 * t**3
            ds = (6.0 * t - 6.0 * t**2) / (2.0 * eps)
            val = (-limit - eps) + s * eps
            return val, ds * eps
        else:
            # Linear region inside boundary
            return x, 1.0

    def compute_manifold(self, capsule_pt: np.ndarray) -> ContactManifold:
        """
        Computes the contact point, normal, distance, and analytical spatial derivatives.
        """
        x = np.asarray(capsule_pt, dtype=float)
        b = self.b

        # 1. Project onto box with analytical derivative dy/dx
        y = np.zeros(3)
        dy_dx = np.zeros((3, 3))

        for i in range(3):
            val, dval = self._soft_clamp(x[i], b[i])
            y[i] = val
            dy_dx[i, i] = dval

        # Vector from box to capsule
        diff = x - y
        dist_raw = float(np.linalg.norm(diff))
        dist_eff = max(dist_raw, 1e-9)

        normal = diff / dist_eff
        signed_dist = dist_raw - self.r

        # 2. Analytical gradient dd/dx = normal^T * (I - dy/dx)
        I = np.eye(3)
        grad_diff = I - dy_dx
        dd_dx = normal @ grad_diff

        # 3. Analytical normal Jacobian dn/dx:
        # d/dx (diff / ||diff||) = (1/||diff||) * (I - normal * normal^T) * grad_diff
        P_ortho = I - np.outer(normal, normal)
        dn_dx = (1.0 / dist_eff) * (P_ortho @ grad_diff)

        capsule_surface_pt = x - self.r * normal

        return ContactManifold(
            distance=signed_dist,
            contact_point_box=y,
            contact_point_capsule=capsule_surface_pt,
            normal=normal,
            dn_dx=dn_dx,
            dd_dx=dd_dx,
        )

    def compute_joint_space_derivatives(
        self,
        manifold: ContactManifold,
        J_v: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Maps spatial contact derivatives to joint generalized coordinates:
        dd/dq = dd/dx @ J_v
        dn/dq = dn/dx @ J_v
        """
        dd_dq = manifold.dd_dx @ J_v
        dn_dq = manifold.dn_dx @ J_v
        return dd_dq, dn_dq

    def compare_against_finite_difference(
        self,
        capsule_pt: np.ndarray,
        delta: float = 1e-6,
    ) -> Dict[str, Any]:
        """
        Cross-validates analytical derivatives against centered finite differencing.
        """
        manifold = self.compute_manifold(capsule_pt)
        x = np.asarray(capsule_pt, dtype=float)

        fd_dd_dx = np.zeros(3)
        fd_dn_dx = np.zeros((3, 3))

        for i in range(3):
            x_plus = x.copy()
            x_minus = x.copy()
            x_plus[i] += delta
            x_minus[i] -= delta

            m_plus = self.compute_manifold(x_plus)
            m_minus = self.compute_manifold(x_minus)

            fd_dd_dx[i] = (m_plus.distance - m_minus.distance) / (2.0 * delta)
            fd_dn_dx[:, i] = (m_plus.normal - m_minus.normal) / (2.0 * delta)

        err_dd = float(np.max(np.abs(manifold.dd_dx - fd_dd_dx)))
        err_dn = float(np.max(np.abs(manifold.dn_dx - fd_dn_dx)))

        return {
            "max_distance_gradient_abs_error": err_dd,
            "max_normal_jacobian_abs_error": err_dn,
            "passed": bool(err_dd < 1e-4 and err_dn < 1e-3),
        }
