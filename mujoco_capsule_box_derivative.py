"""
Analytical Jacobian and C1-continuous mollified capsule-box contact normal
derivatives for MuJoCo state-transition differentiation workflows.

Author: Kleiton Bernardino <kleiton.bernardino@gmail.com>
License: Apache-2.0
"""
from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, Tuple

import numpy as np


@dataclasses.dataclass(frozen=True)
class ContactManifold:
    distance: float                    # Signed contact distance (meters)
    contact_point_box: np.ndarray      # Projected point on box surface (3,)
    contact_point_capsule: np.ndarray  # Witness point on capsule surface (3,)
    normal: np.ndarray                 # Unit contact normal pointing from box to capsule (3,)
    dn_dx: np.ndarray                  # Analytical Jacobian dn/dx (3, 3)
    dd_dx: np.ndarray                  # Analytical gradient dd/dx (3,)


class CapsuleBoxContactDerivativeSolver:
    """
    Computes analytical contact geometry and C1-stabilized spatial/joint-space
    derivatives for capsule-box pairs across face, edge, and corner Voronoi
    boundaries.
    """

    def __init__(
        self,
        box_half_extents: np.ndarray,
        capsule_radius: float,
        mollify_eps: float = 1e-4,
    ):
        b = np.asarray(box_half_extents, dtype=float)
        if b.shape != (3,) or not np.all(np.isfinite(b)) or np.any(b <= 0.0):
            raise ValueError("box_half_extents must be a positive finite 3D vector")
        if not math.isfinite(capsule_radius) or capsule_radius <= 0.0:
            raise ValueError("capsule_radius must be finite and > 0")
        if not math.isfinite(mollify_eps) or mollify_eps <= 0.0 or np.any(mollify_eps >= b):
            raise ValueError("mollify_eps must satisfy 0 < mollify_eps < min(box_half_extents)")

        self.b = b
        self.r = float(capsule_radius)
        self.eps = float(mollify_eps)

    def _soft_clamp_pos(self, u: float, limit: float) -> Tuple[float, float]:
        """
        Exact C1 Hermite quadratic clamp on u >= 0 over transition band
        [limit - eps, limit + eps]:
          - u <= limit - eps: f(u) = u, f'(u) = 1
          - u >= limit + eps: f(u) = limit, f'(u) = 0
          - transition t = (u - (limit - eps)) / (2 * eps) in [0, 1]:
              f(u) = (limit - eps) + eps * (2*t - t^2), f'(u) = 1 - t
        """
        eps = self.eps
        low = limit - eps
        high = limit + eps
        if u <= low:
            return u, 1.0
        if u >= high:
            return limit, 0.0
        t = (u - low) / (2.0 * eps)
        val = low + eps * (2.0 * t - t * t)
        dval = 1.0 - t
        return val, dval

    def _soft_clamp(self, x: float, limit: float) -> Tuple[float, float]:
        """
        Odd-symmetric C1-smooth clamp f(-x) = -f(x), f'(-x) = f'(x).
        """
        if x >= 0.0:
            return self._soft_clamp_pos(x, limit)
        val_pos, dval_pos = self._soft_clamp_pos(-x, limit)
        return -val_pos, dval_pos

    def compute_manifold(self, capsule_pt: np.ndarray) -> ContactManifold:
        """
        Computes the contact point, normal, signed distance, and analytical
        spatial derivatives with respect to a 3D capsule axis witness point x.
        """
        x = np.asarray(capsule_pt, dtype=float)
        if x.shape != (3,) or not np.all(np.isfinite(x)):
            raise ValueError("capsule_pt must be a finite 3D vector")
        b = self.b

        y = np.zeros(3, dtype=float)
        d_diag = np.zeros(3, dtype=float)
        for i in range(3):
            val, dval = self._soft_clamp(float(x[i]), float(b[i]))
            y[i] = val
            d_diag[i] = dval

        diff = x - y
        dist_raw = float(np.linalg.norm(diff))
        dist_eff = max(dist_raw, 1e-12)

        if dist_raw > 1e-12:
            normal = diff / dist_raw
        else:
            # Nearest-facet fallback when witness point lies inside box
            margins = b - np.abs(x)
            idx = int(np.argmin(margins))
            normal = np.zeros(3, dtype=float)
            normal[idx] = 1.0 if x[idx] >= 0.0 else -1.0

        signed_dist = dist_raw - self.r

        # grad_diff = I - diag(dy/dx) = diag(1 - d_diag)
        one_minus_d = 1.0 - d_diag
        dd_dx = normal * one_minus_d
        p_ortho = np.eye(3, dtype=float) - np.outer(normal, normal)
        dn_dx = (1.0 / dist_eff) * (p_ortho * one_minus_d[None, :])

        capsule_surface_pt = x - self.r * normal

        return ContactManifold(
            distance=signed_dist,
            contact_point_box=y,
            contact_point_capsule=capsule_surface_pt,
            normal=normal,
            dn_dx=dn_dx,
            dd_dx=dd_dx,
        )

    def compute_segment_manifold(
        self,
        seg_a: np.ndarray,
        seg_b: np.ndarray,
        samples: int = 17,
    ) -> Tuple[ContactManifold, float]:
        """
        Finds the closest witness parameter s* in [0, 1] along capsule axis
        segment p(s) = (1 - s)*seg_a + s*seg_b via golden-section refinement
        and returns (ContactManifold at p(s*), s*).
        """
        a = np.asarray(seg_a, dtype=float)
        b_pt = np.asarray(seg_b, dtype=float)
        if a.shape != (3,) or b_pt.shape != (3,) or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b_pt))):
            raise ValueError("seg_a and seg_b must be finite 3D vectors")

        grid = np.linspace(0.0, 1.0, max(int(samples), 3))
        dists = [self.compute_manifold((1.0 - s) * a + s * b_pt).distance for s in grid]
        best_i = int(np.argmin(dists))
        lo = float(grid[max(0, best_i - 1)])
        hi = float(grid[min(len(grid) - 1, best_i + 1)])

        gr = (math.sqrt(5.0) - 1.0) / 2.0
        c = hi - gr * (hi - lo)
        d = lo + gr * (hi - lo)
        fc = self.compute_manifold((1.0 - c) * a + c * b_pt).distance
        fd = self.compute_manifold((1.0 - d) * a + d * b_pt).distance
        for _ in range(28):
            if fc < fd:
                hi, d, fd = d, c, fc
                c = hi - gr * (hi - lo)
                fc = self.compute_manifold((1.0 - c) * a + c * b_pt).distance
            else:
                lo, c, fc = c, d, fd
                d = lo + gr * (hi - lo)
                fd = self.compute_manifold((1.0 - d) * a + d * b_pt).distance

        s_star = 0.5 * (lo + hi)
        return self.compute_manifold((1.0 - s_star) * a + s_star * b_pt), s_star

    def compute_joint_space_derivatives(
        self,
        manifold: ContactManifold,
        J_v: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Maps spatial contact derivatives to generalized joint coordinates:
          dd/dq = dd/dx @ J_v,  dn/dq = dn/dx @ J_v
        """
        jv = np.asarray(J_v, dtype=float)
        if jv.ndim != 2 or jv.shape[0] != 3 or not np.all(np.isfinite(jv)):
            raise ValueError("J_v must be a finite (3, nv) Jacobian matrix")
        return manifold.dd_dx @ jv, manifold.dn_dx @ jv

    def compare_against_finite_difference(
        self,
        capsule_pt: np.ndarray,
        delta: float = 1e-6,
    ) -> Dict[str, Any]:
        """
        Cross-validates analytical derivatives against 6-evaluation centered
        finite differencing.
        """
        manifold = self.compute_manifold(capsule_pt)
        x = np.asarray(capsule_pt, dtype=float)

        fd_dd_dx = np.zeros(3, dtype=float)
        fd_dn_dx = np.zeros((3, 3), dtype=float)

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
            "passed": bool(err_dd < 1e-6 and err_dn < 1e-5),
        }
