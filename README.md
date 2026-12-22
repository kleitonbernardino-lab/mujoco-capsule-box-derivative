# mujoco-capsule-box-derivative

[![CI](https://github.com/kleitonbernardino-lab/mujoco-capsule-box-derivative/actions/workflows/ci.yml/badge.svg)](https://github.com/kleitonbernardino-lab/mujoco-capsule-box-derivative/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python: 3.10 | 3.11 | 3.12](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://www.python.org/)

> **Analytical Jacobian and $C^1$-mollified capsule-box contact normal derivatives for MuJoCo state-transition differentiation (`mjd_transitionFD`) workflows.**

---

## 1. Overview

In trajectory optimization (iLQR, DDP, MPC) and system identification, finite-difference approximations of contact normal derivatives $\frac{\partial n}{\partial q}$ across box Voronoi boundaries (faces, edges, and corners) exhibit step discontinuities in $\frac{\partial y}{\partial x}$ when a contact witness point crosses a facet edge.

`CapsuleBoxContactDerivativeSolver` provides an analytical, $C^1$-continuous contact derivative module:
1. **Exact $C^1$ Odd-Symmetric Mollified Projection:** Smooth quadratic Hermite transition over $[b_i - \epsilon_m, b_i + \epsilon_m]$ and $[-b_i - \epsilon_m, -b_i + \epsilon_m]$ matching both value and first derivative ($1 \to 0$) at every boundary without discontinuity.
2. **Closed-Form Spatial & Joint-Space Jacobians:** Exact $\frac{\partial d}{\partial x}$, $\frac{\partial n}{\partial x}$ (satisfying $n^T \frac{\partial n}{\partial x} = 0$), capsule segment witness projection $p(s^*)$, and generalized joint mapping through $J_v(q)$.
3. **Measured Single-Pass Speedup:** Single-pass analytical evaluation is **~1.9x faster** than geometry-only 6-point centered finite differencing (**~5.5x** vs 6 full manifold evaluations) on Python 3.11 / NumPy while agreeing with centered finite differences to $< 10^{-6}$ across faces, edges, corners, and interior mollification bands.

---

## 2. Mathematical Formulation

### A. $C^1$-Continuous Mollified Facet Projection
For witness coordinate $x_i \in \mathbb{R}$, box half-extent $b_i > 0$, and boundary half-width $0 < \epsilon_m < b_i$, let $u = |x_i|$ and $t = \frac{u - (b_i - \epsilon_m)}{2\epsilon_m} \in [0, 1]$ inside the transition band:

$$f_+(u) = \begin{cases} u, & u \le b_i - \epsilon_m \\ (b_i - \epsilon_m) + \epsilon_m (2t - t^2), & b_i - \epsilon_m < u < b_i + \epsilon_m \\ b_i, & u \ge b_i + \epsilon_m \end{cases}$$

Extending by odd symmetry $y_i = \operatorname{sign}(x_i)\, f_+(|x_i|)$ yields diagonal Jacobian $D_y = \frac{\partial y}{\partial x}$ with $D_{ii} = 1 - t \in [0, 1]$ continuous everywhere on $\mathbb{R}$.

### B. Analytical Contact Derivatives & Generalized Coordinates
With $\Delta = x - y$, distance $d = \|\Delta\|_2 - r$, unit normal $n = \frac{\Delta}{\|\Delta\|_2}$, and body translational Jacobian $J_v(q) = \frac{\partial x}{\partial q}$:

$$\frac{\partial d}{\partial x} = n^T (I - D_y), \qquad \frac{\partial n}{\partial x} = \frac{1}{\|\Delta\|_2} (I - n n^T) (I - D_y)$$

$$\frac{\partial d}{\partial q} = \frac{\partial d}{\partial x} J_v(q), \qquad \frac{\partial n}{\partial q} = \frac{\partial n}{\partial x} J_v(q)$$

---

## 3. Quickstart & Usage

```bash
git clone https://github.com/kleitonbernardino-lab/mujoco-capsule-box-derivative.git
cd mujoco-capsule-box-derivative
pip install -e .
```

```python
import numpy as np
from mujoco_capsule_box_derivative import CapsuleBoxContactDerivativeSolver

solver = CapsuleBoxContactDerivativeSolver(
    box_half_extents=np.array([0.1, 0.1, 0.1]),
    capsule_radius=0.02,
    mollify_eps=1e-4,
)

capsule_pt = np.array([0.15, 0.05, 0.0])
manifold = solver.compute_manifold(capsule_pt)

print(f"Contact distance: {manifold.distance:.4f} m")
print(f"Contact normal:   {manifold.normal}")
print(f"dn/dx Jacobian shape: {manifold.dn_dx.shape}")
```

---

## 4. Verification & Unit Tests

```bash
pytest tests/ -v
```

`10/10` unit tests verify:
- Positive and negative face, edge, and corner centered finite-difference parity ($|\Delta \nabla d|_\infty < 10^{-6}$, $|\Delta J_n|_\infty < 10^{-5}$).
- Exact $C^0$ and $C^1$ continuity at $\pm(b_i - \epsilon_m)$ and $\pm(b_i + \epsilon_m)$ plus FD agreement inside the transition band.
- Tangential orthogonality $n^T \frac{\partial n}{\partial x} = 0$, capsule segment witness refinement, joint-space chain rule, timing speedup, and input validation.

---

## 5. Citation

```bibtex
@software{bernardino2026mujococontact,
  author = {Bernardino, Kleiton},
  title = {mujoco-capsule-box-derivative: Analytical Jacobian and Mollified Contact Derivatives for MuJoCo Physics Engine},
  year = {2026},
  url = {https://github.com/kleitonbernardino-lab/mujoco-capsule-box-derivative}
}
```

---

## 6. License
Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.

## Scope & Limitations

- **Exterior / grazing contact domain (box interior not modeled):** The analytical $C^1$-mollified projection applies to witness points outside or within the surface transition band of the box. Deep interior penetration (where the capsule witness point lies strictly inside the box half-extents with zero exterior normal projection) is outside the modeled domain.
- **Standalone NumPy kernel & host-dependent timings:** This showcase kernel executes independently without requiring a `mujoco` binary installation; measured speedup ratios (`~1.9x` vs geometry-only 6-point centered FD) vary with host CPU and NumPy BLAS backend.
