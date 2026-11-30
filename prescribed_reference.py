"""Finite-difference reference for the two prescribed-load experiments."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_banded


def reference_field(source, intervals, points):
    """Solve the centered finite-difference equations with u(-20)=u(20)=0."""
    nodes = np.linspace(-20.0, 20.0, intervals + 1)
    x = nodes[1:-1]
    h = nodes[1] - nodes[0]
    if source == "odd":
        load = 25 * x / 0.4**2 * np.exp(-x**2 / (2 * 0.4**2))
        lam = 10
    elif source == "asymmetric":
        load = 12 * (1 / np.cosh(2*(x-0.3))**2 - 0.5 / np.cosh(2*(x+0.7))**2)
        lam = 5
    else:
        raise ValueError(f"Unknown load {source!r}")
    u = np.zeros_like(nodes)
    jacobian = np.full((3, intervals-1), -1 / h**2)
    for _ in range(15):
        v = u[1:-1]
        jacobian[1] = 2 / h**2 + 1 + lam * (np.cosh(v) - 1)
        residual = (2*v - u[2:] - u[:-2]) / h**2 + v + lam*(np.sinh(v)-v) - load
        update = solve_banded((1, 1), jacobian, residual)
        u[1:-1] -= update
        if np.max(abs(update)) < 1e-12:
            spline = CubicSpline(nodes, u)
            return np.stack((spline(points), spline(points, 1)))
    raise RuntimeError(f"Finite-difference Newton solve failed for {source}")
