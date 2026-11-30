"""Recompute the two-double-site example in Section 4.2.

Run python3 check_two_site_release.py with mpmath, NumPy and SciPy.
Both squared half-gaps are free to vary on the nonnegative half-line.
"""

import mpmath as mp
import numpy as np
from scipy.optimize import minimize

from check_release import gram, inner_products, kernel_polynomials


def fit(sites, target_basis, target, target_norm_sq, epsilon, inner, initial):
    """Minimize the scaled squared H1 error after refitting the linear coefficients."""
    def objective(parameters):
        shifts = [epsilon * float(value) for value in parameters[:2]]
        radii = [epsilon * float(value) for value in parameters[2:]]
        basis, half_gaps = [], []
        for site, shift, q in zip(sites, shifts, radii):
            mean = site + shift
            h = mp.sqrt(q)
            half_gaps.append(h)
            if h:
                basis.extend([(mean - h, 0), (mean + h, 0)])
            else:
                basis.extend([(mean, 0), (mean, 1)])

        def target_dot(site, order):
            return mp.fsum(weight * inner(site, order, b, k)
                           for weight, (b, k) in zip(target, target_basis))

        rhs = mp.matrix([target_dot(b, k) for b, k in basis])
        weights = mp.lu_solve(gram(basis, inner), rhs)
        error = (target_norm_sq - mp.fdot(weights, rhs)) / epsilon**2

        def residual_dot(site, order):
            return mp.fsum(weight * inner(site, order, b, k)
                           for weight, (b, k) in zip(weights, basis)) - target_dot(site, order)

        mean_slopes, radius_slopes = [], []
        for i, h in enumerate(half_gaps):
            j = 2 * i
            left, right = basis[j][0], basis[j+1][0]
            if h:
                dl = weights[j] * residual_dot(left, 1)
                dr = weights[j+1] * residual_dot(right, 1)
                mean_slopes.append(dl + dr)
                radius_slopes.append((dr - dl) / (2*h))
            else:
                # At coincidence the continuous basis is the average and the
                # centered divided difference. Their q derivatives are B''/2
                # and B'''/6, where B derivatives are taken in the center.
                mean_slopes.append(weights[j] * residual_dot(left, 1)
                                   + weights[j+1] * residual_dot(left, 2))
                radius_slopes.append(weights[j] * residual_dot(left, 2) / 2
                                     + weights[j+1] * residual_dot(left, 3) / 6)
        gradient = [float(2 * v / epsilon) for v in mean_slopes + radius_slopes]
        return float(error), np.array(gradient)

    return minimize(objective, initial, jac=True, method="L-BFGS-B",
                    bounds=[(None, None)] * 2 + [(0, None)] * 2,
                    options={"gtol": 1e-12, "ftol": 1e-15, "maxiter": 500})


def two_pair_direction(metric):
    """Opening program and solution perturbation orthogonal to the refit space.

    The first six basis columns are the center derivatives B(b,k), k=0,1,2
    at the two sites. The last two columns have order 3. Both experiments
    use the same physical dipole coefficients 1 and -0.8.
    """
    probes = mp.matrix(8, 2)
    for i, dipole in enumerate([mp.mpf("1"), mp.mpf("-0.8")]):
        probes[6+i, i] = -dipole / 6
        probes[:6, i] = -mp.lu_solve(metric[:6, :6], metric[:6, 6+i]) * probes[6+i, i]
    K = probes.T * metric * probes
    S = mp.matrix([K[0, 0], K[1, 0] / 2])
    direction = probes * mp.lu_solve(K, S)
    return K, S, direction


def two_site_problem():
    """Build the two-site opening program and a refit from its uncoupled start."""
    sites = [mp.mpf("-0.8"), mp.mpf("0.8")]
    inner = inner_products(kernel_polynomials(6))
    # In this basis B(b,k) = (-1)^k G^(k)(.-b).
    basis = [(b, k) for b in sites for k in range(3)] + [(b, 3) for b in sites]
    metric = gram(basis, inner)
    baseline = mp.matrix(["0.3", "-1", 0, "0.5", "0.8", 0, 0, 0])
    K, S, direction = two_pair_direction(metric)
    direction[2] += mp.mpf("0.4")
    direction[3] -= mp.mpf("0.3")

    independent = [float(S[i] / K[i, i]) for i in range(2)]

    def fit_at(epsilon):
        target = baseline + epsilon * direction
        norm_sq = mp.fdot(target, metric * target)
        return fit(sites, basis, target, norm_sq, epsilon, inner, [0, 0, *independent])

    return K, S, independent, fit_at


def main():
    mp.mp.dps = 60
    K, S, independent, fit_at = two_site_problem()
    # K r - S is zero at the open site and strictly positive at the closed site.
    r = mp.matrix([1, 0])
    slack = K * r - S
    assert slack[0] == 0 and slack[1] > 0 and mp.det(K) > 0
    assert round(independent[1], 4) == 0.5648
    print("Independent radius predictions:", independent, "  Coupled prediction: (1, 0)")
    for power, expected in [(3, 0.99863), (4, 0.99986)]:
        epsilon = mp.mpf(10)**(-power)
        result = fit_at(epsilon)
        radii = result.x[2:]
        print(f"epsilon=1e-{power}: fitted q/epsilon=({radii[0]:.5f}, {radii[1]:.5f})")
        if (not result.success or round(radii[0], 5) != expected or radii[1] != 0
                or np.max(abs(result.jac[:3])) > 1e-7 or result.jac[3] <= 0):
            raise ArithmeticError(f"Local fit did not reproduce the split: {result}")


if __name__ == "__main__":
    main()
