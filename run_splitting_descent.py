"""Run Section 4.2 from an empty grouping with Algorithm 3.1, at unit scale.

Use python3 run_splitting_descent.py --jobs 2. The high-precision fits of
Section 4.2 are computed separately and never used to initialize descent.
"""
import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.linalg import expm
from scipy.special import roots_legendre
from threadpoolctl import threadpool_limits

import blocks_line as bl
from check_release import (four_center_problem, gram, inner_products,
                           kernel_polynomials, orthogonal_remainder)
from check_two_site_release import two_pair_direction, two_site_problem
from run_block_descent import SETTINGS


def target(case, eps):
    """Coefficients in the center derivatives B(b,k)=(-1)^k G^(k)(.-b)."""
    if case == "four_at_origin":
        basis = [(0, k) for k in range(7)]
        metric = gram(basis, inner_products(kernel_polynomials(12)))
        base = mp.matrix([0, 3, 0, 1, 0, 0, 0])
        direction = orthogonal_remainder(5, metric)/20 + orthogonal_remainder(6, metric)/120
    else:
        sites = [mp.mpf("-0.8"), mp.mpf("0.8")]
        basis = [(b, k) for b in sites for k in range(3)] + [(b, 3) for b in sites]
        metric = gram(basis, inner_products(kernel_polynomials(6)))
        base = mp.matrix(["0.3", "-1", 0, "0.5", "0.8", 0, 0, 0])
        _, _, direction = two_pair_direction(metric)
        direction[2] += mp.mpf("0.4")
        direction[3] -= mp.mpf("0.3")
    coefficients = base + eps*direction
    norm = mp.sqrt(mp.fdot(coefficients, metric*coefficients))
    atoms = [(float((-1)**k * c), float(b), k)
             for (b, k), c in zip(basis, coefficients) if c]
    return atoms, float(norm)


def triple_and_singleton_weights(gap, eps, squared_error):
    """Recover the right-hand singleton weight in the Table 2 local fit."""
    inner = inner_products(kernel_polynomials(12))
    metric = gram([(0, k) for k in range(7)], inner)
    direction = orthogonal_remainder(5, metric)/20 + orthogonal_remainder(6, metric)/120
    coefficients = mp.matrix([0, 3, 0, 1, 0, 0, 0]) + eps*direction

    def target_dot(b, k):
        return mp.fsum(t * inner(b, k, 0, j) for j, t in enumerate(coefficients))

    def fit_at(mean):
        left, right = mean-gap/4, mean+3*gap/4
        basis = [(left, 0), (left, 1), (left, 2), (right, 0)]
        rhs = mp.matrix([target_dot(b, k) for b, k in basis])
        weights = mp.lu_solve(gram(basis, inner), rhs)
        return basis, weights

    def mean_slope(mean):
        basis, weights = fit_at(mean)
        return mp.fsum(weights[i]*(mp.fsum(weights[j]*inner(b, k+1, c, order)
                               for j, (c, order) in enumerate(basis))-target_dot(b, k+1))
                       for i, (b, k) in enumerate(basis))

    mean = mp.findroot(mean_slope, 0)
    basis, weights = fit_at(mean)
    recovered_error = (mp.fdot(coefficients, metric * coefficients)
                       - mp.fsum(w * target_dot(b, k) for w, (b, k) in zip(weights, basis)))
    if not mp.almosteq(recovered_error, squared_error, rel_eps=mp.mpf("1e-25")):
        raise ArithmeticError("Recovered singleton weight does not reproduce the reference fit")
    return dict(triple_position=float(basis[0][0]), singleton_position=float(basis[-1][0]),
                singleton_weight=float(weights[3]))


def reference_fit(case, eps, norm):
    if eps == 0:
        return dict(kind="exact closed quartet", absolute_H1=0.0, relative_H1=0.0)
    if case == "four_at_origin":
        _, _, fit_at = four_center_problem()
        ratio, scaled_error = fit_at(eps, 3)
        error = float(eps*mp.sqrt(scaled_error/1000))
        leading_gap = mp.sqrt(8*eps/3)
        gap = ratio*leading_gap
        return dict(kind="local closed triple and singleton to its right", leading_gap=float(leading_gap),
                    gap=float(gap), absolute_H1=error, relative_H1=error/norm,
                    **triple_and_singleton_weights(gap, eps, eps**2 * scaled_error/1000))
    _, _, _, fit_at = two_site_problem()
    fit = fit_at(eps)
    if not fit.success:
        raise RuntimeError(fit.message)
    error = float(eps)*math.sqrt(fit.fun)
    return dict(kind="local two-pair fit", q_over_epsilon=fit.x[2:].tolist(),
                absolute_H1=error, relative_H1=error/norm)


def independent_error(prob, blocks, target_norm):
    # Wider interval, different rule and companion exponential for every block.
    x, w = roots_legendre(1120)
    x, w = 17*x, 17*w
    u, ux = prob.target(x)
    v, vx = np.zeros_like(x), np.zeros_like(x)
    for block in blocks:
        y = x - block.mu
        if block.r == 1:
            f, fp = block.m[0], 0.0
        else:
            matrix = np.diag(np.ones(block.r-1), 1)
            matrix[-1] = -np.r_[block.e[::-1], 0.0]
            jet = expm(y[:, None, None] * matrix) @ block.m
            f, fp = jet[:, 0], jet[:, 1]
        g = np.exp(-y*y/2)
        v += g*f
        vx += g*(fp-y*f)
    quadrature_norm = math.sqrt(w @ (u*u+ux*ux))
    if not math.isclose(quadrature_norm, target_norm, rel_tol=1e-11):
        raise ArithmeticError("Quadrature and analytic target norms differ")
    return math.sqrt(w @ ((v-u)**2 + (vx-ux)**2))


def run_case(job):
    case, epsilon = job
    mp.mp.dps = 85
    eps = mp.mpf(epsilon)
    atoms, norm = target(case, eps)
    line = SETTINGS["line"]
    prob = bl.Problem(1.0, 0.0, atoms, box=line["box"], pad=line["pad"], nodes=line["nodes"])
    geom = bl.Geometry(box=line["box"], spread=SETTINGS["spread"], mbound=SETTINGS["mbound"],
                       unit_e=(*line["unit_e"], 1.0), unit_m=line["unit_m"], unit_mu=line["unit_mu"])
    with threadpool_limits(1):
        start = time.perf_counter()
        info = bl.run(prob, geom, P=4, rmax=line["rmax"], rho=SETTINGS["rho_over_sigma"],
                      max_steps=SETTINGS["passes"]["blocks"], tol=SETTINGS["tol"],
                      alpha0=SETTINGS["alpha0"], dec=SETTINGS["dec"], shrink=SETTINGS["shrink"],
                      varsigma=SETTINGS["varsigma"])
        seconds = time.perf_counter()-start
        blocks = sorted(info["state"].blocks, key=lambda b: b.mu)
        error = independent_error(prob, blocks, norm)
    if not math.isclose(error/norm, info["error"], rel_tol=1e-8, abs_tol=1e-12):
        raise ArithmeticError("Training and independent endpoint errors differ")
    result = dict(case=case, epsilon=float(eps), atoms=atoms, norm_H1=norm,
                  absolute_H1=error, relative_H1=error/norm, training_relative_H1=info["error"],
                  passes=info["steps"], trial_evaluations=info["evals"], status=info["status"],
                  last_scaled_step=info["last_step"], train_seconds=seconds, seeds=info["seeds"],
                  merges=info["merges"], blocks=[dict(size=b.r, mu=b.mu, e=b.e.tolist(),
                  m=b.m.tolist(), centers=(b.mu+b.disp()).tolist()) for b in blocks],
                  specialized_fit=reference_fit(case, eps, norm))
    print(f'{case} epsilon={eps}  {info["status"]}, {info["steps"]} passes, e_H={error/norm:.7g}, '
          f'blocks={[b.r for b in blocks]}, {seconds:.1f}s', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("splitting_descent_results.json"))
    args = parser.parse_args()
    cases = [("four_at_origin", eps) for eps in ("0", "1e-2", "1e-3", "1e-4")]
    cases += [("two_double_sites", eps) for eps in ("1e-3", "1e-4")]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(run_case, cases))
    config = dict(sigma=1, lam=0, P=4, rmax=SETTINGS["line"]["rmax"], start="empty", scan_every=1,
                  quadrature="560-point Gauss-Legendre on [-13,13]",
                  validation="1120-point Gauss-Legendre on [-17,17], companion matrix exponential",
                  line=SETTINGS["line"], rho=SETTINGS["rho_over_sigma"], passes=SETTINGS["passes"]["blocks"],
                  **{k: SETTINGS[k] for k in ("tol", "alpha0", "dec", "shrink", "varsigma", "spread", "mbound")})
    args.output.write_text(json.dumps(dict(settings=config, runs=rows), indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
