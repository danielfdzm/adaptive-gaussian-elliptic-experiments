"""Reproduce the load-only projected descent from two closed pairs in Section 4.2.

Run python3 check_split_recovery.py. Use --output FILE for the numerical record.
"""
import argparse
import json
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.special import eval_hermitenorm
from threadpoolctl import threadpool_limits

import blocks_line as bl
from check_release import gram, inner_products, kernel_polynomials
from check_two_site_release import fit, two_pair_direction
from run_block_descent import SETTINGS


SITES = (-2, 2)
EPSILONS = ("1e-2", "1e-3", "1e-4")
HALF_WIDTH, NODES = 16.0, 512
STEP_TOL = 1e-10


def opening_problem():
    # B(b,k) = (-1)^k G^(k)(.-b). The first six entries span the tangent space W.
    basis = [(b, k) for b in SITES for k in range(3)] + [(b, 3) for b in SITES]
    inner = inner_products(kernel_polynomials(6))
    metric = gram(basis, inner)
    baseline = mp.matrix(["0.3", "-1", 0, "0.5", "0.8", 0, 0, 0])
    K, S, direction = two_pair_direction(metric)
    return basis, inner, metric, baseline, direction, K, S


class FourierLoad:
    """Periodic quadrature for the linear energy: J(v)=<v,Av>/2-<f,v>."""

    def __init__(self, x, f):
        self.x, self.f, self.sigma = x, f, 1.0
        dx = x[1] - x[0]
        self.w = np.full_like(x, dx)
        wave_numbers = 2*np.pi*np.fft.rfftfreq(len(x), d=dx)
        self.multiplier = 1 + wave_numbers**2

    def apply_operator(self, v):
        return np.fft.irfft(self.multiplier*np.fft.rfft(v), n=len(v))

    def energy_parts(self, v, vx):
        Av = self.apply_operator(v)
        energy = self.w @ (v*(Av/2 - self.f))
        # A is self-adjoint on the grid; all gradient information is in Av-f.
        return float(energy), Av-self.f, np.zeros_like(v)

    def energy_decrease(self, v, vx, trial, trial_x):
        midpoint_residual = self.apply_operator((v+trial)/2) - self.f
        return float(self.w @ ((v-trial)*midpoint_residual))


def load_samples(x, basis, coefficients):
    load = np.zeros_like(x)
    for (b, k), c in zip(basis, coefficients):
        y = x-b
        load += float(c)*np.exp(-y*y/2)*(eval_hermitenorm(k, y)-eval_hermitenorm(k+2, y))
    return load


def pair_terms(mu, e, m0, m1):
    """Whole-line expansion in center derivatives, also for complex-step validation."""
    if e == 0:
        return [(mu, 0, m0), (mu, 1, m1)]
    h = mp.sqrt(-e)
    a = mp.exp(-e/2)/2
    return [(mu-h, 0, a*(m0-m1/h)), (mu+h, 0, a*(m0+m1/h))]


def whole_line_check(state, basis, target, inner, norm_sq):
    # Exact Gaussian H1 overlaps evaluate <v-u, .>. Complex-step differentiation
    # of this functional gives each gradient column, including the closed spread.
    coordinates = [[mp.mpf(float(c)) for c in b.z()] for b in state.blocks]
    residual = [(b, k, -a) for (b, k), a in zip(basis, target)]
    for z in coordinates:
        residual.extend(pair_terms(*z))

    def action(terms):
        return mp.fsum(c*a*inner(b, k, site, j) for b, k, c in residual
                       for site, j, a in terms)

    step = mp.mpf("1e-24")
    gradient = []
    for z in coordinates:
        for j in range(len(z)):
            trial = z.copy()
            trial[j] += mp.j*step
            gradient.append(float(mp.im(action(pair_terms(*trial)))/step))
    # For q=-e at the upper face e=0, a negative e-gradient satisfies the KKT sign.
    tangent = np.array(gradient)
    for i, b in enumerate(state.blocks):
        if b.e[0] == 0:
            tangent[4*i+1] = max(tangent[4*i+1], 0.0)
    return float(mp.sqrt(action(residual)/norm_sq)), gradient, float(np.linalg.norm(tangent*state.units()))


def run_case(eps, problem_data):
    basis, inner, metric, baseline, direction, K, S = problem_data
    target = baseline + eps*direction
    x = np.linspace(-HALF_WIDTH, HALF_WIDTH, NODES, endpoint=False)
    problem = FourierLoad(x, load_samples(x, basis, target))
    cfg = SETTINGS
    line = cfg["line"]
    geometry = bl.Geometry(box=line["box"], spread=cfg["spread"], mbound=cfg["mbound"],
                           unit_mu=line["unit_mu"], unit_e=line["unit_e"], unit_m=line["unit_m"])
    init = [bl.Block(-2, [0], [0.3, -1]), bl.Block(2, [0], [0.5, 0.8])]
    spreads = []

    def record(state, _):
        spreads.append([-float(b.e[0]) for b in state.blocks])

    info = bl.run(problem, geometry, P=4, rmax=2, rho=cfg["rho_over_sigma"],
                  init=init, tol=STEP_TOL, max_steps=cfg["passes"]["blocks"],
                  alpha0=cfg["alpha0"], dec=cfg["dec"], shrink=cfg["shrink"],
                  varsigma=cfg["varsigma"], on_accept=record)
    state = info["state"]
    q = np.array(spreads)
    if (info["status"] != "step" or np.any(q[0] <= 0) or q[-1, 1] != 0
            or np.any(q[:, 0] <= 0) or info["seeds"] or info["merges"]):
        raise ArithmeticError("Descent did not identify the predicted left-only split")
    # Accepted passes are numbered from one. The last positive row has zero-based
    # index j, so the first pass of permanent closure is j+2.
    closed_pass = int(np.flatnonzero(q[:, 1] > 0)[-1]+2)
    norm_sq = mp.fdot(target, metric*target)
    error, gradient, kkt = whole_line_check(state, basis, target, inner, norm_sq)
    right_slope = -gradient[5]/float(eps)

    # Independent reference, computed only after descent: refit both means and
    # spreads by variable projection using whole-line inner products.
    ref = fit(SITES, basis, target, norm_sq, eps, inner,
              [0, 0, float(S[0]/K[0, 0]), float(S[1]/K[1, 1])])
    reference_error = float(eps*mp.sqrt(ref.fun/norm_sq))
    ratio = q[-1]/float(eps)
    if (not ref.success or ref.x[3] != 0 or np.max(abs(ratio-ref.x[2:])) > 2e-5
            or abs(error/reference_error-1) > 1e-7 or kkt > 1e-9 or right_slope <= 0):
        raise ArithmeticError("Descent endpoint disagrees with the whole-line check")
    return dict(epsilon=float(eps), accepted=info["steps"], right_closed_from=closed_pass,
                first_q_over_eps=(q[0]/float(eps)).tolist(), final_q_over_eps=ratio.tolist(),
                refit_q_over_eps=ref.x[2:].tolist(), gap_ratio=float(np.sqrt(ratio[0])),
                right_slope_over_eps=right_slope, scaled_kkt_norm=kkt, relative_H1=error,
                refit_relative_H1=reference_error, last_scaled_step=info["last_step"],
                status=info["status"], endpoint=[b.z().tolist() for b in state.blocks])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write the numerical record as JSON")
    args = parser.parse_args()
    with mp.workdps(75), threadpool_limits(1):
        data = opening_problem()
        K, S = data[-2:]
        assert mp.det(K) > 0 and S[0] == K[0, 0] and K[1, 0]-S[1] > 0
        rows = [run_case(mp.mpf(eps), data) for eps in EPSILONS]
        print("eps     passes identified  q_left/eps  q_right/eps  gap ratio  slope_right/eps  KKT norm   relative H1")
        for r in rows:
            left, right = r["final_q_over_eps"]
            print(f"{r['epsilon']:.0e}  {r['accepted']:6d} {r['right_closed_from']:10d}  "
                  f"{left:.8f}  {right:11.0f}  {r['gap_ratio']:.8f}  "
                  f"{r['right_slope_over_eps']:.8f}  {r['scaled_kkt_norm']:.2e}  {r['relative_H1']:.5e}")
        if args.output:
            settings = dict(sigma=1, reaction=0, sites=SITES, initial_spreads=[0, 0],
                            center_budget=4, maximum_block_size=2, step_tolerance=STEP_TOL,
                            periodic_grid_nodes=NODES, periodic_half_width=HALF_WIDTH,
                            verification="whole-line Gaussian H1 overlaps at 75 decimal digits")
            result = dict(settings=settings, gram=K.tolist(), measurements=list(S),
                          inactive_slack=K[1, 0]-S[1], runs=rows)
            args.output.write_text(json.dumps(result, indent=2, default=float, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
