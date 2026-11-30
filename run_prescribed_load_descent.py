"""Run Algorithm 3.1 from an empty grouping on a prescribed load, then validate.

    python3 check_grid_cap.py
    python3 run_prescribed_load_descent.py --load odd --output prescribed_odd.json
    python3 run_prescribed_load_descent.py --load asymmetric --output prescribed_asymmetric.json
    python3 run_prescribed_load_descent.py --validate-only prescribed_odd.json --output checked_odd.json

The optimizer has access only to the quadrature and the load. The independent
finite-difference reference and companion-matrix field evaluation run after descent.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import expm
from scipy.special import roots_legendre
from threadpoolctl import threadpool_limits

import blocks_line as bl
from prescribed_reference import reference_field
from run_block_descent import SETTINGS


LOADS = {
    "odd": (10.0, "25*x/0.4**2 * exp(-x**2/(2*0.4**2))"),
    "asymmetric": (5.0, "12*(sech(2*(x-0.3))**2 - 0.5*sech(2*(x+0.7))**2)"),
}
DEFAULT_GRID_RESULTS = Path(__file__).with_name("grid_cap_timings.json")


def load_values(name, x):
    if name == "odd":
        return (25 / 0.4**2) * x * np.exp(-x**2 / (2 * 0.4**2))
    if name == "asymmetric":
        return 12 * (np.cosh(2 * (x - 0.3))**-2 - 0.5 * np.cosh(2 * (x + 0.7))**-2)
    raise ValueError(name)


class PrescribedProblem:
    def __init__(self, name, sigma, nodes, extent):
        self.name, self.sigma, self.lam = name, sigma, LOADS[name][0]
        x, w = roots_legendre(nodes)
        self.x, self.w = extent*x, extent*w
        self.f = load_values(name, self.x)
        self.residual_calls = 0
        self.decrease_calls = 0

    def energy_parts(self, v, vx):
        self.residual_calls += 1
        local_energy = (v*v + vx*vx) / 2 + self.lam * bl.small_F(v) - self.f*v
        r0 = v + self.lam * bl.small_N(v) - self.f
        return float(self.w @ local_energy), r0, vx

    def energy_decrease(self, v, vx, vt, vxt):
        """Compute J(v) - J(vt) directly using centered hyperbolic identities."""
        self.decrease_calls += 1
        if not np.all(np.isfinite(vt)) or np.max(np.abs(vt)) > 600:
            return -np.inf
        delta = v - vt
        mid = (v + vt) / 2
        potential = delta * bl.small_N(mid) + 2 * np.sinh(mid) * bl.small_N(delta / 2)
        difference = delta * (mid - self.f) + (vx - vxt) * ((vx + vxt) / 2)
        return float(self.w @ (difference + self.lam * potential))


def endpoint_blocks(state):
    return [dict(mu=b.mu, e=b.e.tolist(), m=b.m.tolist()) for b in state.blocks]


def independent_field(blocks, x, sigma):
    """Evaluate the ODE at validation points independently of the training series."""
    v, vx = np.zeros_like(x), np.zeros_like(x)
    for b in blocks:
        y = (x - b["mu"]) / sigma
        g = np.exp(-y*y / 2)
        r = len(b["m"])
        if r == 1:
            value = b["m"][0] * g
            v += value
            vx += -y*value/sigma
            continue
        companion = np.diag(np.ones(r-1), 1)
        companion[-1, :-1] = -np.array(b["e"][::-1])
        profile = expm(y[:, None, None] * companion) @ np.array(b["m"])
        v += g * profile[:, 0]
        vx += g * (profile[:, 1] - y*profile[:, 0]) / sigma
    return v, vx


def evaluate_endpoints(name, endpoints, sigma):
    # Use the same independent finite-difference reference for all methods.
    model = PrescribedProblem(name, sigma, 1200, 16.0)
    coarse = reference_field(name, 32768, model.x)
    fine = reference_field(name, 65536, model.x)
    ref = (4*fine - coarse) / 3
    norm_sq = float(model.w @ np.sum(ref**2, axis=0))
    load_sq = float(model.w @ model.f**2)
    for row in endpoints:
        field = independent_field(row["blocks"], model.x, sigma)
        err_sq = float(model.w @ np.sum((field-ref)**2, axis=0))
        energy, _, _ = model.energy_parts(*field)
        row.update(relative_H1=float(np.sqrt(err_sq/norm_sq)), energy_validation=energy,
                   energy_over_load_norm_squared=energy/load_sq)
    return dict(nodes=1200, quadrature_half_width=16.0, reference_half_width=20.0,
                reference_intervals=[32768, 65536], extrapolation="(4*fine - coarse)/3",
                relative_distance_fine_to_extrapolated=float(np.sqrt(model.w @ np.sum((ref-fine)**2, axis=0)/norm_sq)),
                reference_H1=np.sqrt(norm_sq), load_L2_squared=load_sq)


def residual_estimates(name, blocks, sigma, reference_norm):
    """Periodic-box estimates of the whole-line dual norm using the weak residual.

    For Fourier coefficients normalized by 1/N, Parseval multiplies the sum by
    2*extent. The derivative term in the weak residual is -i*k*hat(v_x).
    """
    rows = []
    for extent, nodes in [(20.0, 4096), (20.0, 8192), (28.0, 16384)]:
        x = np.linspace(-extent, extent, nodes, endpoint=False)
        v, vx = independent_field(blocks, x, sigma)
        r0 = v + LOADS[name][0]*bl.small_N(v) - load_values(name, x)
        k = 2*np.pi*np.fft.fftfreq(nodes, d=2*extent/nodes)
        residual_modes = (np.fft.fft(r0) - 1j*k*np.fft.fft(vx)) / nodes
        squared_norm = 2*extent*float(np.sum(np.abs(residual_modes)**2 / (1+k*k)))
        norm = float(np.sqrt(squared_norm))
        rows.append(dict(half_width=extent, nodes=nodes, dual_norm=norm,
                         dual_norm_over_reference_H1=norm/reference_norm))
    return rows


def validate_record(record):
    sigma = record["settings"]["sigma"]
    record["method"] = "singleton-only" if record["settings"]["rmax"] == 1 else "adaptive blocks"
    last = record["final"]
    validation = evaluate_endpoints(record["load"], [*record["checkpoints"], last], sigma)
    last["periodic_residual_estimates"] = residual_estimates(record["load"], last["blocks"], sigma,
                                                             validation["reference_H1"])
    record["validation"] = validation


def run(name, max_steps, singleton_only=False, grid_results=DEFAULT_GRID_RESULTS):
    S, line = SETTINGS, SETTINGS["line"]
    sigma, budget = 1.0, 16
    # Use the fixed-grid baseline's training quadrature for a common discrete energy.
    extent, nodes = 12.0, 768
    model = PrescribedProblem(name, sigma, nodes, extent)
    geom = bl.Geometry(box=line["box"], spread=S["spread"], mbound=S["mbound"],
                       unit_e=line["unit_e"], unit_m=line["unit_m"], unit_mu=line["unit_mu"])
    grid_fits = json.loads(grid_results.read_text())["fits"]
    budgets = {}
    for cap in (32, 512):
        fits = [row for row in grid_fits if row["source"] == name and row["cap"] == cap]
        if len(fits) != 10 or len({row["half_width"] for row in fits}) != 10:
            raise ValueError(f"Expected ten different grid widths for {name}, cap {cap}")
        budgets[cap] = sum(row["endpoint"]["calls"] for row in fits)
    pending = budgets.copy()
    checkpoints = []

    def snapshot(state, info):
        return dict(passes=info["steps"], trial_evaluations=model.decrease_calls,
                    energy_residual_evaluations=model.residual_calls,
                    combined_evaluations=model.decrease_calls+model.residual_calls,
                    seconds=time.perf_counter()-started, blocks=endpoint_blocks(state))

    def record_checkpoint(state, info):
        if info["steps"] % 1000 == 0:
            print(f"{name}: {info['steps']} passes, {state.size()} centers, "
                  f"{model.decrease_calls} trials, {time.perf_counter()-started:.1f} s", flush=True)
        for cap, budget_calls in list(pending.items()):
            if model.decrease_calls + model.residual_calls >= budget_calls:
                checkpoints.append(dict(grid_cap=cap, grid_search_evaluations=budget_calls, **snapshot(state, info)))
                del pending[cap]

    controls = dict(P=budget, rmax=1 if singleton_only else line["rmax"], rho=S["rho_over_sigma"]*sigma,
                    max_steps=max_steps, tol=S["tol"], alpha0=S["alpha0"],
                    dec=S["dec"], shrink=S["shrink"], varsigma=S["varsigma"])
    started = time.perf_counter()
    info = bl.run(model, geom, **controls, on_accept=record_checkpoint)
    state = info["state"]
    last = snapshot(state, info)
    if last["trial_evaluations"] != info["evals"]:
        raise RuntimeError("Trial evaluation counts disagree")
    last.update(status=info["status"], energy_training=info["E"], last_scaled_step=info["last_step"],
                insertion_slope_max=info["eta_max"], center_count=state.size(),
                grouping=[b.r for b in state.blocks], max_coefficient=state.maxcoef(),
                seeds=info["seeds"], merges=info["merges"], bound_hits=info["bound_hits"])
    settings = dict(**controls, sigma=sigma, spread=S["spread"], coefficient_bound=S["mbound"],
                    center_box_half_width=line["box"], unit_e=line["unit_e"], unit_m=line["unit_m"],
                    unit_mu=line["unit_mu"], quadrature_half_width=extent, nodes=nodes,
                    scan_every=1, initial_centers=0, blas_threads=1)
    return dict(load=name, formula=LOADS[name][1], reaction=LOADS[name][0], settings=settings,
                software=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                              platform=platform.platform(), processor=platform.machine()),
                comparison_call_budgets=budgets, checkpoints=checkpoints, final=last)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--load", choices=LOADS)
    source.add_argument("--validate-only", type=Path, metavar="RESULTS.json",
                        help="revalidate a saved run, skipping descent")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--grid-results", type=Path, default=DEFAULT_GRID_RESULTS,
                    help="fixed-grid results produced by check_grid_cap.py")
    ap.add_argument("--max-steps", type=int, default=SETTINGS["passes"]["blocks"])
    ap.add_argument("--singleton-only", action="store_true",
                    help="use the same insertion, descent and stopping rules with merging disabled")
    args = ap.parse_args()
    if args.max_steps < 1:
        ap.error("--max-steps must be positive")
    if args.validate_only and args.singleton_only:
        ap.error("--validate-only uses the method stored in the supplied endpoint")
    if args.load and not args.grid_results.is_file():
        ap.error(f"Generate {args.grid_results} with check_grid_cap.py before running descent")
    with threadpool_limits(1):
        record = (json.loads(args.validate_only.read_text()) if args.validate_only
                  else run(args.load, args.max_steps, args.singleton_only, args.grid_results))
        validate_record(record)
    args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    row = record["final"]
    print(f"{record['load']}: {row['status']}, {row['passes']} passes, "
          f"{row['trial_evaluations']} trials, e_H={row['relative_H1']:.8f}, "
          f"{row['seconds']:.3f} seconds", flush=True)


if __name__ == "__main__":
    main()
