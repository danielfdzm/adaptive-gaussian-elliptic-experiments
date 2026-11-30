"""Fit the fixed-grid controls for Table 4 and record the per-width call counts.

Run python check_grid_cap.py once for the counts used by the moving-center
comparisons. Use --time OUTPUT.json for three serial timing sweeps.
"""

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

for setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[setting] = "1"

import numpy as np
from scipy.optimize import minimize
from scipy.special import roots_legendre
from threadpoolctl import threadpool_limits

from prescribed_reference import reference_field


WIDTHS = (0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6)
CAPS = (32, 512)
REACTIONS = {"odd": 10, "asymmetric": 5}
BUDGET = 16


def load_values(name, x):
    if name == "odd":
        return 25*x/0.4**2 * np.exp(-x*x/(2*0.4**2))
    if name == "asymmetric":
        return 12*(1/np.cosh((x-0.3)/0.5)**2 - 0.5/np.cosh((x+0.7)/0.5)**2)
    raise ValueError(f"Unknown load {name!r}")


@lru_cache(maxsize=None)
def quadrature(nodes, extent):
    x, weights = roots_legendre(nodes)
    return extent*x, extent*weights


def basis(x, centers):
    offsets = x[:, None] - centers
    fields = np.exp(-0.5*offsets*offsets)
    return fields, -offsets*fields


def fit_grid(name, cap, width, budget=BUDGET):
    started = perf_counter()
    centers = np.linspace(-width, width, budget)
    x, w = quadrature(768, 12)
    f = load_values(name, x)
    norm = w @ (f*f)
    lam = REACTIONS[name]
    phi, dphi = basis(x, centers)

    def objective(weights):
        v = phi @ weights
        dx = dphi @ weights
        energy = w @ ((v*v + dx*dx)/2 + lam*(2*np.sinh(v/2)**2 - v*v/2) - f*v) / norm
        gradient = (phi.T @ (w*(v + lam*(np.sinh(v)-v) - f)) + dphi.T @ (w*dx)) / norm
        return energy, gradient

    fit = minimize(objective, np.zeros(budget), method="L-BFGS-B", jac=True,
                   bounds=[(-cap, cap)]*budget,
                   options={"ftol": 1e-15, "gtol": 1e-11, "maxiter": 2500, "maxfun": 2900})
    seconds = perf_counter() - started

    # Select the width on a finer rule, independent of the training objective.
    x, w = quadrature(1536, 12)
    f = load_values(name, x)
    phi, dphi = basis(x, centers)
    v, dx = phi @ fit.x, dphi @ fit.x
    energy = w @ ((v*v + dx*dx)/2 + lam*(2*np.sinh(v/2)**2 - v*v/2) - f*v) / (w @ (f*f))
    return dict(energy=float(energy), calls=int(fit.nfev), weights=fit.x.tolist()), seconds


def summarize(rows, repeats):
    x, w = quadrature(1200, 16)
    summary = []
    for name in REACTIONS:
        coarse = reference_field(name, 32768, x)
        fine = reference_field(name, 65536, x)
        reference = (4*fine - coarse)/3
        reference_norm = w @ np.sum(reference**2, axis=0)
        for cap in CAPS:
            fits = [row for row in rows if (row["source"], row["cap"]) == (name, cap)]
            best = min(fits, key=lambda row: row["endpoint"]["energy"])
            width = best["half_width"]
            phi, dphi = basis(x, np.linspace(-width, width, BUDGET))
            weights = np.array(best["endpoint"]["weights"])
            difference = np.stack((phi @ weights, dphi @ weights)) - reference
            error = np.sqrt((w @ np.sum(difference**2, axis=0)) / reference_norm)
            calls = sum(row["endpoint"]["calls"] for row in fits)
            times = [sum(row["seconds"][i] for row in fits) for i in range(repeats)]
            summary.append(dict(source=name, cap=cap, selected_half_width=width,
                                energy=best["endpoint"]["energy"], error=float(error),
                                total_calls=calls, total_seconds=times, median_seconds=median(times)))
            print(f"{name:11} {cap:4} {width:5.1f} {calls:8} {error:13.9f} {median(times):9.3g}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--output", type=Path, default=Path(__file__).with_name("grid_cap_timings.json"),
                       help="write the forty fixed-grid fits and four selected errors here")
    group.add_argument("--time", metavar="OUTPUT.json", type=Path,
                       help="repeat the serial timing sweeps three times and save the fits")
    args = parser.parse_args()
    repeats = 3 if args.time else 1
    jobs = [(name, cap, width) for name in REACTIONS for cap in CAPS for width in WIDTHS]
    rows = {key: dict(source=key[0], cap=key[1], half_width=key[2], seconds=[]) for key in jobs}
    seeds = [4200+i for i in range(repeats)]
    with threadpool_limits(1):
        for name in REACTIONS:
            fit_grid(name, 32, 1, budget=2)
        for seed in seeds:
            for index in np.random.default_rng(seed).permutation(len(jobs)):
                key = jobs[index]
                endpoint, seconds = fit_grid(*key)
                row = rows[key]
                if row["seconds"] and row["endpoint"] != endpoint:
                    raise ArithmeticError(f"Fit changed across timing sweeps for {key}")
                row["endpoint"] = endpoint
                row["seconds"].append(seconds)
        fits = list(rows.values())
        print("load         cap     L    calls  relative H^1   seconds")
        summary = summarize(fits, repeats)
    record = dict(repeats=repeats, shuffle_seeds=seeds, summary=summary, fits=fits)
    (args.time or args.output).write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
