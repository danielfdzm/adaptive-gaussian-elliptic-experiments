"""Sections 4.1 and 4.3: Algorithm 3.1 on manufactured solutions.

Run  python3 run_block_descent.py  (about 100 minutes with eight processes on an Apple M2)
to regenerate block_descent_results.json. Use --jobs N to change the number of worker processes and
--families L2,P2 to run a subset. Requires NumPy and SciPy and the modules blocks_line
and blocks_plane next to this file. Every target and start is drawn from a seeded generator.

Families (100 targets each unless stated):
  L2   line, one site,  u* = A sigma G'(.-b),                        P = 2
  L3   line, one site,  u* = A sigma^2 G''(.-b),                     P = 3
  L5   line, two sites 5-7 sigma apart (a dipole and a second derivative), P = 5
  L5i  as L5 with the sites 3-5 sigma apart (interacting lobes)
  P2   plane, one site, u* = g(y)(a + p.y),                          P = 2
  P6   plane, three such sites at mutual distance of at least 5 sigma, P = 6 (50 targets)
Methods:
  blocks    Algorithm 3.1 from the empty grouping
  ordinary  the same rules with blocks of one center only (no merging)
  unseeded  L3 only: P random centers with zero weights and no seeding
"""
import argparse
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import blocks_line as bl
import blocks_plane as bp

SIGMA_LINE, SIGMA_PLANE = 0.65, 1.0
MODELS = {"line": (0.0, 10.0), "plane": (0.0, 1.0)}
SETTINGS = dict(tol=1e-9, alpha0=0.5, dec=0.1, shrink=0.5, varsigma=10.0, rho_over_sigma=2.0,
                spread=4.0, mbound=1e3, passes=dict(blocks=20000, unseeded=20000, ordinary_line=5000, ordinary_plane=2000),
                line=dict(box=4.0, pad=9.0, nodes=560, unit_mu=0.5, unit_e=(4.0, 6.0), unit_m=1.0, rmax=3),
                plane=dict(box=4.5, pad=7.0, nodes=96, unit_b=0.5, unit_w=1.0, unit_p=1.0, unit_q=4.0, rmax=2))
FAMILY_ID = {"L2": 1, "L3": 2, "L5": 3, "L5i": 4, "P2": 5, "P6": 6}
COUNT = {"L2": 100, "L3": 100, "L5": 100, "L5i": 100, "P2": 100, "P6": 50}


def draw(family, idx):
    """Target atoms and budget, reproducible from (family, idx)."""
    rng = np.random.default_rng([2026, FAMILY_ID[family], idx])
    amp = lambda: float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.5))
    if family == "L2":
        return [(amp(), float(rng.uniform(-1, 1)), 1)], 2
    if family == "L3":
        return [(amp(), float(rng.uniform(-1, 1)), 2)], 3
    if family in ("L5", "L5i"):
        lo, hi = (5.0, 7.0) if family == "L5" else (3.0, 5.0)
        gap = float(rng.uniform(lo, hi)) * SIGMA_LINE
        mid = float(rng.uniform(-0.3, 0.3))
        sites = [mid - gap / 2, mid + gap / 2]
        if rng.random() < 0.5:
            sites.reverse()
        return [(amp(), sites[0], 1), (amp(), sites[1], 2)], 5

    def site(center):
        th = rng.uniform(0, 2 * math.pi)
        length = rng.uniform(0.5, 1.5)
        return (float(rng.uniform(-1, 1)), (float(length * math.cos(th)), float(length * math.sin(th))), tuple(float(c) for c in center))

    if family == "P2":
        return [site(rng.uniform(-1, 1, 2))], 2
    if family == "P6":
        radius = rng.uniform(3.2, 3.6)
        phase = rng.uniform(0, 2 * math.pi)
        centers = [radius * np.array([math.cos(phase + 2 * math.pi * k / 3), math.sin(phase + 2 * math.pi * k / 3)])
                   + rng.uniform(-0.2, 0.2, 2) for k in range(3)]
        return [site(c) for c in centers], 6
    raise ValueError(family)


def one(job):
    family, lam, method, idx = job
    atoms, P = draw(family, idx)
    S = SETTINGS
    t0 = time.time()
    if family.startswith("L"):
        c = S["line"]
        prob = bl.Problem(SIGMA_LINE, lam, atoms, box=c["box"], pad=c["pad"], nodes=c["nodes"])
        geom = bl.Geometry(box=c["box"], spread=S["spread"], mbound=S["mbound"], unit_e=c["unit_e"] + (1.0,),
                           unit_m=c["unit_m"], unit_mu=c["unit_mu"])
        kw = dict(P=P, rmax=c["rmax"], rho=S["rho_over_sigma"] * SIGMA_LINE, max_steps=S["passes"]["blocks"],
                  tol=S["tol"], alpha0=S["alpha0"], dec=S["dec"], shrink=S["shrink"], varsigma=S["varsigma"])
        if method == "ordinary":
            kw.update(rmax=1, max_steps=S["passes"]["ordinary_line"])
        if method == "unseeded":
            start = np.random.default_rng([77, FAMILY_ID[family], idx]).uniform(-1.5, 1.5, P)
            kw.update(seed=False, init=[bl.Block(float(b), [], [0.0]) for b in start], max_steps=S["passes"]["unseeded"])
        info = bl.run(prob, geom, **kw)
        st = info["state"]
        blocks = [dict(mu=b.mu, e=b.e.tolist(), m=b.m.tolist()) for b in st.blocks]
    else:
        c = S["plane"]
        prob = bp.Problem2D(SIGMA_PLANE, lam, atoms, box=c["box"], pad=c["pad"], nodes=c["nodes"])
        geom = bp.Geometry2D(box=c["box"], spread=S["spread"], mbound=S["mbound"], unit_b=c["unit_b"],
                             unit_w=c["unit_w"], unit_p=c["unit_p"], unit_q=c["unit_q"])
        kw = dict(P=P, rho=S["rho_over_sigma"] * SIGMA_PLANE, max_steps=S["passes"]["blocks"], tol=S["tol"],
                  alpha0=S["alpha0"], dec=S["dec"], shrink=S["shrink"], varsigma=S["varsigma"])
        if method == "ordinary":
            kw.update(pairs=False, max_steps=S["passes"]["ordinary_plane"])
        info = bp.run2d(prob, geom, **kw)
        st = info["state"]
        blocks = [z.tolist() for z in st.blocks]
    maxamp = max(abs(a[0]) for a in atoms) if family.startswith("L") else max(max(abs(a[0]), math.hypot(*a[1])) for a in atoms)
    return dict(family=family, lam=lam, method=method, idx=idx, atoms=atoms, P=P, status=info["status"],
                passes=info["steps"], evals=info["evals"], error=info["error"], energy=info["E"], R=info["last_step"],
                eta_max=info["eta_max"], maxcoef=st.maxcoef(), maxweight=st.maxweight(), maxamp=maxamp,
                centers_used=st.size(), seeds=len(info["seeds"]), merges=len(info["merges"]),
                bound_active=info["bound_hits"] > 0, blocks=blocks, seconds=time.time() - t0)


def jobs_for(families):
    out = []
    for fam in families:
        dim = "line" if fam.startswith("L") else "plane"
        methods = ["blocks"] if fam == "L5i" else ["blocks", "ordinary"]
        if fam == "L3":
            methods.append("unseeded")
        for lam in MODELS[dim]:
            for method in methods:
                out += [(fam, lam, method, i) for i in range(COUNT[fam])]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--families", default="L2,L3,L5,L5i,P2,P6")
    ap.add_argument("--output", type=Path, default=Path(__file__).with_name("block_descent_results.json"))
    args = ap.parse_args()
    jobs = jobs_for(args.families.split(","))
    rows, t0 = [], time.time()
    with Pool(args.jobs) as pool:
        for k, row in enumerate(pool.imap_unordered(one, jobs, chunksize=1), 1):
            rows.append(row)
            if k % 100 == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)} runs after {time.time() - t0:.0f} s", flush=True)
    rows.sort(key=lambda r: (r["family"], r["lam"], r["method"], r["idx"]))
    record = dict(settings=SETTINGS, sigma=dict(line=SIGMA_LINE, plane=SIGMA_PLANE), runs=rows)
    args.output.write_text(json.dumps(record, allow_nan=True) + "\n")
    print("wrote", args.output)


if __name__ == "__main__":
    main()
