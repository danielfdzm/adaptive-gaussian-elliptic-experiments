"""Checks for Sections 4.1 and 4.3: the block maps, the nearest points and every stored endpoint.

Run python3 run_block_descent.py first to generate block_descent_results.json.
Then run python3 check_block_descent.py (under a minute).
Requires NumPy and SciPy and the modules blocks_line, blocks_plane and run_block_descent.

1. Block fields against direct sums of translates, gradients against finite differences,
   merges, and the two nearest-point routines against brute-force searches.
2. Every final error in block_descent_results.json is recomputed from the stored block
   coordinates with other quadrature rules and an evaluation of the blocks that does not
   use the Taylor series of the solver (matrix exponentials on the line, closed forms in
   the plane).
3. Table 1 and the counts and ranges quoted in Sections 4.1 and 4.3 are recomputed and
   compared with the paper (EXPECTED below).
4. Unsolved runs of the control without seeding and of the family with interacting sites
   either reached the pass limit or ended with a zero step. For the latter the projected
   step per unit step size is computed at the final state. Closed triples are tested for
   stationarity on K (derivatives in the mean and the coefficients, positive opening
   slope). For the stationary pair of Section 3.3 the projected step is computed at the
   closed pair, and the run from the singleton with a free center is repeated.
Use --latex to print the body of Table 1.
"""
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.special import roots_legendre

import blocks_line as bl
import blocks_plane as bp
from run_block_descent import SETTINGS as S, SIGMA_LINE, SIGMA_PLANE

SOLVED = 1e-8


# ----------------------------------------------------------------------------- 1. unit tests
def check_merge_and_stop():
    plane = bp.Problem2D(1.0, 0.0, [(1.5, (0.0, 0.0), (0.0, 0.0))], nodes=48)
    capped = bp.Geometry2D(mbound=1.0)
    coincident = [[0.0, 0.0, 0.75], [0.0, 0.0, 0.75]]
    fit = bp.run2d(plane, capped, P=2, rho=1.0, init=coincident)
    assert fit["merges"] == [] and len(fit["state"].blocks) == 2 and fit["error"] < 1e-14
    _, gradient, _ = fit["state"].energy_grad()
    assert np.max(np.abs(gradient)) < 1e-14

    # Skip an ineligible nearest pair and choose the next feasible pair.
    state = bp.State2D(plane, capped, coincident + [[0.5, 0.0, -0.25]])
    assert state.scan(1.0) == [(0, 2)]
    for geometry, weights in ((capped, (-1.0, 1.0)), (bp.Geometry2D(spread=0.25), (0.2, 0.2))):
        state = bp.State2D(plane, geometry, [[-1.0, 0.0, weights[0]], [1.0, 0.0, weights[1]]])
        assert state.scan(2.0) == []  # dipole or spread would exceed its bound

    # The first step moves two singletons inside the merge radius. Even with a loose
    # tolerance, termination requires an accepted step in the resulting pair coordinates.
    kwargs = dict(P=2, rho=0.99999, tol=10.0, max_steps=2, seed=False)
    line = bl.Problem(1.0, 0.0, [(1.0, 0.0, 0)], nodes=64)
    line_fit = bl.run(line, bl.Geometry(), rmax=2,
                      init=[bl.Block(-0.5, [], [0.5]), bl.Block(0.5, [], [0.5])], **kwargs)
    plane = bp.Problem2D(1.0, 0.0, [(1.0, (0.0, 0.0), (0.0, 0.0))], nodes=48)
    plane_fit = bp.run2d(plane, bp.Geometry2D(), init=[[-0.5, 0.0, 0.5], [0.5, 0.0, 0.5]], **kwargs)
    for fit in (line_fit, plane_fit):
        assert [event[0] for event in fit["merges"]] == [1]
        assert fit["steps"] == 2 and fit["status"] == "step"
    print("   Planar mass, dipole and spread bounds and first post-merge steps on line and plane verified.")


def unit_tests():
    rng = np.random.default_rng(11)
    sigma = SIGMA_LINE
    x, _ = roots_legendre(300)
    x = 9.0 * x

    def direct(cen, wts):
        t = (x[None, :] - np.array(cen)[:, None]) / sigma
        g = np.array(wts)[:, None] * np.exp(-t * t / 2)
        return g.sum(0), (-t / sigma * g).sum(0)

    def block_from(cen, wts):
        cen, wts = np.array(cen, float), np.array(wts, float)
        mu = cen.mean(); d = (cen - mu) / sigma; c = wts * np.exp(-d * d / 2)
        return bl.Block(mu, np.poly(d)[2:], [np.sum(c * d**j) for j in range(len(cen))])

    worst = dict(field=0.0, jac=0.0, merge=0.0)
    for cen, wts in ([0.3], [1.2]), ([0.1, 0.5], [2.0, -1.5]), ([-0.4, 0.1, 0.9], [1.0, -2.0, 0.7]):
        b = block_from(cen, wts)
        V, Vx, cols, colsx = bl.block_fields(b, x, sigma, True)
        v, vx = direct(cen, wts)
        worst["field"] = max(worst["field"], np.max(abs(V - v)), np.max(abs(Vx - vx)))
        z, r = b.z(), b.r
        for i in range(2 * r):
            h = 1e-6
            zp, zm = z.copy(), z.copy(); zp[i] += h; zm[i] -= h
            Vp, Vxp = bl.block_fields(bl.Block(zp[0], zp[1:r], zp[r:]), x, sigma, False)
            Vm, Vxm = bl.block_fields(bl.Block(zm[0], zm[1:r], zm[r:]), x, sigma, False)
            worst["jac"] = max(worst["jac"], np.max(abs((Vp - Vm) / (2 * h) - cols[i])), np.max(abs((Vxp - Vxm) / (2 * h) - colsx[i])))
    b1, b2 = block_from([0.1, 0.5], [2.0, -1.5]), block_from([0.9], [0.7])
    bm = bl.merge(b1, b2, sigma)
    f = lambda b: bl.block_fields(b, x, sigma, False)
    worst["merge"] = max(np.max(abs(f(b1)[k] + f(b2)[k] - f(bm)[k])) for k in (0, 1))
    assert worst["field"] < 1e-13 and worst["jac"] < 1e-7 and worst["merge"] < 1e-13, worst

    # nearest real-rooted cubic against a fine search along the boundary
    smax, excess, moved = math.sqrt(S["spread"] / 3), 0.0, 0.0
    for k in range(400):
        sc = 10.0**rng.uniform(-6, 0.3) if k % 2 else 1.0
        p, q = sc**2 * rng.normal(0, 1.5), sc**3 * rng.normal(0, 1.5)
        u2, u3 = rng.uniform(0.3, 6), rng.uniform(0.3, 8)
        e2, e3, _ = bl.project_cubic(p, q, u2, u3, S["spread"])
        assert e2 <= 0 and 4 * e2**3 + 27 * e3**2 <= 1e-12 * (abs(4 * e2**3) + 27 * e3 * e3) + 1e-300
        if (e2, e3) == (p, q):
            continue
        d = ((e2 - p) / u2)**2 + ((e3 - q) / u3)**2
        s0 = math.sqrt(max(-p, 0) / 3 + abs(q)**(2 / 3) + 1e-300)
        best = 1e300
        for lo, hi in ((-smax, smax), (max(-3 * s0, -smax), min(3 * s0, smax))):
            s = np.linspace(lo, hi, 200001)
            best = min(best, (((-3 * s * s - p) / u2)**2 + ((2 * s**3 - q) / u3)**2).min())
        lim = math.sqrt(4 * S["spread"]**3 / 27)
        best = min(best, ((-S["spread"] - p) / u2)**2 + ((min(max(q, -lim), lim) - q) / u3)**2)
        excess = max(excess, (d - best) / max(best, 1e-300))
    for _ in range(400):                  # feasible points are fixed, also nearly closed triples
        sc = 10.0**rng.uniform(-9, 0.2)
        d = sc * rng.normal(0, 1, 3); d -= d.mean()
        if 0.5 * np.sum(d * d) > S["spread"]:
            continue
        e2, e3 = np.poly(d)[2:]
        a, b, _ = bl.project_cubic(e2, e3, 4.0, 6.0, S["spread"])
        moved = max(moved, abs(a - e2) / sc**2, abs(b - e3) / sc**3)
    assert excess < 1e-6 and moved < 1e-9, (excess, moved)

    # nearest planar pair data against a search over the axis
    excess2, moved2 = 0.0, 0.0
    th = np.linspace(0, math.pi, 2881)
    ee = np.stack((np.cos(th), np.sin(th)))
    for k in range(400):
        sc = 10.0**rng.uniform(-9, 0) if k % 2 else 1.0
        b, q, om = rng.normal(0, 1, 2), sc * rng.normal(0, 1, 3), rng.uniform(0.2, 3)
        p, Qn, _ = bp.project_pq(b, q, om, S["spread"])
        Sm = np.array([[q[0], q[1]], [q[1], q[2]]]); Qm = np.array([[Qn[0], Qn[1]], [Qn[1], Qn[2]]])
        d = np.sum((p - b)**2) + om**2 * np.sum((Qm - Sm)**2)
        eSe = np.einsum("in,ij,jn->n", ee, Sm, ee)
        c = ee.T @ b
        t = np.clip(eSe, 0.0, S["spread"])
        best = min(((b @ b - c * c) + om**2 * (t * t - 2 * t * eSe + np.sum(Sm**2))).min(), om**2 * np.sum(Sm**2))
        excess2 = max(excess2, (d - best) / max(best, 1e-300))
    for _ in range(400):
        a = rng.uniform(0, math.pi); e = np.array([math.cos(a), math.sin(a)])
        t, c = 10.0**rng.uniform(-14, 0.5), rng.normal()
        p0, q0 = c * e, t * np.array([e[0]**2, e[0] * e[1], e[1]**2])
        p, Qn, _ = bp.project_pq(p0, q0, rng.uniform(0.2, 3), S["spread"])
        moved2 = max(moved2, np.max(np.abs(p - p0)) / (1 + abs(c)), np.max(np.abs(Qn - q0)) / t)
    assert excess2 < 1e-6 and moved2 < 1e-9, (excess2, moved2)
    print("1. Block maps: field error %.1e, gradient error %.1e, merge error %.1e" % (worst["field"], worst["jac"], worst["merge"]))
    print("   Nearest points: relative excess over the search %.1e (cubic), %.1e (pair);" % (excess, excess2))
    print("   change of feasible points %.1e (cubic), %.1e (pair)" % (moved, moved2))
    check_merge_and_stop()


# ----------------------------------------------------------------------------- 2. endpoints
def line_error(row, x, w):
    s = SIGMA_LINE
    u, ux = np.zeros_like(x), np.zeros_like(x)
    for amp, b, k in row["atoms"]:
        y = (x - b) / s
        g = amp * np.exp(-y * y / 2)
        if k == 1:                               # sigma G' = -y g
            u += -y * g; ux += (y * y - 1) * g / s
        else:                                    # sigma^2 G'' = (y^2 - 1) g
            u += (y * y - 1) * g; ux += (3 * y - y**3) * g / s
    v, vx = np.zeros_like(x), np.zeros_like(x)
    for blk in row["blocks"]:
        y = (x - blk["mu"]) / s
        g = np.exp(-y * y / 2)
        e, m = blk["e"], blk["m"]
        if len(m) == 1:
            f, fp = m[0] + 0 * y, 0 * y
        elif len(m) == 2:
            h = math.sqrt(max(-e[0], 0.0))
            f = m[0] * np.cosh(h * y) + m[1] * (np.sinh(h * y) / h if h > 1e-8 else y * (1 + (h * y)**2 / 6))
            fp = m[0] * h * np.sinh(h * y) + m[1] * np.cosh(h * y)
        else:
            comp = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-e[1], -e[0], 0.0]])
            jet = expm(y[:, None, None] * comp) @ np.array(m)
            f, fp = jet[:, 0], jet[:, 1]
        v += g * f; vx += g * (fp - y * f) / s
    return math.sqrt((w @ ((v - u)**2 + (vx - ux)**2)) / (w @ (u * u + ux * ux)))


def plane_error(row, X, W):
    s = SIGMA_PLANE

    def gauss_poly(a, p, b):
        y = (X - np.array(b)[:, None]) / s
        g = np.exp(-0.5 * (y**2).sum(0))
        F = a + p[0] * y[0] + p[1] * y[1]
        return g * F, np.stack([g * (p[k] - y[k] * F) for k in range(2)]) / s

    u, du = np.zeros(X.shape[1]), np.zeros_like(X)
    for a, p, b in row["atoms"]:
        f, df = gauss_poly(a, p, b); u += f; du += df
    v, dv = np.zeros(X.shape[1]), np.zeros_like(X)
    for z in row["blocks"]:
        if len(z) == 3:
            f, df = gauss_poly(z[2], (0.0, 0.0), z[:2])
        else:
            beta, a, p, q = z[:2], z[2], np.array(z[3:5]), z[5:8]
            t = q[0] + q[2]
            if t <= 1e-10:                       # closed up to rounding: g (a + p.y) and its first correction
                f, df = gauss_poly(a, p, beta)
                if t > 0:
                    Q = np.array([[q[0], q[1]], [q[1], q[2]]])
                    y = (X - np.array(beta)[:, None]) / s
                    g = np.exp(-0.5 * (y**2).sum(0)); Qy = Q @ y
                    sq = y[0] * Qy[0] + y[1] * Qy[1]
                    py = p[0] * y[0] + p[1] * y[1]
                    c1 = a / 2 + py / 6
                    f = f + g * sq * c1
                    df = df + np.stack([g * (2 * Qy[k] * c1 + sq * p[k] / 6 - y[k] * sq * c1) for k in range(2)]) / s
            else:                                # two translates beta -+ sigma sqrt(t) e
                Q = np.array([[q[0], q[1]], [q[1], q[2]]])
                e = np.linalg.eigh(Q)[1][:, 1]
                d = math.sqrt(t); m1 = float(p @ e)
                f, df = 0.0, 0.0
                for sign in (-1.0, 1.0):
                    wgt = 0.5 * (a + sign * m1 / d) * math.exp(t / 2)
                    fi, dfi = gauss_poly(wgt, (0.0, 0.0), np.array(beta) + sign * s * d * e)
                    f, df = f + fi, df + dfi
        v += f; dv += df
    return math.sqrt((W @ ((v - u)**2 + ((dv - du)**2).sum(0))) / (W @ (u * u + (du**2).sum(0))))


def endpoints(rows):
    x, w = roots_legendre(1500); x, w = 18 * x, 18 * w
    t, tw = roots_legendre(140); t, tw = 12.5 * t, 12.5 * tw
    X = np.stack([a.ravel() for a in np.meshgrid(t, t, indexing="ij")]); W = np.outer(tw, tw).ravel()
    worst = 0.0
    for r in rows:
        e = line_error(r, x, w) if r["family"].startswith("L") else plane_error(r, X, W)
        gap = abs(e - r["error"])
        worst = max(worst, gap / (2e-10 + 1e-6 * r["error"]))
        assert gap <= 2e-10 + 1e-6 * r["error"], (r["family"], r["lam"], r["method"], r["idx"], e, r["error"])
    print("2. All %d final errors recomputed independently; largest discrepancy is %.2f of the allowance 2e-10 + 1e-6 e_H" % (len(rows), worst))


# ----------------------------------------------------------------------------- 3. table and counts
def fmt_lam(lam):
    return "%g" % lam


TARGET_SIZES = {"L2": [2], "L3": [3], "L5": [2, 3], "P2": [2], "P6": [2, 2, 2]}


def block_sizes(row):
    """Sorted sizes of the final blocks (line blocks store m; planar pairs have eight coordinates)."""
    if row["family"].startswith("L"):
        return sorted(len(b["m"]) for b in row["blocks"])
    return sorted(2 if len(z) == 8 else 1 for z in row["blocks"])


def bound_at_end(row):
    """True if a center or coefficient bound or the upper spread bound is active at termination."""
    if row["family"].startswith("L"):
        box = S["line"]["box"]
        return any(abs(b["mu"]) >= box or max(abs(m) for m in b["m"]) >= S["mbound"]
                   or (len(b["m"]) > 1 and -b["e"][0] >= S["spread"]) for b in row["blocks"])
    box = S["plane"]["box"]
    return any(max(abs(z[0]), abs(z[1])) >= box or abs(z[2]) >= S["mbound"]
               or (len(z) == 8 and (math.hypot(z[3], z[4]) >= S["mbound"] or z[5] + z[7] >= S["spread"])) for z in row["blocks"])


def summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["family"], r["lam"], r["method"]].append(r)
    table = []
    for fam in ("L2", "L3", "L5", "P2", "P6"):
        for lam in sorted({k[1] for k in groups if k[0] == fam}):
            b, o = groups[fam, lam, "blocks"], groups[fam, lam, "ordinary"]
            passes = [r["passes"] for r in b]
            table.append(dict(
                family=fam, lam=lam, n=len(b), P=b[0]["P"], solved=sum(r["error"] <= SOLVED for r in b),
                passes_median=int(np.median(passes)), passes_max=max(passes),
                coef=max(r["maxcoef"] / r["maxamp"] for r in b), worst=max(r["error"] for r in b),
                stops=sum(r["status"] == "step" and 0 < r["R"] <= S["tol"] for r in b),
                full=sum(r["centers_used"] == r["P"] and r["seeds"] == r["P"] for r in b),
                shape=sum(block_sizes(r) == TARGET_SIZES[fam] for r in b),
                bound_steps=sum(r["bound_active"] for r in b), bound_end=sum(bound_at_end(r) for r in b),
                o_solved=sum(r["error"] <= SOLVED for r in o), o_lo=min(r["error"] for r in o), o_hi=max(r["error"] for r in o),
                o_weight=max(r["maxweight"] / r["maxamp"] for r in o), o_limit=sum(r["status"] == "max_steps" for r in o)))
    return groups, table


def latex_table(table):
    """Body of Table 1: one row per family, entries for the linear and the semilinear model."""
    out = ["\\begin{tabular}{@{}lrrrrrrr@{}}\\toprule",
           "& & \\multicolumn{3}{c}{\\cref{alg:joint-adaptive}} & \\multicolumn{3}{c}{Singleton-only control}\\\\",
           "\\cmidrule(lr){3-5}\\cmidrule(l){6-8}",
           "Domain & $P$ & Met tol. & Passes & Coeff. & Met tol. & $10^2e_H$ & Weight\\\\", "\\midrule"]
    for fam in dict.fromkeys(t["family"] for t in table):
        a, b = [t for t in table if t["family"] == fam]
        domain = "Line" if fam.startswith("L") else "Plane"
        out.append("%s & %d & %d, %d & %d, %d (%d) & %.2f & %d, %d & %.1f--%.1f & %.1f\\\\" % (
            domain, a["P"], a["solved"], b["solved"], a["passes_median"], b["passes_median"],
            max(a["passes_max"], b["passes_max"]), max(a["coef"], b["coef"]), a["o_solved"], b["o_solved"],
            100 * min(a["o_lo"], b["o_lo"]), 100 * max(a["o_hi"], b["o_hi"]), max(a["o_weight"], b["o_weight"])))
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out)


# ----------------------------------------------------------------------------- 4. unsolved runs
def line_geometry():
    c = S["line"]
    return bl.Geometry(box=c["box"], spread=S["spread"], mbound=S["mbound"], unit_e=tuple(c["unit_e"]) + (1.0,),
                       unit_m=c["unit_m"], unit_mu=c["unit_mu"])


def projected_step(row):
    """Projected step per unit step size at the initial step size, |P_K(z - alpha0 grad E) - z| / alpha0 in the
    units of the solver, at the final state of a run on the line. Also returns the gradient blockwise."""
    c = S["line"]
    prob = bl.Problem(SIGMA_LINE, row["lam"], row["atoms"], box=c["box"], pad=c["pad"], nodes=c["nodes"])
    st = bl.State(prob, line_geometry(), [bl.Block(b["mu"], b["e"], b["m"]) for b in row["blocks"]])
    E, g, _ = st.energy_grad()
    z, u = st.zvec(), st.units()
    trial, _ = st.from_z(z - S["alpha0"] * u * u * g)
    grads, pos = [], 0
    for b in st.blocks:                           # order within a block: (mu; e2, ..., er; m0, ..., m_{r-1})
        grads.append(g[pos:pos + 2 * b.r]); pos += 2 * b.r
    return float(np.linalg.norm((trial.zvec() - z) / u)) / S["alpha0"], grads


def closed(block):
    return len(block["m"]) > 1 and max(abs(e) for e in block["e"]) == 0.0


def grouping(row):
    """Final grouping of a run on the line, e.g. ('closed pair', 'singleton')."""
    names = {1: "singleton", 2: "pair", 3: "triple"}
    return tuple(sorted(names[len(b["m"])] if len(b["m"]) == 1 else ("closed " if closed(b) else "open ") + names[len(b["m"])]
                        for b in row["blocks"]))


def split_unsolved(rows):
    """Unsolved runs either reached the pass limit while still moving, or ended with a zero step: the
    decrease required in the test of step 2 was below rounding, and backtracking shrank the step to nothing."""
    bad = [r for r in rows if r["error"] > SOLVED]
    limit = [r for r in bad if r["status"] == "max_steps"]
    ended = [r for r in bad if r["status"] == "step"]
    assert len(limit) + len(ended) == len(bad) and all(r["R"] == 0.0 for r in ended) and all(r["R"] > S["tol"] for r in limit)
    return bad, limit, ended


def unseeded_control(groups):
    out = {}
    for lam in (0.0, 10.0):
        rows = groups["L3", lam, "unseeded"]
        bad, limit, ended = split_unsolved(rows)
        R0, tri, grad, slope, offs = [], [], 0.0, [], []
        for r in ended:
            step, grads = projected_step(r)
            R0.append(step)
            if len(r["blocks"]) == 1 and closed(r["blocks"][0]) and len(r["blocks"][0]["m"]) == 3:
                g, blk = grads[0], r["blocks"][0]
                tri.append(r)
                grad = max(grad, abs(g[0]), *np.abs(g[3:]))      # derivatives in the mean and the coefficients
                slope.append(-g[1])                              # slope for opening: the direction of decreasing e2
                offs.append(abs(blk["mu"] - r["atoms"][0][1]) / SIGMA_LINE)
                assert abs(blk["m"][2]) > 0.1 * abs(r["atoms"][0][0])   # the state uses all three centers
        out[lam] = dict(n=len(rows), solved=len(rows) - len(bad), limit=len(limit), ended=len(ended), triples=len(tri),
                        limit_err=(min(r["error"] for r in limit), max(r["error"] for r in limit)),
                        ended_err=(min(r["error"] for r in ended), max(r["error"] for r in ended)), R0=max(R0),
                        tri_err=(min(r["error"] for r in tri), max(r["error"] for r in tri)), offset=(min(offs), max(offs)),
                        grad=float(grad), slope=float(min(slope)),
                        other=dict(Counter(grouping(r) for r in ended if r not in tri)))
    return out


def interacting_sites(groups):
    out = {}
    for lam in (0.0, 10.0):
        rows = groups["L5i", lam, "blocks"]
        bad, limit, ended = split_unsolved(rows)
        dist = lambda r: abs(r["atoms"][0][1] - r["atoms"][1][1]) / SIGMA_LINE
        far = [r for r in rows if dist(r) >= 4.5]
        R0, offs = [], []
        for r in ended:
            R0.append(projected_step(r)[0])
            site = {2: r["atoms"][0][1], 3: r["atoms"][1][1]}     # the dipole needs the pair, the second derivative the triple
            off = [abs(b["mu"] - site[len(b["m"])]) / SIGMA_LINE for b in r["blocks"] if closed(b)]
            assert block_sizes(r) == [2, 3] and len(off) == 1
            offs += off
        out[lam] = dict(n=len(rows), solved=len(rows) - len(bad), far=len(far), far_solved=sum(r["error"] <= SOLVED for r in far),
                        limit=len(limit), ended=len(ended), limit_sizes=sorted({tuple(block_sizes(r)) for r in limit}),
                        limit_err=(min(r["error"] for r in limit), max(r["error"] for r in limit)),
                        limit_R=(min(r["R"] for r in limit), max(r["R"] for r in limit)),
                        limit_coef=max(r["maxcoef"] / r["maxamp"] for r in limit),
                        ended_err=(min(r["error"] for r in ended), max(r["error"] for r in ended)), R0=max(R0),
                        offset=(min(offs), max(offs)), worst_solved=max(r["error"] for r in rows if r["error"] <= SOLVED))
    return out


def restart_example():
    """Section 3.3 at sigma = 1: the closed pair representing G for the target G - r."""
    x, w = roots_legendre(2000); x, w = 14 * x, 14 * w
    G = np.exp(-x * x / 2)
    ip = lambda a, a1, b, b1: float(w @ (a * b + a1 * b1))
    c = ip((x * x - 1) * G, (3 * x - x**3) * G, G, -x * G) / ip(G, -x * G, G, -x * G)

    class Target(bl.Problem):
        def target(self, xx):
            g = np.exp(-xx * xx / 2)
            return g - ((xx * xx - 1) * g - c * g), -xx * g - ((3 * xx - xx**3) * g + c * xx * g)

    cl = S["line"]
    prob = Target(1.0, 0.0, [], box=cl["box"], pad=cl["pad"], nodes=cl["nodes"])
    geom = line_geometry()
    kw = dict(P=2, rmax=cl["rmax"], rho=S["rho_over_sigma"], tol=S["tol"], alpha0=S["alpha0"], dec=S["dec"],
              shrink=S["shrink"], varsigma=S["varsigma"])
    pair = bl.Block(0.0, [0.0], [1.0, 0.0])
    st = bl.State(prob, geom, [pair])
    E, g, (v, vx, _, _) = st.energy_grad()        # order (mu; e2; m0, m1)
    z, u = st.zvec(), st.units()
    trial, _ = st.from_z(z - S["alpha0"] * u * u * g)
    R0 = float(np.linalg.norm((trial.zvec() - z) / u)) / S["alpha0"]
    again = bl.run(prob, geom, max_steps=20000, init=[bl.Block(0.0, [], [1.0])], **kw)
    blk = again["state"].blocks[0]
    st2 = bl.State(prob, geom, [blk])
    E2, g2, _ = st2.energy_grad()
    z2, u2 = st2.zvec(), st2.units()
    trial2, _ = st2.from_z(z2 - S["alpha0"] * u2 * u2 * g2)
    return dict(e0=prob.rel_error(v, vx), grad=float(max(abs(g[0]), abs(g[2]), abs(g[3]))), open_slope=float(-g[1]), R0=R0,
                seed=again["seeds"][0][1], eta=again["seeds"][0][2], passes=again["steps"], status=again["status"],
                error=again["error"], site=blk.mu, closed=bool(np.all(blk.e == 0)), m=blk.m.tolist(),
                R0_end=float(np.linalg.norm((trial2.zvec() - z2) / u2)) / S["alpha0"], open_slope_end=float(-g2[1]))


# The numbers printed in the paper. main() recomputes them from block_descent_results.json.
EXPECTED = dict(
    table=["Line & 2 & 100, 100 & 49, 44 (153) & 1.00 & 0, 0 & 1.3--1.9 & 2.3\\\\",
           "Line & 3 & 100, 100 & 227, 267 (679) & 2.00 & 0, 0 & 4.8--7.3 & 6.3\\\\",
           "Line & 5 & 100, 100 & 242, 256 (659) & 2.00 & 0, 0 & 2.8--7.1 & 5.9\\\\",
           "Plane & 2 & 100, 100 & 321, 358 (12114) & 1.00 & 0, 0 & 1.1--2.2 & 2.4\\\\",
           "Plane & 6 & 50, 50 & 588, 688 (10163) & 1.00 & 0, 0 & 1.3--1.9 & 2.3\\\\"],
    # Section 4.1: all 900 runs solved, stopped by the test on R with all P centers in the blocks of the target;
    # a bound was active at some step of two runs and at no final state; the control solved none
    blocks=dict(runs=900, solved=900, stops=900, full=900, shape=900, bound_steps=2, bound_end=0,
                control_solved=0, control_limit=900),
    worst=2.5e-9, coef=2.0 + 1e-9, control=(1.1e-2, 7.3e-2), slow={"P2": [5, 5], "P6": [6, 5]},
    # Section 4.3, per model: [solved, at the pass limit, ended with a zero step, of these closed triples]
    unseeded={0.0: [47, 7, 46, 38], 10.0: [48, 6, 46, 43]},
    # the other eleven runs that ended with a zero step: a singleton and a closed pair, or an open triple
    other={0.0: {("closed pair", "singleton"): 4, ("open triple",): 4}, 10.0: {("closed pair", "singleton"): 3}},
    # [solved, solved and all with sites at least 4.5 sigma apart, at the pass limit, ended with a zero step]
    interacting={0.0: [79, 24, 24, 18, 3], 10.0: [78, 24, 24, 20, 2]},
    bounds=dict(R0=1e-7, grad=2e-7, uns_err=(0.43, 0.905), uns_limit=(0.485, 0.50), uns_offset=(1.2, 3.05),
                int_limit=(0.02, 0.225), int_err=(0.06, 0.135), int_offset=(0.95, 1.45)),
    pair=(0.717, 1.69, 1.52, 0.465),      # e_H of the closed pair, |b*|, |eta|, e_H with a free center
)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--latex", action="store_true", help="print the body of Table 1")
    ap.add_argument("--skip-endpoints", action="store_true")
    args = ap.parse_args()
    results = Path(__file__).with_name("block_descent_results.json")
    if not results.is_file():
        ap.error("run python3 run_block_descent.py first to generate block_descent_results.json")
    record = json.loads(results.read_text())
    rows = record["runs"]
    assert record["settings"] == json.loads(json.dumps(S)), "the results were produced with other settings"
    unit_tests()
    if not args.skip_endpoints:
        endpoints(rows)
    groups, table = summary(rows)
    tot = lambda key: sum(t[key] for t in table)
    print("3. Table 1")
    print("   family lambda met tol. passes med (max)  coeff  | singleton-only met tol.  e_H range            weight")
    for t in table:
        print("   %-4s   %-5s  %3d/%-3d  %5d (%5d)    %5.2f  |   %3d/%-3d        %.1e to %.1e   %5.1f" % (
            t["family"], fmt_lam(t["lam"]), t["solved"], t["n"], t["passes_median"], t["passes_max"], t["coef"],
            t["o_solved"], t["n"], t["o_lo"], t["o_hi"], t["o_weight"]))
    worst, coef = max(t["worst"] for t in table), max(t["coef"] for t in table)
    o_lo, o_hi = min(t["o_lo"] for t in table), max(t["o_hi"] for t in table)
    print("   Algorithm 3.1: %d of %d runs met the error tolerance, %d stopped with 0 < R <= %g, %d inserted all P centers," % (
        tot("solved"), tot("n"), tot("stops"), S["tol"], tot("full")))
    print("   %d ended with the blocks of the target; a bound was active at some step of %d runs and at the end of %d;" % (
        tot("shape"), tot("bound_steps"), tot("bound_end")))
    print("   largest final error %.2e, largest coefficient ratio %.3f" % (worst, coef))
    print("   singleton-only control: %d runs met the error tolerance, %d at the pass limit, errors %.2e to %.2e, largest weight ratio %.1f" % (
        tot("o_solved"), tot("o_limit"), o_lo, o_hi, max(t["o_weight"] for t in table)))
    print("4. Unsolved runs")
    uns = unseeded_control(groups)
    for lam, s in uns.items():
        print("   Center insertion disabled (L3), lambda=%s: %d of %d met the error tolerance; %d at the pass limit with e_H %.3f to %.3f;" % (
            fmt_lam(lam), s["solved"], s["n"], s["limit"], *s["limit_err"]))
        print("      %d ended with a zero step, e_H %.3f to %.3f, projected step per unit step size at most %.1e;" % (
            s["ended"], *s["ended_err"], s["R0"]))
        print("      %d of these at one closed triple, e_H %.3f to %.3f, %.2f to %.2f sigma from the site," % (
            s["triples"], *s["tri_err"], *s["offset"]))
        print("      |dE/d(mean, coefficients)| <= %.1e, opening slope >= %.3f;" % (s["grad"], s["slope"]))
        print("      the other runs that ended with a zero step: %s" % ", ".join("%d x %s" % (n, " + ".join(g)) for g, n in sorted(s["other"].items())))
    ints = interacting_sites(groups)
    for lam, s in ints.items():
        print("   Interacting sites (L5i), lambda=%s: %d of %d solved (largest error %.2e), %d of %d with sites at least 4.5 sigma apart;" % (
            fmt_lam(lam), s["solved"], s["n"], s["worst_solved"], s["far_solved"], s["far"]))
        print("      %d at the pass limit with block sizes %s, e_H %.3f to %.3f, R %.1e to %.1e, coefficient ratio up to %.1f;" % (
            s["limit"], s["limit_sizes"], *s["limit_err"], *s["limit_R"], s["limit_coef"]))
        print("      %d ended with a zero step, e_H %.3f to %.3f, projected step at most %.1e, closed block %.2f to %.2f sigma from its site" % (
            s["ended"], *s["ended_err"], s["R0"], *s["offset"]))
    rs = restart_example()
    assert rs["grad"] < 1e-12 and rs["open_slope"] > 1 and rs["R0"] < 1e-12 and rs["status"] == "step" and rs["closed"]
    assert rs["R0_end"] < 1e-6 and rs["open_slope_end"] > 0
    print("   Stationary pair (Section 3.3): closed pair e_H %.4f, |dE/d(mean, coefficients)| %.1e, opening slope %.3f," % (
        rs["e0"], rs["grad"], rs["open_slope"]))
    print("      projected step per unit step size %.1e;" % rs["R0"])
    print("      from the singleton with a free center: center inserted at |b| = %.3f with |eta| = %.3f, end after %d passes, e_H %.4f," % (
        abs(rs["seed"]), abs(rs["eta"]), rs["passes"], rs["error"]))
    print("      closed pair at |mean| = %.4f with |m| = (%.4f, %.4f), projected step %.1e, opening slope %.3f" % (
        abs(rs["site"]), abs(rs["m"][0]), abs(rs["m"][1]), rs["R0_end"], rs["open_slope_end"]))
    if args.latex:
        print(latex_table(table))
    if EXPECTED is not None:
        X = EXPECTED
        assert latex_table(table).splitlines()[5:-2] == X["table"], "Table 1 differs from the paper"
        got = dict(runs=tot("n"), solved=tot("solved"), stops=tot("stops"), full=tot("full"), shape=tot("shape"),
                   bound_steps=tot("bound_steps"), bound_end=tot("bound_end"), control_solved=tot("o_solved"), control_limit=tot("o_limit"))
        assert got == X["blocks"], got
        assert worst <= X["worst"] and coef <= X["coef"] and X["control"][0] <= o_lo and o_hi <= X["control"][1]
        for fam, counts in X["slow"].items():
            assert [sum(r["passes"] > 2000 for r in groups[fam, lam, "blocks"]) for lam in (0.0, 1.0)] == counts
        for lam in (0.0, 10.0):
            s, t = uns[lam], ints[lam]
            assert [s["solved"], s["limit"], s["ended"], s["triples"]] == X["unseeded"][lam], (lam, s)
            assert s["other"] == X["other"][lam], (lam, s["other"])
            assert [t["solved"], t["far_solved"], t["far"], t["limit"], t["ended"]] == X["interacting"][lam], (lam, t)
            assert t["limit_sizes"] == [(1, 2, 2)]
            b = X["bounds"]
            assert s["R0"] < b["R0"] and t["R0"] < b["R0"] and s["grad"] < b["grad"] and s["slope"] > 0
            assert b["uns_err"][0] <= s["ended_err"][0] and s["ended_err"][1] <= b["uns_err"][1]
            assert b["uns_limit"][0] <= s["limit_err"][0] and s["limit_err"][1] <= b["uns_limit"][1]
            assert b["uns_offset"][0] <= s["offset"][0] and s["offset"][1] <= b["uns_offset"][1]
            assert b["int_limit"][0] <= t["limit_err"][0] and t["limit_err"][1] <= b["int_limit"][1]
            assert b["int_err"][0] <= t["ended_err"][0] and t["ended_err"][1] <= b["int_err"][1]
            assert b["int_offset"][0] <= t["offset"][0] and t["offset"][1] <= b["int_offset"][1]
        assert abs(rs["e0"] - X["pair"][0]) < 5e-4 and abs(abs(rs["seed"]) - X["pair"][1]) < 5e-3
        assert abs(abs(rs["eta"]) - X["pair"][2]) < 5e-3 and abs(rs["error"] - X["pair"][3]) < 5e-4 and 25 <= rs["passes"] <= 35
        print("5. Table 1 and the counts and ranges quoted in Sections 4.1 and 4.3 agree with the paper.")


if __name__ == "__main__":
    main()
