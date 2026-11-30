"""Algorithm 3.1 on the line: joint descent with seeding and adaptive merging.

A block of r centers mu + sigma*d_l stores z = (mu; e_2..e_r; m_0..m_{r-1}), see (3.3):
  prod_l (X - d_l) = X^r + e_2 X^(r-2) + ... + e_r          (centered displacements)
  V(x) = g(y) f(y),  y = (x - mu)/sigma,  g(y) = exp(-y^2/2),
  f^(r) + e_2 f^(r-2) + ... + e_r f = 0,  f^(j)(0) = m_j.
For distinct centers f(y) = sum_l c_l exp(d_l y) with c_l = w_l exp(-d_l^2/2).
Blocks of one, two and three centers are implemented. Requires NumPy and SciPy.
"""
import math
import numpy as np
from numpy.polynomial.hermite_e import hermeval
from scipy.special import roots_legendre


def small_N(d):
    """sinh d - d without cancellation."""
    d = np.asarray(d, float)
    out = np.sinh(d) - d
    s = np.abs(d) < 0.3
    ds = d[s]; d2 = ds * ds
    out[s] = ds * d2 / 6 * (1 + d2 / 20 * (1 + d2 / 42 * (1 + d2 / 72 * (1 + d2 / 110))))
    return out


def small_F(d):
    """cosh d - 1 - d^2/2 without cancellation."""
    d = np.asarray(d, float)
    out = np.cosh(d) - 1 - 0.5 * d * d
    s = np.abs(d) < 0.3
    d2 = d[s]**2
    out[s] = d2 * d2 / 24 * (1 + d2 / 30 * (1 + d2 / 56 * (1 + d2 / 90 * (1 + d2 / 132))))
    return out


# ----------------------------------------------------------------------------
# problem: manufactured solution, quadrature, energy
# ----------------------------------------------------------------------------
class Problem:
    def __init__(self, sigma, lam, atoms, box=2.0, pad=9.0, nodes=480):
        self.sigma, self.lam, self.atoms, self.box = sigma, lam, atoms, box
        L = box + pad * sigma
        x, w = roots_legendre(nodes)
        self.x, self.w = L * x, L * w
        self.u, self.ux = self.target(self.x)
        self.unorm2 = float(self.w @ (self.u**2 + self.ux**2))
        self.Su = np.sinh(self.u)
        self.Cu1 = 2.0 * np.sinh(0.5 * self.u)**2        # cosh u - 1

    def target(self, x):
        u, ux = np.zeros_like(x), np.zeros_like(x)
        for amp, b, k in self.atoms:
            t = (x - b) / self.sigma
            g = amp * np.exp(-t * t / 2)
            ck = np.zeros(k + 1); ck[k] = 1
            ck1 = np.zeros(k + 2); ck1[k + 1] = 1
            u += g * (-1)**k * hermeval(t, ck)
            ux += g * (-1)**(k + 1) * hermeval(t, ck1) / self.sigma
        return u, ux

    def energy_parts(self, v, vx):
        """E = J(v) - J(u*) >= 0 and the weak residual densities (r0, r1):
        <r_v, phi> = int r1 phi' + r0 phi."""
        dv, dvx = v - self.u, vx - self.ux
        E = 0.5 * float(self.w @ (dv * dv + dvx * dvx))
        r0 = dv.copy()
        if self.lam:
            # Bregman distance of F(t) = cosh t - 1 - t^2/2 between v and u*,
            # written as a sum of nonnegative-order terms to avoid cancellation:
            # F(u+d) - F(u) - F'(u) d = (cosh u - 1) 2 sinh^2(d/2) + F(d) + sinh(u) N(d)
            Nd, Fd = small_N(dv), small_F(dv)
            sh = np.sinh(0.5 * dv)
            breg = self.Cu1 * 2.0 * sh * sh + Fd + self.Su * Nd
            E += self.lam * float(self.w @ breg)
            # N(u+d) - N(u) = sinh u (cosh d - 1) + cosh u sinh d - d
            #               = sinh u * 2 sinh^2(d/2) + (cosh u - 1) sinh d + N(d)
            r0 += self.lam * (self.Su * 2.0 * sh * sh + self.Cu1 * np.sinh(dv) + Nd)
        return E, r0, dvx

    def rel_error(self, v, vx):
        dv, dvx = v - self.u, vx - self.ux
        return math.sqrt(float(self.w @ (dv * dv + dvx * dvx)) / self.unorm2)


# ----------------------------------------------------------------------------
# blocks
# ----------------------------------------------------------------------------
class Block:
    __slots__ = ("mu", "e", "m")

    def __init__(self, mu, e, m):
        self.mu, self.e, self.m = float(mu), np.array(e, float), np.array(m, float)

    @property
    def r(self):
        return len(self.m)

    def copy(self):
        return Block(self.mu, self.e.copy(), self.m.copy())

    def disp(self):
        """Centered displacements d_l (in units of sigma), sorted."""
        r = self.r
        if r == 1:
            return np.zeros(1)
        if r == 2:
            s = max(-self.e[0], 0.0)
            h = math.sqrt(s)
            return np.array([-h, h])
        coef = np.concatenate(([1.0, 0.0], self.e))
        return np.sort(np.roots(coef).real)

    def z(self):
        return np.concatenate(([self.mu], self.e, self.m))


def sequences(e, m, nt):
    """Extended moments m_n (n <= nt) and their derivatives.
    Rows: [m; d m/d m_0..m_{r-1}; d m/d e_2..e_r]."""
    r = len(m)
    S = np.zeros((1 + r + (r - 1), nt + 1))
    S[0, :r] = m
    for i in range(r):
        S[1 + i, i] = 1.0
    for n in range(r, nt + 1):
        for j in range(2, r + 1):
            ej = e[j - 2]
            S[:, n] -= ej * S[:, n - j]
            S[1 + r + (j - 2), n] -= S[0, n - j]
    return S


def nterms(e, ymax):
    r = len(e) + 1
    if r == 1:
        return 3
    dmax = math.sqrt(max(-2.0 * e[0], 0.0) * (r - 1) / r) + 1e-3
    # crude bound on the largest root also for slightly infeasible trial data
    dmax = max(dmax, max(abs(c)**(1.0 / (j + 2)) for j, c in enumerate(e)))
    return min(int(math.e * dmax * ymax) + 24, 400)


def block_fields(blk, x, sigma, jac=True):
    """V, V_x at the nodes x, and (if jac) the columns dV/dz, dV_x/dz
    in the order (mu; e_2..e_r; m_0..m_{r-1})."""
    y = (x - blk.mu) / sigma
    g = np.exp(-y * y / 2)
    r = blk.r
    nt = nterms(blk.e, float(np.max(np.abs(y))))
    S = sequences(blk.e, blk.m, nt + 2)
    T = np.empty((nt + 1, len(y)))
    T[0] = 1.0
    for n in range(1, nt + 1):
        T[n] = T[n - 1] * (y / n)
    if not jac:
        f, fp = S[0, :nt + 1] @ T, S[0, 1:nt + 2] @ T
        return g * f, g * (fp - y * f) / sigma
    F = S[:, :nt + 1] @ T
    Fp = S[:, 1:nt + 2] @ T
    val = g * F
    der = g * (Fp - y * F) / sigma
    fpp = S[0, 2:nt + 3] @ T
    vxx = g * (fpp - 2 * y * Fp[0] + (y * y - 1) * F[0]) / sigma**2
    V, Vx = val[0], der[0]
    cols = np.vstack((-Vx, val[1 + r:], val[1:1 + r]))
    colsx = np.vstack((-vxx, der[1 + r:], der[1:1 + r]))
    return V, Vx, cols, colsx


def deriv_at(blk, y0, order):
    """f^(l)(y0) for l = 0..order from the extended moment series."""
    nt = nterms(blk.e, abs(y0)) + order
    S = sequences(blk.e, blk.m, nt + order)[0]
    t = np.empty(nt + 1)
    t[0] = 1.0
    for n in range(1, nt + 1):
        t[n] = t[n - 1] * y0 / n
    return np.array([S[l:l + nt + 1] @ t for l in range(order + 1)])


def merge(b1, b2, sigma):
    """Exact transfer of two blocks into one block with the same field."""
    r = b1.r + b2.r
    mu = (b1.r * b1.mu + b2.r * b2.mu) / r
    cen = np.concatenate((b1.mu + sigma * b1.disp(), b2.mu + sigma * b2.disp()))
    d = (cen - mu) / sigma
    coef = np.poly(d)
    e = coef[2:]
    m = np.zeros(r)
    for b in (b1, b2):
        D = (b.mu - mu) / sigma
        fl = deriv_at(b, -D, r - 1)
        amp = math.exp(-D * D / 2)
        for j in range(r):
            m[j] += amp * sum(math.comb(j, l) * D**(j - l) * fl[l] for l in range(j + 1))
    return Block(mu, e, m)


# ----------------------------------------------------------------------------
# metric and projection
# ----------------------------------------------------------------------------
class Geometry:
    """Bounds and coordinate units. The distance used for projection is the
    Euclidean norm of the coordinates divided by their units."""

    def __init__(self, box=2.0, spread=2.25, mbound=1e3, unit_e=(1.0, 1.0, 1.0), unit_m=1.0, unit_mu=1.0):
        self.box, self.spread, self.mbound = box, spread, mbound
        self.unit_e, self.unit_m, self.unit_mu = unit_e, unit_m, unit_mu

    def units(self, r):
        return np.concatenate(([self.unit_mu], self.unit_e[:r - 1], np.full(r, self.unit_m)))

    def project(self, r, z):
        """Nearest feasible point to z in the scaled norm; also reports whether a bound is active."""
        out = z.copy()
        active = False
        mu = min(max(z[0], -self.box), self.box)
        active |= mu != z[0]
        out[0] = mu
        m = np.clip(z[r:], -self.mbound, self.mbound)
        active |= bool(np.any(m != z[r:]))
        out[r:] = m
        if r == 2:
            s = min(max(-z[1], 0.0), self.spread)
            active |= (-z[1] > self.spread)
            out[1] = -s
        elif r == 3:
            e2, e3, hit = project_cubic(z[1], z[2], self.unit_e[0], self.unit_e[1], self.spread)
            active |= hit
            out[1], out[2] = e2, e3
        elif r > 3:
            raise NotImplementedError
        return out, active


def project_cubic(p, q, u2, u3, spread):
    """Nearest point to (p,q) on {X^3 + e2 X + e3 real-rooted, -e2 <= spread}
    for the distance ((e2-p)/u2)^2 + ((e3-q)/u3)^2. Returns (e2, e3, spread bound active).

    A point outside the set projects to its boundary: the curve e2 = -3 s^2, e3 = 2 s^3 of
    polynomials with roots (s, s, -2s), or the segment -e2 = spread. On the curve the distance
    is stationary at s = 0 or at a real root of
        2 s^4/u3^2 + 3 s^2/u2^2 - q s/u3^2 + p/u2^2 = 0,
    which is solved in the scaled variable s/kappa so that small roots are accurate."""
    disc = 4 * p**3 + 27 * q * q
    if p <= 0 and -p <= spread and disc <= 1e-13 * (abs(4 * p**3) + 27 * q * q):
        return p, q, False
    a2, a3 = 1.0 / u2**2, 1.0 / u3**2
    smax = math.sqrt(spread / 3.0)
    cands = [0.0, smax, -smax]
    kappa = max(math.sqrt(abs(p)), abs(q)**(1.0 / 3.0))
    if kappa > 0:
        pt, qt = p / kappa**2, q / kappa**3
        roots = np.roots([2 * a3 * kappa**2, 0.0, 3 * a2, -qt * a3 * kappa**2, pt * a2])
        cands += [kappa * t.real for t in roots if abs(t.imag) < 1e-9 * (1 + abs(t.real)) and abs(kappa * t.real) <= smax]
    best = None
    for s in cands:
        e2, e3 = -3 * s * s, 2 * s**3
        dist = a2 * (e2 - p)**2 + a3 * (e3 - q)**2
        if best is None or dist < best[0]:
            best = (dist, e2, e3, abs(s) >= smax)
    # the segment -e2 = spread
    lim = math.sqrt(4 * spread**3 / 27.0)
    e3 = min(max(q, -lim), lim)
    dist = a2 * (-spread - p)**2 + a3 * (e3 - q)**2
    if dist < best[0]:
        best = (dist, -spread, e3, True)
    return best[1], best[2], best[3]


# ----------------------------------------------------------------------------
# the method
# ----------------------------------------------------------------------------
class State:
    def __init__(self, prob, geom, blocks=None):
        self.prob, self.geom = prob, geom
        self.blocks = blocks or []

    def size(self):
        return sum(b.r for b in self.blocks)

    def fields(self, jac=False):
        x, s = self.prob.x, self.prob.sigma
        v, vx = np.zeros_like(x), np.zeros_like(x)
        cols, colsx = [], []
        for b in self.blocks:
            if jac:
                V, Vx, c, cx = block_fields(b, x, s, True)
                cols.append(c); colsx.append(cx)
            else:
                V, Vx = block_fields(b, x, s, False)
            v += V; vx += Vx
        if jac:
            return v, vx, (np.vstack(cols) if cols else np.zeros((0, len(x)))), (np.vstack(colsx) if cols else np.zeros((0, len(x))))
        return v, vx

    def energy(self):
        v, vx = self.fields()
        return self.prob.energy_parts(v, vx)[0]

    def energy_grad(self):
        v, vx, cols, colsx = self.fields(True)
        E, r0, r1 = self.prob.energy_parts(v, vx)
        w = self.prob.w
        g = cols @ (w * r0) + colsx @ (w * r1)
        return E, g, (v, vx, r0, r1)

    def zvec(self):
        return np.concatenate([b.z() for b in self.blocks]) if self.blocks else np.zeros(0)

    def units(self):
        return np.concatenate([self.geom.units(b.r) for b in self.blocks]) if self.blocks else np.zeros(0)

    def from_z(self, z):
        """Project z blockwise and return the new state and bound activity."""
        new, pos, active = [], 0, False
        for b in self.blocks:
            r = b.r
            zb, act = self.geom.project(r, z[pos:pos + 2 * r])
            active |= act
            new.append(Block(zb[0], zb[1:r], zb[r:]))
            pos += 2 * r
        return State(self.prob, self.geom, new), active

    def centers(self):
        return [b.mu + self.prob.sigma * b.disp() for b in self.blocks]

    def scan(self, rho, rmax):
        """Step 3 of Algorithm 3.1: among the feasible merges of two blocks with at most rmax
        centers together and combined diameter at most rho, carry out the one with the
        smallest diameter (ties by label); repeat until none remains."""
        merges = []
        while True:
            cen = self.centers()
            best = None
            for i in range(len(self.blocks)):
                for j in range(i + 1, len(self.blocks)):
                    if self.blocks[i].r + self.blocks[j].r > rmax:
                        continue
                    allc = np.concatenate((cen[i], cen[j]))
                    diam = float(allc.max() - allc.min())
                    if diam > rho or (best is not None and diam >= best[0]):
                        continue
                    nb = merge(self.blocks[i], self.blocks[j], self.prob.sigma)
                    zb, act = self.geom.project(nb.r, nb.z())
                    if act or np.max(np.abs(zb - nb.z())) > 1e-9 * (1 + np.max(np.abs(zb))):
                        continue                     # the merged block would violate a bound
                    best = (diam, i, j, Block(zb[0], zb[1:nb.r], zb[nb.r:]))
            if best is None:
                return merges
            _, i, j, nb = best
            self.blocks = [b for k, b in enumerate(self.blocks) if k not in (i, j)] + [nb]
            merges.append((i, j, nb.r))

    def maxcoef(self):
        return max((float(np.max(np.abs(b.m))) for b in self.blocks), default=0.0)

    def maxweight(self):
        """Largest ordinary weight |w_l| represented (inf if a block has coincident centers)."""
        out = 0.0
        for b in self.blocks:
            if b.r == 1:
                out = max(out, abs(b.m[0])); continue
            d = b.disp()
            if np.min(np.diff(d)) <= 0:
                return math.inf
            c = np.linalg.solve(np.vander(d, increasing=True).T, b.m)
            out = max(out, float(np.max(np.abs(c * np.exp(d * d / 2)))))
        return out

    def eta(self, r0, r1, bgrid):
        """eta(b) = <r_v, tau_b G> on a grid of b."""
        x, w, s = self.prob.x, self.prob.w, self.prob.sigma
        t = (x[None, :] - bgrid[:, None]) / s
        G = np.exp(-t * t / 2)
        return G @ (w * r0) + (-t / s * G) @ (w * r1)

    def best_seed(self, r0, r1, ngrid=801):
        box = self.geom.box
        bg = np.linspace(-box, box, ngrid)
        val = self.eta(r0, r1, bg)
        k = int(np.argmax(np.abs(val)))
        lo, hi = bg[max(k - 1, 0)], bg[min(k + 1, ngrid - 1)]
        for _ in range(3):                      # refine on nested local grids
            loc = np.linspace(lo, hi, 41)
            vloc = self.eta(r0, r1, loc)
            kk = int(np.argmax(np.abs(vloc)))
            lo, hi = loc[max(kk - 1, 0)], loc[min(kk + 1, 40)]
        return float(loc[kk]), float(vloc[kk])


def run(prob, geom, P, rmax, rho, max_steps=20000, tol=1e-9, alpha0=0.5, dec=0.1, shrink=0.5,
        varsigma=10.0, scan_every=1, seed=True, init=None, trace_every=0, on_accept=None):
    """Algorithm 3.1. Each pass: (1) seed, (2) joint projected step with backtracking, (3) scan.
    The finite stopping test requires an unchanged grouping and no pending insertion.
    A problem may supply energy_decrease(v, vx, vt, vxt) to evaluate J(v)-J(vt)
    directly in the line search. on_accept(state, info) observes the post-scan state.
    The reported error is None when the problem has no reference solution.
    """
    st = State(prob, geom, [b.copy() for b in (init or [])])
    info = dict(steps=0, evals=0, merges=[], seeds=[], status="max_steps", bound_hits=0, trace=[])
    zero = np.zeros_like(prob.x)

    def evaluate():
        if st.blocks:
            return st.energy_grad()
        E0, r0, r1 = prob.energy_parts(zero, zero)
        return E0, np.zeros(0), (zero, zero, r0, r1)

    info["merges"] += [(0, *m) for m in st.scan(rho, rmax)]
    E, g, (v, vx, r0, r1) = evaluate()
    energy_decrease = getattr(prob, "energy_decrease", None)
    R = 0.0
    for it in range(max_steps):
        # (1) seed
        if seed and st.size() < P:
            bstar, eta = st.best_seed(r0, r1)
            if abs(eta) > varsigma * R:
                st.blocks.append(Block(bstar, [], [0.0]))
                info["seeds"].append((it, bstar, eta))
                E, g, (v, vx, r0, r1) = evaluate()
        if not st.blocks:
            info["status"] = "empty"
            break
        # (2) joint step
        u = st.units()
        z = st.zvec()
        alpha = alpha0
        while True:
            trial, act = st.from_z(z - alpha * u * u * g)
            dz = (trial.zvec() - z) / u
            n2 = float(dz @ dz)
            if energy_decrease is None:
                decrease = E - trial.energy()
            else:
                vt, vxt = trial.fields()
                decrease = energy_decrease(v, vx, vt, vxt)
            info["evals"] += 1
            if decrease >= dec / (2 * alpha) * n2:
                break
            alpha *= shrink
            if alpha < 1e-18:
                break
        if alpha < 1e-18:
            info["status"] = "backtrack"
            break
        info["bound_hits"] += int(act)
        st = trial
        R = math.sqrt(n2) / alpha
        info["steps"] = it + 1
        # (3) scan
        pass_merges = st.scan(rho, rmax) if (it + 1) % scan_every == 0 else []
        info["merges"] += [(it + 1, *m) for m in pass_merges]
        E, g, (v, vx, r0, r1) = evaluate()
        if on_accept is not None:
            on_accept(st, info)
        if trace_every and (it % trace_every == 0):
            error = prob.rel_error(v, vx) if hasattr(prob, "rel_error") else None
            info["trace"].append((it + 1, error, R, E, st.maxcoef(), st.maxweight()))
        if not pass_merges and R <= tol and not (seed and st.size() < P and abs(st.best_seed(r0, r1)[1]) > varsigma * R):
            info["status"] = "step"
            break
    error = prob.rel_error(v, vx) if hasattr(prob, "rel_error") else None
    info.update(E=E, error=error, last_step=R, state=st, maxcoord=st.maxcoef(),
                eta_max=abs(st.best_seed(r0, r1)[1]))
    return info
