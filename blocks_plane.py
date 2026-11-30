"""Algorithm 3.1 in the plane with blocks of at most two centers.

A singleton stores (b, w). A pair with centers beta -+ sigma*sqrt(t)*e stores (beta, a, p, Q), see (3.4):
  V(x) = g(y) [ a C(s) + (p.y) S(s) ],   y = (x-beta)/sigma,  s = y^T Q y,
  C(s) = cosh sqrt(s),  S(s) = sinh sqrt(s)/sqrt(s),  Q = t e e^T,  p = m_1 e.
For distinct centers a = c_- + c_+ and m_1 = sqrt(t) (c_+ - c_-) with c_-+ = w_-+ exp(-t/2).
Requires NumPy and SciPy and the module blocks_line.
"""
import math
import numpy as np
from scipy.special import roots_legendre
from blocks_line import small_N, small_F


def CS(s):
    """C, S, S', S'' for s >= 0 (entire functions of s)."""
    s = np.asarray(s, float)
    C = np.empty_like(s); S = np.empty_like(s); S1 = np.empty_like(s); S2 = np.empty_like(s)
    small = s < 0.25
    t = s[small]
    C[small] = 1 + t / 2 * (1 + t / 12 * (1 + t / 30 * (1 + t / 56 * (1 + t / 90 * (1 + t / 132)))))
    S[small] = 1 + t / 6 * (1 + t / 20 * (1 + t / 42 * (1 + t / 72 * (1 + t / 110 * (1 + t / 156)))))
    S1[small] = 1 / 6 + t / 60 * (1 + t / 28 * (1 + t / 54 * (1 + t / 88 * (1 + t / 130 * (1 + t / 180)))))
    # S'' = sum n(n-1) s^(n-2)/(2n+1)! = 1/60 + s/840 + s^2/30240 + ...
    S2[small] = 1 / 60 * (1 + t / 14 * (1 + t / 36 * (1 + t / 66 * (1 + t / 104 * (1 + t / 150)))))
    big = ~small
    r = np.sqrt(s[big])
    c, sh = np.cosh(r), np.sinh(r) / r
    C[big], S[big] = c, sh
    s1 = (c - sh) / (2 * s[big])
    S1[big] = s1
    S2[big] = (sh / 4 - 1.5 * s1) / s[big]
    return C, S, S1, S2


class Problem2D:
    def __init__(self, sigma, lam, atoms, box=3.0, pad=7.0, nodes=72):
        """atoms: list of (a, (p1,p2), (b1,b2)); u* = sum g(y)(a + p.y), y=(x-b)/sigma."""
        self.sigma, self.lam, self.atoms, self.box = sigma, lam, atoms, box
        L = box + pad * sigma
        x, w = roots_legendre(nodes)
        self.x1, self.w1, self.n = L * x, L * w, nodes
        X, Y = np.meshgrid(L * x, L * x, indexing="ij")
        self.x = np.stack((X.ravel(), Y.ravel()))
        self.w = np.outer(L * w, L * w).ravel()
        self.u, self.du = self.target(self.x)
        self.unorm2 = float(self.w @ (self.u**2 + self.du[0]**2 + self.du[1]**2))
        self.Su = np.sinh(self.u)
        self.Cu1 = 2.0 * np.sinh(0.5 * self.u)**2

    def target(self, x):
        u = np.zeros(x.shape[1]); du = np.zeros_like(x)
        for a, p, b in self.atoms:
            y = (x - np.array(b)[:, None]) / self.sigma
            g = np.exp(-0.5 * (y[0]**2 + y[1]**2))
            F = a + p[0] * y[0] + p[1] * y[1]
            u += g * F
            du[0] += g * (p[0] - y[0] * F) / self.sigma
            du[1] += g * (p[1] - y[1] * F) / self.sigma
        return u, du

    def energy_parts(self, v, dv):
        d = v - self.u; dd = dv - self.du
        E = 0.5 * float(self.w @ (d * d + dd[0]**2 + dd[1]**2))
        r0 = d.copy()
        if self.lam:
            Nd, Fd = small_N(d), small_F(d)
            sh = np.sinh(0.5 * d)
            E += self.lam * float(self.w @ (self.Cu1 * 2.0 * sh * sh + Fd + self.Su * Nd))
            r0 += self.lam * (self.Su * 2.0 * sh * sh + self.Cu1 * np.sinh(d) + Nd)
        return E, r0, dd

    def rel_error(self, v, dv):
        d = v - self.u; dd = dv - self.du
        return math.sqrt(float(self.w @ (d * d + dd[0]**2 + dd[1]**2)) / self.unorm2)


# blocks are numpy vectors: singleton (b1,b2,w); pair (beta1,beta2,a,p1,p2,q11,q12,q22)
def is_pair(z):
    return len(z) == 8


def block_fields(z, x, sigma, jac=True):
    """V, grad V and (if jac) the columns dV/dz and their gradients."""
    y = (x - z[:2, None]) / sigma
    g = np.exp(-0.5 * (y[0]**2 + y[1]**2))
    if not is_pair(z):
        w = z[2]
        V = w * g
        dV = np.stack((-y[0], -y[1])) * V / sigma
        if not jac:
            return V, dV
        H = lambda k, l: w * g * (y[k] * y[l] - (k == l)) / sigma**2
        cols = [y[0] * V / sigma, y[1] * V / sigma, g]                     # d/db_k = -dV/dx_k ; d/dw
        colsd = [np.stack((-H(0, 0), -H(0, 1))), np.stack((-H(1, 0), -H(1, 1))), np.stack((-y[0], -y[1])) * g / sigma]
        return V, dV, np.array(cols), np.array(colsd)
    a, p, q = z[2], z[3:5], z[5:8]
    Q = np.array([[q[0], q[1]], [q[1], q[2]]])
    Qy = Q @ y
    s = np.maximum(y[0] * Qy[0] + y[1] * Qy[1], 0.0)
    C, S, S1, S2 = CS(s)
    C1, C2 = S / 2, S1 / 2
    py = p[0] * y[0] + p[1] * y[1]
    F = a * C + py * S
    A1 = a * C1 + py * S1                    # dF/ds
    A2 = a * C2 + py * S2                    # d2F/ds2
    Fk = [A1 * 2 * Qy[k] + p[k] * S for k in range(2)]
    V = g * F
    dV = np.stack([g * (Fk[k] - y[k] * F) for k in range(2)]) / sigma
    if not jac:
        return V, dV

    def grad_gh(h, hk):          # x-gradient of g*h given h and its y-gradient hk
        return np.stack([g * (hk[k] - y[k] * h) for k in range(2)]) / sigma

    Fkl = [[A2 * 4 * Qy[k] * Qy[l] + A1 * 2 * Q[k, l] + 2 * S1 * (p[l] * Qy[k] + p[k] * Qy[l]) for l in range(2)] for k in range(2)]
    hess = lambda k, l: g * (Fkl[k][l] - y[k] * Fk[l] - y[l] * Fk[k] + (y[k] * y[l] - (k == l)) * F) / sigma**2
    cols, colsd = [], []
    for k in range(2):                       # beta_k
        cols.append(-dV[k]); colsd.append(np.stack((-hess(k, 0), -hess(k, 1))))
    # a
    cols.append(g * C); colsd.append(grad_gh(C, [C1 * 2 * Qy[k] for k in range(2)]))
    for k in range(2):                       # p_k
        h = y[k] * S
        hk = [S1 * 2 * Qy[l] * y[k] + (k == l) * S for l in range(2)]
        cols.append(g * h); colsd.append(grad_gh(h, hk))
    for (k, l, mult) in ((0, 0, 1.0), (0, 1, 2.0), (1, 1, 1.0)):      # q11, q12, q22
        h = mult * A1 * y[k] * y[l]
        dA1 = [A2 * 2 * Qy[m] + p[m] * S1 for m in range(2)]
        hk = [mult * (dA1[m] * y[k] * y[l] + A1 * ((k == m) * y[l] + (l == m) * y[k])) for m in range(2)]
        cols.append(g * h); colsd.append(grad_gh(h, hk))
    return V, dV, np.array(cols), np.array(colsd)


def pair_centers(z, sigma):
    q = z[5:8]
    Q = np.array([[q[0], q[1]], [q[1], q[2]]])
    tau = q[0] + q[2]
    if tau <= 0:
        return np.stack((z[:2], z[:2]))
    val, vec = np.linalg.eigh(Q)
    e = vec[:, 1]
    d = math.sqrt(tau)
    return np.stack((z[:2] - sigma * d * e, z[:2] + sigma * d * e))


def merge_singletons(z1, z2, sigma):
    b1, b2, w1, w2 = z1[:2], z2[:2], z1[2], z2[2]
    beta = 0.5 * (b1 + b2)
    diff = b2 - b1
    dist = float(np.hypot(*diff))
    if dist == 0.0:
        return np.concatenate((beta, [w1 + w2, 0.0, 0.0, 0.0, 0.0, 0.0]))
    e = diff / dist
    d = dist / (2 * sigma)
    amp = math.exp(-d * d / 2)
    a = (w1 + w2) * amp
    c = d * (w2 - w1) * amp
    return np.concatenate((beta, [a], c * e, d * d * np.array([e[0] * e[0], e[0] * e[1], e[1] * e[1]])))


class Geometry2D:
    def __init__(self, box=3.0, spread=4.0, mbound=1e3, unit_b=0.5, unit_w=1.0, unit_p=1.0, unit_q=4.0):
        self.box, self.spread, self.mbound = box, spread, mbound
        self.unit_b, self.unit_w, self.unit_p, self.unit_q = unit_b, unit_w, unit_p, unit_q

    def units(self, z):
        if not is_pair(z):
            return np.array([self.unit_b, self.unit_b, self.unit_w])
        # q12 counts twice in the Frobenius norm
        return np.array([self.unit_b, self.unit_b, self.unit_w, self.unit_p, self.unit_p, self.unit_q, self.unit_q / math.sqrt(2), self.unit_q])

    def project(self, z):
        out = z.copy(); active = False
        out[:2] = np.clip(z[:2], -self.box, self.box); active |= bool(np.any(out[:2] != z[:2]))
        out[2] = min(max(z[2], -self.mbound), self.mbound); active |= out[2] != z[2]
        if is_pair(z):
            p, q, act = project_pq(z[3:5], z[5:8], self.unit_p / self.unit_q, self.spread)
            if np.hypot(*p) > self.mbound:
                raise FloatingPointError("dipole bound reached")
            out[3:5], out[5:8] = p, q; active |= act
        return out, active


def project_pq(b, q, omega, spread):
    """Nearest point to (b, S) on {(c e, t e e^T): |e|=1, 0<=t<=spread} for the distance
    |p-b|^2 + omega^2 ||Q-S||_F^2. Returns (p, (q11,q12,q22), spread bound active).

    For fixed t the best axis e is a top eigenvector of b b^T + 2 omega^2 t S and the best c is
    e.b; for fixed e the best t is e^T S e clipped to [0, spread]. Candidates for t are 0, the
    bound, the roots of the quartic stationarity equation, and the limits of the alternating
    updates started from the axes of b and of S. Distances are compared as sums of squares."""
    S = np.array([[q[0], q[1]], [q[1], q[2]]])
    B = np.outer(b, b)
    w2 = omega * omega

    def at(t):
        if t <= 0.0:
            return w2 * float(np.sum(S * S)), 0.0, None
        e = np.linalg.eigh(B + 2 * w2 * t * S)[1][:, 1]
        c = float(e @ b)
        r = b - c * e
        Dq = t * np.outer(e, e) - S
        return float(r @ r) + w2 * float(np.sum(Dq * Dq)), t, e

    def polish(t):
        for _ in range(4):
            if t <= 0.0:
                return 0.0
            e = np.linalg.eigh(B + 2 * w2 * t * S)[1][:, 1]
            t = min(max(float(e @ S @ e), 0.0), spread)
        return t

    trS = S[0, 0] + S[1, 1]
    # lambda_max(B + 2 w2 t S) = trace/2 + sqrt(D(t)), D = (h0 + h1 t)^2 + (k0 + k1 t)^2
    h0, h1 = 0.5 * (B[0, 0] - B[1, 1]), w2 * (S[0, 0] - S[1, 1])
    k0, k1 = B[0, 1], 2 * w2 * S[0, 1]
    D = np.array([h1 * h1 + k1 * k1, 2 * (h0 * h1 + k0 * k1), h0 * h0 + k0 * k0])
    dD = np.array([2 * D[0], D[1]])
    lin = np.array([2 * w2, -w2 * trS])
    poly = np.trim_zeros(np.atleast_1d(np.polysub(4 * np.polymul(np.polymul(lin, lin), D), np.polymul(dD, dD))), "f")
    cands = [0.0, spread]
    if len(poly) > 1 and np.all(np.isfinite(poly)):
        cands += [r.real for r in np.roots(poly) if abs(r.imag) <= 1e-6 * (1 + abs(r.real)) and 0 < r.real < spread]
    lamS, vecS = np.linalg.eigh(S)
    cands.append(min(max(float(lamS[1]), 0.0), spread))                 # exact for a feasible trial point
    nb = float(np.hypot(*b))
    if nb > 0:
        eb = b / nb
        cands.append(min(max(float(eb @ S @ eb), 0.0), spread))        # axis of the dipole
    best = at(0.0)
    for t in cands:
        cur = at(polish(t))
        if cur[0] < best[0]:
            best = cur
    _, t, e = best
    if e is None:
        return b.copy(), np.zeros(3), False
    return float(e @ b) * e, t * np.array([e[0] * e[0], e[0] * e[1], e[1] * e[1]]), t >= spread


class State2D:
    def __init__(self, prob, geom, blocks=None):
        self.prob, self.geom, self.blocks = prob, geom, [np.array(b, float) for b in (blocks or [])]

    def size(self):
        return sum(2 if is_pair(z) else 1 for z in self.blocks)

    def fields(self, jac=False):
        x, s = self.prob.x, self.prob.sigma
        v = np.zeros(x.shape[1]); dv = np.zeros_like(x); cols, colsd = [], []
        for z in self.blocks:
            out = block_fields(z, x, s, jac)
            v += out[0]; dv += out[1]
            if jac:
                cols.append(out[2]); colsd.append(out[3])
        if jac:
            return v, dv, np.concatenate(cols), np.concatenate(colsd)
        return v, dv

    def energy(self):
        v, dv = self.fields()
        return self.prob.energy_parts(v, dv)[0]

    def energy_grad(self):
        v, dv, cols, colsd = self.fields(True)
        E, r0, r1 = self.prob.energy_parts(v, dv)
        w = self.prob.w
        g = cols @ (w * r0) + colsd[:, 0, :] @ (w * r1[0]) + colsd[:, 1, :] @ (w * r1[1])
        return E, g, (v, dv, r0, r1)

    def zvec(self):
        return np.concatenate(self.blocks)

    def units(self):
        return np.concatenate([self.geom.units(z) for z in self.blocks])

    def from_z(self, zz):
        new, pos, active = [], 0, False
        for z in self.blocks:
            n = len(z)
            zb, act = self.geom.project(zz[pos:pos + n]); active |= act
            new.append(zb); pos += n
        return State2D(self.prob, self.geom, new), active

    def scan(self, rho):
        merges = []
        while True:
            best = None
            idx = [i for i, z in enumerate(self.blocks) if not is_pair(z)]
            for ii, i in enumerate(idx):
                for j in idx[ii + 1:]:
                    dist = float(np.hypot(*(self.blocks[i][:2] - self.blocks[j][:2])))
                    if dist > rho or (best is not None and dist >= best[0]):
                        continue
                    pair = merge_singletons(self.blocks[i], self.blocks[j], self.prob.sigma)
                    # The midpoint is in the box and the rank-one geometry holds by construction.
                    if (abs(pair[2]) > self.geom.mbound or np.hypot(*pair[3:5]) > self.geom.mbound
                            or pair[5] + pair[7] > self.geom.spread):
                        continue
                    best = (dist, i, j, pair)
            if best is None:
                return merges
            _, i, j, nb = best
            self.blocks = [z for k, z in enumerate(self.blocks) if k not in (i, j)] + [nb]
            merges.append((i, j))

    def maxcoef(self):
        """Largest block coefficient: |w| of a singleton, |a| and |p| of a pair."""
        return max((float(max(abs(z[2]), np.hypot(z[3], z[4]))) if is_pair(z) else abs(float(z[2])) for z in self.blocks), default=0.0)

    def maxweight(self):
        """Largest ordinary weight represented (inf for a closed pair)."""
        out = 0.0
        for z in self.blocks:
            if not is_pair(z):
                out = max(out, abs(float(z[2]))); continue
            t = z[5] + z[7]
            if t <= 0:
                return math.inf
            d = math.sqrt(t)
            c = math.hypot(z[3], z[4])
            out = max(out, (abs(z[2]) + c / d) / 2 * math.exp(t / 2))
        return out

    def eta_grid(self, r0, r1, t1, t2):
        """eta(b) = <r_v, tau_b G> for all b in the tensor grid t1 x t2 (uses the tensor quadrature)."""
        p = self.prob
        s, n = p.sigma, p.n
        R0 = (p.w * r0).reshape(n, n)
        R1x = (p.w * r1[0]).reshape(n, n)
        R1y = (p.w * r1[1]).reshape(n, n)
        y1 = (p.x1[None, :] - t1[:, None]) / s
        y2 = (p.x1[None, :] - t2[:, None]) / s
        A1, A2 = np.exp(-0.5 * y1 * y1), np.exp(-0.5 * y2 * y2)
        D1, D2 = -y1 * A1 / s, -y2 * A2 / s
        return A1 @ R0 @ A2.T + D1 @ R1x @ A2.T + A1 @ R1y @ D2.T

    def best_seed(self, r0, r1, n=65):
        """A maximizer of |eta| over the box: tensor grid followed by nested local grids."""
        box = self.geom.box
        t1 = t2 = np.linspace(-box, box, n)
        for _ in range(5):
            val = self.eta_grid(r0, r1, t1, t2)
            i, j = np.unravel_index(int(np.argmax(np.abs(val))), val.shape)
            b, e = np.array([t1[i], t2[j]]), float(val[i, j])
            h1 = t1[1] - t1[0]; h2 = t2[1] - t2[0]
            t1 = np.clip(np.linspace(b[0] - h1, b[0] + h1, 9), -box, box)
            t2 = np.clip(np.linspace(b[1] - h2, b[1] + h2, 9), -box, box)
        return b, e


def run2d(prob, geom, P, rho, pairs=True, max_steps=20000, tol=1e-9, alpha0=0.5, dec=0.1, shrink=0.5,
          varsigma=10.0, seed=True, init=None, trace_every=0):
    """Algorithm 3.1 in the plane with blocks of at most two centers.
    Each pass: (1) seed, (2) joint projected step with backtracking, (3) scan."""
    st = State2D(prob, geom, init)
    zero = np.zeros(prob.x.shape[1])
    info = dict(steps=0, evals=0, merges=[], seeds=[], status="max_steps", bound_hits=0, trace=[])

    def evaluate():
        if st.blocks:
            return st.energy_grad()
        E0, r0, r1 = prob.energy_parts(zero, np.zeros_like(prob.x))
        return E0, np.zeros(0), (zero, np.zeros_like(prob.x), r0, r1)

    if pairs:
        info["merges"] += [(0, *m) for m in st.scan(rho)]
    E, g, (v, dv, r0, r1) = evaluate()
    R = 0.0
    for it in range(max_steps):
        if seed and st.size() < P:
            bstar, eta = st.best_seed(r0, r1)
            if abs(eta) > varsigma * R:
                st.blocks.append(np.array([bstar[0], bstar[1], 0.0]))
                info["seeds"].append((it, bstar.tolist(), eta))
                E, g, (v, dv, r0, r1) = evaluate()
        if not st.blocks:
            info["status"] = "empty"
            break
        u = st.units(); z = st.zvec(); alpha = alpha0
        while True:
            trial, act = st.from_z(z - alpha * u * u * g)
            dz = (trial.zvec() - z) / u
            n2 = float(dz @ dz)
            Et = trial.energy(); info["evals"] += 1
            if E - Et >= dec / (2 * alpha) * n2:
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
        pass_merges = st.scan(rho) if pairs else []
        info["merges"] += [(it + 1, *m) for m in pass_merges]
        E, g, (v, dv, r0, r1) = evaluate()
        if trace_every and it % trace_every == 0:
            info["trace"].append((it + 1, prob.rel_error(v, dv), R, E, st.maxcoef(), st.maxweight()))
        if not pass_merges and R <= tol and not (seed and st.size() < P and abs(st.best_seed(r0, r1)[1]) > varsigma * R):
            info["status"] = "step"
            break
    info.update(E=E, error=prob.rel_error(v, dv), last_step=R, state=st, maxcoord=st.maxcoef(),
                eta_max=abs(st.best_seed(r0, r1)[1]))
    return info
