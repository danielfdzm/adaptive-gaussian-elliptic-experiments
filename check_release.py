"""Recompute the four-center splitting table with mpmath (tested with 1.3).

Run python3 check_release.py. All fits use whole-line H1 inner products.
The two-site optimizations find local stationary fits near the predicted
gap for each prescribed multiplicity. They do not search all four-site fits.
"""

from functools import lru_cache

import mpmath as mp


# B(a,k) is the kth center derivative of exp(-(x-a)^2/2).
# K^(k)(d) = sqrt(pi) exp(-d^2/4) times a polynomial in ascending powers.
def kernel_polynomials(max_order):
    polys = [[mp.mpf("1.5"), mp.mpf("0"), mp.mpf("-0.25")]]
    for _ in range(max_order):
        coeff = polys[-1]
        deriv = [mp.mpf("0")] * (len(coeff) + 1)
        for j, c in enumerate(coeff):
            if j:
                deriv[j - 1] += j * c
            deriv[j + 1] -= c / 2
        polys.append(deriv)
    return [list(reversed(p)) for p in polys]


def inner_products(polys):
    @lru_cache(maxsize=1024)
    def derivative(d, k):
        return mp.sqrt(mp.pi) * mp.exp(-d * d / 4) * mp.polyval(polys[k], d)

    def inner(a, k, b, j):
        return (-1)**j * derivative(a - b, k + j)

    return inner


def gram(basis, inner):
    return mp.matrix([[inner(a, k, b, j) for b, j in basis] for a, k in basis])


def orthogonal_remainder(order, gram_zero):
    # B(0,order)/G is monic and differs from x^order by lower powers.
    coeff = mp.matrix(7, 1)
    coeff[order] = 1
    proj = mp.lu_solve(gram_zero[:order, :order], gram_zero[:order, order])
    for j in range(order):
        coeff[j] = -proj[j]
    return coeff


def fit(m_left, eps, target, target_norm_sq, inner):
    m_right = 4 - m_left
    gap0 = mp.sqrt(8 * eps / 3)

    @lru_cache(maxsize=256)
    def target_dot(a, k):
        return mp.fsum(t * inner(a, k, 0, j) for j, t in enumerate(target))

    def evaluate(mean, ratio, gradient):
        gap = ratio * gap0
        left, right = mean - m_right * gap / 4, mean + m_left * gap / 4
        basis = [(left, j) for j in range(m_left)]
        basis.extend((right, j) for j in range(m_right))
        rhs = mp.matrix([target_dot(a, k) for a, k in basis])
        weights = mp.lu_solve(gram(basis, inner), rhs)
        if not gradient:
            return target_norm_sq - mp.fdot(weights, rhs)

        # The coefficient normal equations remove d(weights)/d(site)
        # from the first derivative of the minimized squared error.
        slopes = []
        for i, (a, k) in enumerate(basis):
            residual = mp.fsum(weights[n] * inner(a, k + 1, b, j)
                               for n, (b, j) in enumerate(basis)) - target_dot(a, k + 1)
            slopes.append(2 * weights[i] * residual)
        dl, dr = mp.fsum(slopes[:m_left]), mp.fsum(slopes[m_left:])
        return dl + dr, gap0 * (-m_right * dl + m_left * dr) / 4

    def slopes(mean, ratio):
        return evaluate(mean, ratio, True)

    mean, ratio = mp.findroot(slopes, (0, 1), tol=mp.mpf("1e-37"))
    hessian = mp.jacobian(slopes, (mean, ratio))
    if ratio <= 0 or hessian[0, 0] <= 0 or mp.det(hessian) <= 0:
        raise ArithmeticError("The stationary fit is not a local minimum with positive gap.")
    return ratio, 1000 * evaluate(mean, ratio, False) / eps**2


def four_center_problem():
    """Build the single-site perturbation and its local four-center fits."""
    inner = inner_products(kernel_polynomials(12))
    origin = [(0, k) for k in range(7)]
    gram_zero = gram(origin, inner)
    base = mp.matrix([0, 3, 0, 1, 0, 0, 0])  # x^3 G = B(0,3) + 3 B(0,1)
    phi = orthogonal_remainder(5, gram_zero) / 20
    psi = orthogonal_remainder(6, gram_zero) / 120
    perturbation = phi + psi
    closed = 1000 * mp.fdot(perturbation, gram_zero * perturbation)
    opened = 1000 * mp.fdot(psi, gram_zero * psi)

    def fit_at(epsilon, m_left):
        target = base + epsilon * perturbation
        target_norm_sq = mp.fdot(target, gram_zero * target)
        return fit(m_left, epsilon, target, target_norm_sq, inner)

    return closed, opened, fit_at


def main():
    mp.mp.dps = 85
    closed, opened, fit_at = four_center_problem()
    print(f"Scaled closed error {float(closed):.4f}; limiting open error {float(opened):.4f}")
    print("epsilon    right gap ratio    single right    two doubles    single left")
    expected = [
        ("1.00344", "7.2425", "8.1043", "9.0040"),
        ("1.00117", "7.8272", "8.1043", "8.3851"),
        ("1.00038", "8.0162", "8.1043", "8.1927"),
    ]
    for power, reference in enumerate(expected, 2):
        eps = mp.mpf(10)**-power
        fits = [fit_at(eps, m_left) for m_left in (3, 2, 1)]
        values = (f"{float(fits[0][0]):.5f}", *(f"{float(e):.4f}" for _, e in fits))
        print(f"1e-{power}       " + "        ".join(values))
        if values != reference:
            raise ArithmeticError(f"Rounded values differ from the printed row {reference}.")


if __name__ == "__main__":
    main()
