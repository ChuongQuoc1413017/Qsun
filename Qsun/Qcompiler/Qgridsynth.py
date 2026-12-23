# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Clifford+T approximation of RZ(theta) with about 3 log2(1/epsilon) T gates (algorithm of Ross and Selinger)
    exact matrices over Clifford+T: U = [[u, -t^*], [t, u^*]]/sqrt(2)^k with u, t in Z[w], w = exp(i pi/4)
    1. ||RZ(theta) - U|| <= epsilon if u/sqrt(2)^k lies in a thin slice of the unit disk; its conjugate u' (sqrt(2) ->
       -sqrt(2)) must lie in the unit disk too. (u, u') is a point of a lattice of dimension 4: the points of the slice are
       found by lattice reduction (LLL) and enumeration, for k = 0, 1, 2, ...
       (Ross and Selinger use grid operators for this step; the solutions are the same)
    2. t^* t = 2^k - u^* u is a norm equation over Z[sqrt(2)], solved by factoring an integer; a candidate whose integer
       is hard to factor is skipped
    3. exact synthesis: the 3 x 3 rotation matrix of U has entries in Z[sqrt(2)]/sqrt(2)^m where m is the number of T gates;
       the syllables T, HT, SHT that lower m are removed one by one (Matsumoto and Amano normal form)
    all the numbers are Python integers, with decimal arithmetic for the geometry: no loss of precision

References: N. J. Ross and P. Selinger, Quantum Inf. Comput. 16, 901 (2016) (algorithm); V. Kliuchnikov, D. Maslov, M. Mosca,
            Quantum Inf. Comput. 13, 607 (2013) (exact synthesis); K. Matsumoto and K. Amano, arXiv:0806.3834 (2008)
"""
from decimal import Decimal, localcontext
from itertools import islice
from math import gcd, isqrt
import numpy as np

"""
Z[sqrt(2)]: (a, b) = a + b sqrt(2);  Z[w]: (a, b, c, d) = a + b w + c w^2 + d w^3, w^4 = -1
"""
def _mul2(x, y):
    return x[0]*y[0] + 2*x[1]*y[1], x[0]*y[1] + x[1]*y[0]

def _norm2(x):
    return x[0]*x[0] - 2*x[1]*x[1]

def _div2(x, y):
    """x/y in Z[sqrt(2)], or None"""
    n = _norm2(y)
    a, b = _mul2(x, (y[0], -y[1]))
    return (a//n, b//n) if a % n == 0 and b % n == 0 else None

def _mulw(x, y):
    out = [0]*4
    for i, a in enumerate(x):
        for j, b in enumerate(y):
            if i + j < 4:
                out[i + j] += a*b
            else:
                out[i + j - 4] -= a*b
    return tuple(out)

def _conj(x):
    return x[0], -x[3], -x[2], -x[1]

def _absolute(x):
    """x^* x as an element of Z[sqrt(2)]"""
    a, b, c, d = x
    return a*a + b*b + c*c + d*d, a*b + b*c + c*d - a*d

def _from2(x):
    return x[0], x[1], 0, -x[1]                              # sqrt(2) = w - w^3

def _round_div(a, b):
    return (2*a + b)//(2*b) if b > 0 else (-2*a - b)//(-2*b)

def _divide(x, y):
    """quotient of the Euclidean division in Z[w]"""
    p, q = _absolute(y)
    n = p*p - 2*q*q                                          # y^* y = p + q sqrt(2), norm n > 0
    numerator = _mulw(_mulw(x, _conj(y)), _from2((p, -q)))
    return tuple(_round_div(v, n) for v in numerator)

def _gcdw(x, y):
    while any(y):
        q = _mulw(_divide(x, y), y)
        x, y = y, tuple(a - b for a, b in zip(x, q))
    return x

"""
norm equation
"""
def _is_prime(n):
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
    for p in small:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d//2, s + 1
    for a in small:                                          # deterministic below 3.3e24, error < 4^-13 above
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x*x % n
            if x == n - 1:
                break
        else:
            return False
    return True

def _factor(n, effort=2000):
    """{prime: exponent} or None when the integer is hard to factor (trial division, then Pollard's rho)"""
    out = {}
    for p in [2] + list(range(3, 200, 2)):
        while n % p == 0:
            out[p] = out.get(p, 0) + 1
            n //= p
    todo = [n] if n > 1 else []
    while todo:
        m = todo.pop()
        if _is_prime(m):
            out[m] = out.get(m, 0) + 1
            continue
        r = isqrt(m)
        if r*r == m:
            todo += [r, r]
            continue
        x = y = 2
        for _ in range(effort):
            x = (x*x + 1) % m
            y = (y*y + 1) % m
            y = (y*y + 1) % m
            d = gcd(x - y, m)
            if d != 1:
                break
        if d in (1, m):
            return None
        todo += [d, m//d]
    return out

def _sqrt_mod(a, p):
    """square root of a modulo a prime p (Tonelli-Shanks), or None"""
    a %= p
    if p == 2 or a == 0:
        return a
    if pow(a, (p - 1)//2, p) != 1:
        return None
    q, s = p - 1, 0
    while q % 2 == 0:
        q, s = q//2, s + 1
    z = 2
    while pow(z, (p - 1)//2, p) != p - 1:
        z += 1
    m, c, t, r = s, pow(z, q, p), pow(a, q, p), pow(a, (q + 1)//2, p)
    while t != 1:
        i, v = 0, t
        while v != 1:
            v, i = v*v % p, i + 1
        b = pow(c, 1 << (m - i - 1), p)
        m, c = i, b*b % p
        t, r = t*c % p, r*b % p
    return r

def _solve_norm(xi):
    """t in Z[w] with t^* t = xi (xi and its conjugate must be >= 0), or None"""
    if xi == (0, 0):
        return (0, 0, 0, 0)
    n = _norm2(xi)
    if n <= 0 or xi[0] <= 0:
        return None
    factors = _factor(n)
    if factors is None:
        return None
    t = (1, 0, 0, 0)
    for p in factors:
        if p == 2:
            parts = [((0, 1), (1, 1, 0, 0))]                 # (1 + w)^*(1 + w) = sqrt(2) (1 + sqrt(2))
        elif p % 8 in (3, 5):
            h = _sqrt_mod(-1 if p % 8 == 5 else -2, p)
            other = (h, 0, 1, 0) if p % 8 == 5 else (h, 1, 0, 1)                           # h + i, h + i sqrt(2)
            parts = [((p, 0), _gcdw((p, 0, 0, 0), other))]
        else:                                                # p = eta eta' in Z[sqrt(2)]
            r = _sqrt_mod(2, p)
            eta = _gcd2((p, 0), (r, 1))
            parts = []
            for e in (eta, (eta[0], -eta[1])):
                s = None if p % 8 == 7 else _gcdw(_from2(e), (_sqrt_mod(-1, p), 0, 1, 0))
                parts.append((e, s))
        for prime, solution in parts:
            exponent = 0
            while (q := _div2(xi, prime)) is not None:
                xi, exponent = q, exponent + 1
            for _ in range(exponent//2):
                t = _mulw(t, _from2(prime))
            if exponent % 2:
                if solution is None:
                    return None
                t = _mulw(t, solution)
    return t

def _gcd2(x, y):
    while y != (0, 0):
        n = _norm2(y)
        a, b = _mul2(x, (y[0], -y[1]))
        q = _mul2((_round_div(a, n), _round_div(b, n)), y)
        x, y = y, (x[0] - q[0], x[1] - q[1])
    return x

def _unit_fix(t, xi):
    """t times a power of 1 + sqrt(2) such that t^* t = xi, or None"""
    ratio = _div2(xi, _absolute(t)) if any(t) else None
    if ratio is None:
        return t if xi == (0, 0) else None
    while ratio != (1, 0):                                   # ratio = (1 + sqrt(2))^(2 m)
        if abs(_norm2(ratio)) != 1 or ratio[0] <= 0:
            return None
        step = (1, 1) if ratio[1] > 0 else (-1, 1)
        inverse = (3, -2) if ratio[1] > 0 else (3, 2)
        t, ratio = _mulw(t, _from2(step)), _mul2(ratio, inverse)
    return t

"""
points of Z[w]/sqrt(2)^k in the slice
"""
def _lll(B):
    """LLL reduction of the rows (Decimal vectors); returns the reduced rows and the integer transformation"""
    n = len(B)
    B, T = [list(b) for b in B], [[int(i == j) for j in range(n)] for i in range(n)]
    dot = lambda a, b: sum(x*y for x, y in zip(a, b))
    def gram():
        Q, mu, norms = [], [[Decimal(0)]*n for _ in range(n)], []
        for i in range(n):
            q = list(B[i])
            for j in range(i):
                mu[i][j] = dot(B[i], Q[j])/norms[j]
                q = [a - mu[i][j]*b for a, b in zip(q, Q[j])]
            Q.append(q)
            norms.append(dot(q, q))
        return mu, norms
    mu, norms = gram()
    k = 1
    while k < n:
        for j in range(k - 1, -1, -1):
            r = int(mu[k][j].to_integral_value())
            if r:
                B[k] = [a - r*b for a, b in zip(B[k], B[j])]
                T[k] = [a - r*b for a, b in zip(T[k], T[j])]
                for i in range(j):
                    mu[k][i] -= r*mu[j][i]
                mu[k][j] -= r
        if norms[k] >= (Decimal('0.75') - mu[k][k - 1]**2)*norms[k - 1]:
            k += 1
        else:
            B[k], B[k - 1], T[k], T[k - 1] = B[k - 1], B[k], T[k - 1], T[k]
            mu, norms = gram()
            k = max(k - 1, 1)
    return B, T

def _closest_points(B, target, radius2):
    """integer vectors z with |z B - target|^2 <= radius2 (Fincke-Pohst enumeration on reduced rows), generated from the
    center of every interval outwards"""
    n = len(B)
    R = np.array([[float(v) for v in b] for b in B])
    Q, L = np.linalg.qr(R.T)                                 # R^T = Q L, L upper triangular
    y = Q.T @ np.array([float(v) for v in target])
    def visit(i, z, left):
        if i < 0:
            yield tuple(z)
            return
        c = (y[i] - sum(L[i, j]*z[j] for j in range(i + 1, n)))/L[i, i]
        width = np.sqrt(max(left, 0))/abs(L[i, i])
        first = int(round(c))
        for step in range(int(width) + 2):
            for v in ((first,) if step == 0 else (first + step, first - step)):
                if abs(v - c) <= width:
                    z[i] = v
                    yield from visit(i - 1, z, left - (L[i, i]*(v - c))**2)
        z[i] = 0
    return visit(n - 1, [0]*n, radius2)

def _candidates(cos, sin, epsilon, k, T, wanted=40, visited=4000):
    """u in Z[w] with u/sqrt(2)^k in the slice around cos + i sin, closest first, and the lattice transformation"""
    r = Decimal(2).sqrt()/2
    scale = Decimal(2).sqrt()**k
    hx, hy = epsilon**2/4, epsilon                           # half widths of the slice (radial, tangential)
    rows = []
    for j in range(4):                                       # w^j and its conjugate (w -> -w ... sqrt(2) -> -sqrt(2))
        x, y = ((1, 0), (r, r), (0, 1), (-r, r))[j]
        x2, y2 = ((1, 0), (-r, -r), (0, 1), (r, -r))[j]
        x, y, x2, y2 = (Decimal(v) for v in (x, y, x2, y2))
        rows.append([(x*cos + y*sin)/hx/scale, (y*cos - x*sin)/hy/scale, x2/scale, y2/scale])
    combine = lambda T: [[sum(t*row[c] for t, row in zip(line, rows)) for c in range(4)] for line in T]
    B, step = _lll(combine(T))
    T = [[sum(a*b for a, b in zip(line, column)) for column in zip(*T)] for line in step]
    # the center is moved to the origin with exact arithmetic (its first coordinate is of order 1/epsilon^2)
    center = [(1 - hx)/hx, Decimal(0), Decimal(0), Decimal(0)]
    base = _babai(B, center)
    rest = [c - sum(z*b[i] for z, b in zip(base, B)) for i, c in enumerate(center)]
    found = []
    for z in islice(_closest_points(B, rest, 3.0001), visited):
        z = [a + b for a, b in zip(z, base)]
        u = tuple(sum(a*t[c] for a, t in zip(z, T)) for c in range(4))
        x = sum(v*row[0] for v, row in zip(u, rows))*hx
        p, q = _absolute(u)
        if x >= 1 - epsilon**2/2 and _positive((2**k - p, -q)) and _positive((2**k - p, q)):
            found.append((x, u))
            if len(found) == wanted:
                break
    return [u for _, u in sorted(found, reverse=True)], T

def _positive(x):
    """x[0] + x[1] sqrt(2) >= 0, exactly"""
    a, b = x
    if a >= 0 and b >= 0:
        return True
    if a < 0 and b < 0:
        return False
    return a*a >= 2*b*b if a >= 0 else 2*b*b >= a*a

def _babai(B, target):
    """integer combination of the rows close to the target (nearest plane)"""
    n, Q = len(B), []
    dot = lambda a, b: sum(x*y for x, y in zip(a, b))
    for b in B:
        q = list(b)
        for p in Q:
            m = dot(b, p)/dot(p, p)
            q = [x - m*y for x, y in zip(q, p)]
        Q.append(q)
    z, rest = [0]*n, list(target)
    for i in range(n - 1, -1, -1):
        z[i] = int((dot(rest, Q[i])/dot(Q[i], Q[i])).to_integral_value())
        rest = [x - z[i]*y for x, y in zip(rest, B[i])]
    return z

"""
exact synthesis
"""
def _rotation(u, t, k):
    """3 x 3 rotation matrix of [[u, -t^*], [t, u^*]]/sqrt(2)^k with entries in Z[sqrt(2)], and the exponent of
    its denominator sqrt(2)^m"""
    product = lambda A, B: [[tuple(x + y for x, y in zip(_mulw(A[i][0], B[0][j]), _mulw(A[i][1], B[1][j])))
                             for j in range(2)] for i in range(2)]
    minus = lambda x: tuple(-v for v in x)
    zero, one, i = (0, 0, 0, 0), (1, 0, 0, 0), (0, 0, 1, 0)
    V, W = [[u, minus(_conj(t))], [t, _conj(u)]], [[_conj(u), _conj(t)], [minus(t), u]]             # W = V^dagger
    paulis = [[[zero, one], [one, zero]], [[zero, minus(i)], [i, zero]], [[one, zero], [zero, minus(one)]]]
    images = [product(product(V, P), W) for P in paulis]     # R_ab = tr(P_a V P_b V^dagger)/2
    M = [[None]*3 for _ in range(3)]
    for a in range(3):
        for b in range(3):
            A = product(paulis[a], images[b])
            trace = [x + y for x, y in zip(A[0][0], A[1][1])]
            M[a][b] = (trace[0], trace[1])
    return _reduce(M, 2*k + 2)

def _reduce(M, m):
    """divide the matrix by sqrt(2) as often as possible"""
    while m > 0 and all(x[0] % 2 == 0 for row in M for x in row):
        M, m = [[(x[1], x[0]//2) for x in row] for row in M], m - 1
    return M, m

def _apply_inverse(name, M, m):
    """rotation matrix of g^{-1} V for g = 'T', 'H' or 'S'"""
    x, y, z = M
    neg = lambda row: [(-a, -b) for a, b in row]
    plus = lambda p, q: [(a + c, b + d) for (a, b), (c, d) in zip(p, q)]
    if name == 'H':
        return [z, neg(y), x], m
    if name == 'S':                                          # rotation by -pi/2 around Z
        return [y, neg(x), z], m
    root = [_mul2(v, (0, 1)) for v in z]
    return _reduce([plus(x, y), plus(y, neg(x)), root], m + 1)

def exact_synthesis(u, t, k):
    """Clifford+T word (first gate first) of [[u, -t^*], [t, u^*]]/sqrt(2)^k up to a global phase, with the minimum number
    of T gates; u, t: 4 integers (a + b w + c w^2 + d w^3)"""
    p, q = _absolute(u), _absolute(t)
    if (p[0] + q[0], p[1] + q[1]) != (2**k, 0):
        raise ValueError("u^* u + t^* t must be 2^k")
    return _normal_form(*_rotation(u, t, k))

def _normal_form(M, m):
    """word of a rotation matrix with entries in Z[sqrt(2)]/sqrt(2)^m"""
    from Qsun.Qcompiler.Qapproximate import _clifford_list, _product
    word = []                                                # matrix product, leftmost factor first
    while m > 0:
        for syllable in ('T', 'HT', 'SHT'):
            new = (M, m)
            for g in syllable:
                new = _apply_inverse(g, *new)
            if new[1] < m:
                word += list(syllable)
                M, m = new
                break
        else:
            raise ArithmeticError("the matrix is not in the Clifford+T group")
    paulis = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    target = np.array([[x[0] for x in row] for row in M])
    for c in _clifford_list():
        V = _product(c)
        R = np.array([[np.trace(a @ V @ b @ V.conj().T).real/2 for b in paulis] for a in paulis])
        if np.array_equal(np.rint(R), target):
            return [list(g) for g in c] + [[g] for g in reversed(word)]
    raise ArithmeticError("the remainder is not a Clifford gate")

def _slice_word(theta, epsilon, max_k):
    """word for a product of determinant 1 (up to a power of i), or None"""
    with localcontext() as context:
        context.prec = 60 + 4*max(int(-np.log10(epsilon)), 0)
        eps = min(Decimal(float(epsilon)), Decimal(1))
        cos, sin = _cos_sin(-Decimal(float(theta))/2)
        T = [[int(i == j) for j in range(4)] for i in range(4)]
        for k in range(max_k):
            candidates, T = _candidates(cos, sin, eps, k, T)
            for u in candidates:
                p, q = _absolute(u)
                xi = (2**k - p, -q)
                t = _solve_norm(xi)
                t = None if t is None else _unit_fix(t, xi)
                if t is not None and _absolute(t) == xi:
                    return exact_synthesis(u, t, k)
    return None

def approximate_rz(theta, epsilon=1e-3):
    """Clifford+T word (first gate first) with min_phi ||RZ(theta) - e^{i phi} V|| <= epsilon, about 3 log2(1/epsilon) T
    the products with an even and an odd number of T gates are two different families: RZ(theta) and RZ(theta - pi/4) T
    are both approximated, and the word with fewer T gates is kept"""
    if not 1e-14 <= epsilon:
        raise ValueError("epsilon must be at least 1e-14")
    if abs(theta) > 4*np.pi:                                 # Updated on Wednesday Dec 23, 2026: the series fails above 1e5
        theta = 2*np.arctan2(np.sin(theta/2), np.cos(theta/2))
    max_k = int(1.5*np.log2(1/min(epsilon, 1))) + 20
    words = []
    for shift in (0, 1):
        word = _slice_word(float(theta) - shift*np.pi/4, epsilon*(1 - 1e-9), max_k)
        if word is not None:
            words.append([['T']]*shift + word)
    if not words:
        raise ValueError(f"no approximation with fewer than {2*max_k} T gates")
    count = lambda w: sum(g[0] == 'T' for g in w)
    if len(words) == 2 and count(words[1]) - 1 < count(words[0]):       # T and the word can merge: exact count
        merged = _renormalize(words[1])
        words[1] = merged if count(merged) <= count(words[1]) else words[1]
    return min(words, key=count)

def _renormalize(word):
    """the same product in normal form (minimum number of T gates)"""
    one, zero = (1, 0, 0, 0), (0, 0, 0, 0)
    M, m = _reduce(*_rotation(one, zero, 0))
    for g in word:                                           # g V = (g^{-1})^{-1} V
        inverse = {'T': 'T'*7, 'H': 'H', 'S': 'SSS', 'X': 'HSSH', 'Z': 'SS', 'Y': 'SSHSSH', 'XS': 'HSSSH',
                   'P': 'S', 'RX': 'HSH'}[g[0]]              # P and RX only appear with the angle -pi/2
        for c in inverse:
            M, m = _apply_inverse(c, M, m)
    return _normal_form(M, m)

def _cos_sin(x):
    """cosine and sine of a Decimal (Taylor series after halving the angle)"""
    halvings = 12
    x = x/2**halvings
    c = s = Decimal(0)
    term, n = Decimal(1), 0
    while abs(term) > Decimal(10)**(-60) and n < 60 or n < 10:
        if n % 2 == 0:
            c += term if n % 4 == 0 else -term
        else:
            s += term if n % 4 == 1 else -term
        n += 1
        term = term*x/n
    for _ in range(halvings):
        c, s = c*c - s*s, 2*c*s
    r = (c*c + s*s).sqrt()
    return c/r, s/r
