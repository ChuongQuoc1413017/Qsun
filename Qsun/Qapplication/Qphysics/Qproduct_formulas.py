# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Product formulas and exact time evolution, shared by the physics applications (H = sum_k H_k)
    S1(t) = prod_k exp(-i t H_k)                                        error O(t^2)
    S2(t) = S1(t/2) and the same product in the reverse order           error O(t^3)
    S4(t) = S2(p t)^2 S2((1 - 4p) t) S2(p t)^2, p = 1/(4 - 4^{1/3})     error O(t^5)
    product_formula        : the sequence (k, fraction of the time) of n_steps steps, equal neighbours merged
    multi_product_weights  : a_j with sum_j a_j S2(t/k_j)^{k_j} = exp(-i t H) + O(t^{2 m + 1}) for m step numbers k_j
                             (Richardson extrapolation: expectation values can be combined classically)
    evolve_exact           : exp(-i t H)|psi> with Taylor series on short intervals, needs only the product H|psi>
    expm                   : dense matrix exponential (scaling and squaring)

References: A. M. Childs et al., Phys. Rev. X 11, 011020 (2021) (Trotter error);
            G. H. Low, V. Kliuchnikov, N. Wiebe, arXiv:1907.11679 (2019) (well-conditioned multi-product formulas)
"""
import numpy as np

def product_formula(n_terms, n_steps=1, order=2):
    """list of (term, fraction of the total time); order 1, 2 or 4"""
    if n_steps < 1 or int(n_steps) != n_steps:
        raise ValueError("n_steps must be a positive integer")
    if order not in (1, 2, 4):
        raise ValueError("the order must be 1, 2 or 4")
    p = 1/(4 - 4**(1/3))
    pieces = [1.0] if order < 4 else [p, p, 1 - 4*p, p, p]
    sequence = []
    for _ in range(int(n_steps)):
        for x in pieces:
            x = x/n_steps
            step = [(k, x) for k in range(n_terms)]
            if order > 1:
                step = [(k, x/2) for k in range(n_terms)]
                step = step + step[::-1]
            for k, y in step:
                if sequence and sequence[-1][0] == k:
                    sequence[-1] = (k, sequence[-1][1] + y)
                else:
                    sequence.append((k, y))
    return sequence

def multi_product_weights(steps):
    """weights a_j of the step numbers k_j, for the symmetric formula S2: sum a_j = 1 and sum a_j k_j^{-2i} = 0"""
    k = np.asarray(steps, dtype=float)
    if len(set(steps)) != len(k) or np.any(k < 1):
        raise ValueError("the step numbers must be different positive integers")
    return np.array([np.prod([x**2/(x**2 - y**2) for y in k if y != x]) for x in k])

def evolve_exact(apply, psi, t, norm, tol=1e-14):
    """exp(-i t H)|psi>; apply: function v -> H v, norm: an upper bound of ||H||; about 20 products per unit of norm*t"""
    psi = np.asarray(psi, dtype=complex)
    pieces = max(1, int(np.ceil(abs(t)*norm)))
    for _ in range(pieces):
        term, k, limit = psi, 0, 1e6*np.max(np.abs(psi))
        while True:
            k += 1
            term = apply(term)*(-1j*t/(pieces*k))
            psi = psi + term
            size = np.max(np.abs(term))
            if size <= tol*max(np.max(np.abs(psi)), 1e-300) and np.isfinite(size):
                break
            if k > 200 or not size <= limit:
                raise ValueError("no convergence: `norm` must be an upper bound of the norm of H")
    return psi

def expm(A):
    """matrix exponential by scaling and squaring of a Taylor series; A: one matrix or a batch (last two axes)"""
    A = np.asarray(A)
    size = np.max(np.sum(np.abs(A), axis=-2)) if A.size else 0.0
    s = max(0, int(np.ceil(np.log2(max(size, 1e-300)))) + 1)
    B = A/2**s
    term = np.broadcast_to(np.eye(A.shape[-1], dtype=np.result_type(A, float)), A.shape).copy()
    out = term.copy()
    for k in range(1, 20):
        term = term @ B/k
        out = out + term
    for _ in range(s):
        out = out @ out
    return out
