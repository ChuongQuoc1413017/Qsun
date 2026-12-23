# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Dissipative equations by a Linear Combination of Hamiltonian Simulations (LCHS)
    du/dt = -(L + i H) u,  L >= 0 (Hermitian parts of the generator):  the evolution is not unitary, but
        exp(-(L + i H) T) = int g(k) exp(-i (k L + H) T) dk,   g(k) = f(k)/(1 - i k)
        f(k) = exp(-(1 + i k)^beta)/(2 pi exp(-2^beta)),  0 < beta < 1      (decays almost exponentially)
    trapezoidal rule k_j = -K + j h, 2^m points: a register of m qubits holds sum_j sqrt(|c_j|)|j>, c_j = h g(k_j); it controls
    the evolution, and the result is right when the register is measured in |0> again:
        success probability = (||u(T)||/(||c||_1 ||u(0)||))^2
    k_j is a sum over the bits of j, so exp(-i k_j L t) = exp(i K L t) prod_b exp(-i 2^b h L t)^{j_b}:
        m + 1 rotations per term of L
    K makes the tail of g smaller than epsilon; h = 2 pi/(T ||L|| + x0) keeps the periodic images of the rule below epsilon
    When L has a negative eigenvalue, L + shift is used and the result is multiplied by exp(shift T) (smaller probability)

References: D. An, J.-P. Liu, L. Lin, Phys. Rev. Lett. 131, 150603 (2023) (LCHS);
            D. An, A. M. Childs, L. Lin, Commun. Math. Phys. 407, 19 (2026), arXiv:2312.03916 (the kernel used here)
"""
import numpy as np
from Qsun.Qwave import Wavefunction
from Qsun.Qgates import Diagonal
from Qsun.Qencodes import load_vector
from Qsun.Qapplication.Qphysics.Qproduct_formulas import product_formula
from Qsun.Qapplication.Qphysics.Qpde.Qwave_equations import start_circuit, unload

def lchs_kernel(k, beta=0.7):
    """g(k) = f(k)/(1 - i k)"""
    z = 1 + 1j*np.asarray(k, dtype=float)
    return np.exp(-z**beta)/(2*np.pi*np.exp(-2.0**beta)*(1 - 1j*np.asarray(k, dtype=float)))

def lchs_nodes(norm, epsilon=1e-3, beta=0.7):
    """(k_0, h, weights c_j) with 2^m nodes for ||L|| T <= norm; |sum_j c_j exp(-i k_j x) - exp(-x)| < epsilon on [0, norm]"""
    if not 0 < epsilon < 1 or not 0 < beta < 1 or norm < 0:
        raise ValueError("0 < epsilon < 1, 0 < beta < 1 and norm >= 0 are needed")
    fine = np.arange(0, 4000, 0.01)
    values = np.abs(lchs_kernel(fine, beta))
    tail = 2*np.cumsum(values[::-1])[::-1]*0.01
    if tail[0] < 1 or tail[-1000] > epsilon/10:
        raise ValueError("the kernel decays too slowly for this beta and this epsilon")
    K = float(fine[np.argmax(tail < epsilon/3)])
    x = np.linspace(0, norm, 201)
    x0 = 4.0
    while True:                                              # smallest register with the wanted error
        m = max(1, int(np.ceil(np.log2(2*K*(norm + x0)/(2*np.pi) + 1))))
        h = 2*K/(2**m - 1)
        nodes = -K + h*np.arange(2**m)
        c = h*lchs_kernel(nodes, beta)
        if np.max(np.abs(np.exp(-1j*np.outer(x, nodes)) @ c - np.exp(-x))) < epsilon:
            return -K, h, c
        if x0 > 1e4:
            raise ValueError("no quadrature found")
        x0 *= 1.5

class LCHS:
    def __init__(self, L, H=None, epsilon=1e-3, beta=0.7, shift=None):
        """L, H: Hermitian matrices, or TransitionHamiltonian objects (needed by the circuit); H=None: zero
        shift: added to L; default 0 if L >= 0, otherwise minus its smallest eigenvalue"""
        self.L, self.H = L, H
        self.epsilon, self.beta = epsilon, beta
        dense = lambda A: A.matrix() if hasattr(A, 'matrix') else np.asarray(A, dtype=complex)
        self.L_matrix = dense(L)
        self.H_matrix = np.zeros_like(self.L_matrix) if H is None else dense(H)
        for A in (self.L_matrix, self.H_matrix):
            if not np.allclose(A, A.conj().T, atol=1e-10*max(1.0, np.max(np.abs(A)))):
                raise ValueError("L and H must be Hermitian: use LCHS.from_generator(A) for du/dt = A u")
        w = np.linalg.eigvalsh(self.L_matrix)
        self.shift = float(max(-w[0], 0.0) if shift is None else shift)
        if abs(self.shift) < 1e-12*max(abs(w[-1]), 1e-300):   # a negative shift is used too (L > 0: larger probability)
            self.shift = 0.0
        if w[0] + self.shift < -1e-9*max(abs(w[-1]), 1.0):
            raise ValueError("L + shift has a negative eigenvalue")
        self.norm = float(max(w[-1] + self.shift, 0.0))

    @classmethod
    def from_generator(cls, A, **options):
        """du/dt = A u: L = -(A + A^dag)/2, H = i (A - A^dag)/2"""
        A = np.asarray(A, dtype=complex)
        return cls(-(A + A.conj().T)/2, 0.5j*(A - A.conj().T), **options)

    def _summary(self, u, u0, c, T):
        norms = np.sum(np.abs(c))*np.linalg.norm(u0)
        growth = np.exp(self.shift*T)
        return {'u': u*growth, 'success_probability': float((np.linalg.norm(u)/norms)**2),
                'qubits': int(np.ceil(np.log2(len(u0))) + np.log2(len(c))), 'nodes': len(c)}

    def solve(self, u0, T, n_steps=None, order=2, load=False):
        """dict: u(T), success_probability, qubits, nodes, circuit
        n_steps=None: the unitaries exp(-i (k L + H) T) are exact; otherwise a circuit with n_steps steps of a product formula"""
        u0 = np.asarray(u0, dtype=complex)
        if len(u0) != len(self.L_matrix):
            raise ValueError("u0 has the wrong size")
        if not np.any(u0):
            raise ValueError("the initial state is zero")
        if T < 0:
            raise ValueError("T must be >= 0")
        k0, h, c = lchs_nodes(self.norm*T, self.epsilon, self.beta)
        if n_steps is not None:
            return self._solve_circuit(u0, T, k0, h, c, n_steps, order, load)
        u = np.zeros(len(u0), dtype=complex)
        nodes, L = k0 + h*np.arange(len(c)), self.L_matrix + self.shift*np.eye(len(u0))
        block = max(1, 2**21//len(u0)**2)
        for i in range(0, len(c), block):
            w, V = np.linalg.eigh(nodes[i:i + block, None, None]*L + self.H_matrix)
            y = np.exp(-1j*w*T)*np.einsum('mji,j->mi', V.conj(), u0)
            u += np.einsum('m,mji,mi->j', c[i:i + block], V, y)
        out = self._summary(u, u0, c, T)
        out['circuit'] = None
        return out

    def _solve_circuit(self, u0, T, k0, h, c, n_steps, order, load):
        if not hasattr(self.L, 'rotate') or not (self.H is None or hasattr(self.H, 'rotate')):
            raise ValueError("the circuit needs L and H as TransitionHamiltonian objects")
        n, m = int(np.log2(len(u0))), int(np.log2(len(c)))
        zero = np.zeros(2**(n + m), dtype=complex)
        zero[:2**n], phase = u0/np.linalg.norm(u0), 1.0
        if load:
            zero[:2**n], phase = np.eye(2**n)[0], start_circuit(u0, True)[1]
        circuit = Wavefunction(None, zero)
        if load:
            load_vector(circuit, range(m, m + n), u0.real if np.all(u0.imag == 0) else u0)
        load_vector(circuit, range(m), np.sqrt(np.abs(c)))
        nodes = k0 + h*np.arange(2**m)
        Diagonal(circuit, np.repeat(np.exp(1j*(np.angle(c) - self.shift*T*nodes)), 2**n))
        terms = [(self.L, k) for k in range(len(self.L.terms))]
        terms += [] if self.H is None else [(self.H, k) for k in range(len(self.H.terms))]
        for j, x in product_formula(len(terms), n_steps, order):
            operator, k = terms[j]
            if operator is self.L:                           # exp(-i k_j L t): one rotation, and one per bit of j
                operator.rotate(circuit, k, k0*x*T, m)
                for b in range(m):
                    operator.rotate(circuit, k, h*2**(m - 1 - b)*x*T, m, [b])
            else:
                operator.rotate(circuit, k, x*T, m)
        unload(circuit, range(m), np.sqrt(np.abs(c)))
        u = np.array(circuit.amplitude[:2**n])*phase*np.sum(np.abs(c))*np.linalg.norm(u0)
        out = self._summary(u, u0, c, T)
        out['circuit'] = circuit
        return out
