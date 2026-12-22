# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Hamiltonians of finite-difference equations, as sums of transitions between two bitstrings
    H = sum_k (g_k |a_k><b_k| + h.c.) on some qubits (identity on the others); a diagonal term is g_k |a_k><a_k|, g_k real
    The shift S = sum_i |i - 1><i| of a grid with 2^n points has only n terms (+ 1 on a periodic grid):
        S = sum_{j=1}^n I^{(n-j)} x |0><1| x (|1><0|)^{(j-1)}        i.e.  a = 0 1...1,  b = 1 0...0   on the last j qubits
    so derivatives are sums of n terms:  du/dx ~ (S - S^dag) u/(2 dx),  d^2u/dx^2 ~ (S + S^dag - 2) u/dx^2
    transition_rotation: exp(-i angle (e^{i phase}|a><b| + h.c.)) with CNOT gates that bring a and b to strings that differ by
        one qubit (Bell basis), and one rotation of this qubit controlled by the others: O(n) CNOT with a relative
        phase, O(n^2) without extra qubits
    TransitionHamiltonian: list of terms with its matrix, its product with a vector, its exact evolution and its circuit

Reference: Y. Sato, R. Kondo, I. Hamamura, T. Onodera, N. Yamamoto, Phys. Rev. Research 6, 033246 (2024)
"""
import numpy as np
from Qsun.Qgates import CNOT, Unitary, X
from Qsun.Qapplication.Qphysics.Qproduct_formulas import evolve_exact, product_formula

def transition_rotation(circuit, qubits, a, b, angle, phase=0.0, controls=()):
    """exp(-i angle (e^{i phase}|a><b| + h.c.)) on `qubits`, or exp(-i angle |a><a|) when a = b (bitstrings)
    controls: extra qubits in |1>; without any qubit (a = b = ''): the phase exp(-i angle)"""
    qubits, controls = list(qubits), list(controls)
    if not len(a) == len(b) == len(qubits) or set(a + b) - {'0', '1'}:
        raise ValueError("a and b need one bit per qubit")
    different = [k for k in range(len(a)) if a[k] != b[k]]
    if not different:                                        # a diagonal term
        phases = np.array([1.0, np.exp(-1j*angle)])
        if not qubits:
            if controls:
                Unitary(circuit, [controls[-1]], np.diag(phases), controls[:-1])
            else:
                Unitary(circuit, [0], np.eye(2)*phases[1])
            return
        zeros = [q for q, bit in zip(qubits, a) if bit == '0']
        for q in zeros:
            X(circuit, q)
        Unitary(circuit, [qubits[-1]], np.diag(phases), qubits[:-1] + controls)
        for q in zeros:
            X(circuit, q)
        return
    p = different[0]
    flips = [qubits[k] for k in different[1:]]
    value = [(int(a[k]) ^ int(a[p])) if k in different else int(a[k]) for k in range(len(a))]
    zeros = [qubits[k] for k in range(len(a)) if k != p and value[k] == 0]
    e = np.exp(1j*phase*(1 if a[p] == '0' else -1))
    c, s = np.cos(angle), np.sin(angle)
    for q in flips:
        CNOT(circuit, qubits[p], q)
    for q in zeros:
        X(circuit, q)
    Unitary(circuit, [qubits[p]], np.array([[c, -1j*s*e], [-1j*s*np.conj(e), c]]),
            [qubits[k] for k in range(len(a)) if k != p] + controls)
    for q in zeros:
        X(circuit, q)
    for q in reversed(flips):
        CNOT(circuit, qubits[p], q)

class TransitionHamiltonian:
    def __init__(self, qubit_num, terms=()):
        """terms: (g, qubits, a, b), see the top of this file"""
        self.qubit_num = qubit_num
        self.terms, self._index = [], []
        for term in terms:
            self.add(*term)

    def add(self, g, qubits=(), a='', b=''):
        qubits, g = [int(q) for q in qubits], complex(g)
        if not len(a) == len(b) == len(qubits) or set(a + b) - {'0', '1'} or len(set(qubits)) != len(qubits):
            raise ValueError("a and b need one bit per (different) qubit")
        if any(not 0 <= q < self.qubit_num for q in qubits):
            raise ValueError("qubit out of range")
        if a == b and abs(g.imag) > 1e-14*abs(g):
            raise ValueError("a diagonal term needs a real coefficient")
        if g == 0:
            return self
        self.terms.append((g, qubits, a, b))
        return self

    def _indices(self):
        """(rows with the bits of a, rows with the bits of b) of every term; computed when a vector is needed"""
        i = np.arange(2**self.qubit_num) if len(self._index) < len(self.terms) else None
        for _, qubits, a, b in self.terms[len(self._index):]:
            keep, change = np.ones(len(i), dtype=bool), 0
            for q, x, y in zip(qubits, a, b):
                shift = self.qubit_num - 1 - q
                keep &= ((i >> shift) & 1) == int(x)
                change |= (int(x) ^ int(y)) << shift
            self._index.append((i[keep], i[keep] ^ change))
        return self._index

    def add_shift(self, g, qubits, periodic=True, component=None):
        """g |c><d| x S + h.c., S = sum_i |i - 1><i| on the register `qubits`; component: (qubits, c, d), default none"""
        extra, c, d = ([], '', '') if component is None else component
        n = len(qubits)
        for j in range(1, n + 1):
            self.add(g, list(extra) + list(qubits[n - j:]), c + '0' + '1'*(j - 1), d + '1' + '0'*(j - 1))
        if periodic:                                         # |2^n - 1><0|
            self.add(g, list(extra) + list(qubits), c + '1'*n, d + '0'*n)
        return self

    def apply(self, v):
        """H v (last axis = 2^n)"""
        v = np.asarray(v)
        out = np.zeros(v.shape, dtype=complex)
        for (g, _, a, b), (rows, columns) in zip(self.terms, self._indices()):
            if a == b:
                out[..., rows] += g.real*v[..., rows]
            else:
                out[..., rows] += g*v[..., columns]
                out[..., columns] += np.conj(g)*v[..., rows]
        return out

    def matrix(self):
        return self.apply(np.eye(2**self.qubit_num)).T

    def norm_bound(self):
        return float(sum(abs(g) for g, *_ in self.terms))

    def evolve(self, psi, t):
        """exp(-i t H)|psi> without Trotter error"""
        return evolve_exact(self.apply, psi, t, max(self.norm_bound(), 1e-300))

    def rotate(self, circuit, k, t, offset=0, controls=()):
        """exp(-i t H_k) for the term k; offset: position of the first qubit of H in the circuit"""
        g, qubits, a, b = self.terms[k]
        qubits = [q + offset for q in qubits]
        if a == b:
            transition_rotation(circuit, qubits, a, b, t*g.real, 0.0, controls)
        else:
            transition_rotation(circuit, qubits, a, b, t*abs(g), float(np.angle(g)), controls)

    def evolution_circuit(self, circuit, t, n_steps=1, order=2, offset=0, controls=()):
        """product formula for exp(-i t H) with Qsun gates"""
        for k, x in product_formula(len(self.terms), n_steps, order):
            self.rotate(circuit, k, x*t, offset, controls)
        return circuit
