# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Heisenberg-picture simulator: Pauli propagation
    <P> = <0|C^dagger P C|0>: the observable is moved backwards through the circuit as a sum of Pauli strings
        O = sum_j c_j P_j,      U^dagger P U = sum_Q R[P, Q] Q       (R: the real Pauli transfer matrix of the gate)
    - a Clifford gate maps one Pauli string to one Pauli string: no growth (Gottesman-Knill); a rotation splits the
      strings that anticommute with its generator in two; gates outside the light cone of P do nothing
    - noise: every channel acts through the transfer matrix of its adjoint; depolarizing-like noise damps the heavy
      strings, so noisy circuits are easier than ideal ones
    - truncation: strings with |c_j| < threshold or more than max_weight non-identity letters are dropped. Since
      |tr(rho P)| <= 1, the error is at most the sum of the dropped |c_j| (`truncation_error`, a rigorous bound)
    - at the end only the strings made of I and Z contribute: <0|P|0> = 1
    any number of qubits, gates and channels on at most 4 qubits; memory O(n * terms), terms <= 4^n

References: P. Rall, D. Liang, J. Cook, W. Kretschmer, Phys. Rev. A 99, 062337 (2019);
            T. Begusic, J. Gray, G. K.-L. Chan, Sci. Adv. 10, eadk4321 (2024) (sparse Pauli dynamics);
            K. Young, M. Scese, A. Ebnenasir, arXiv:2311.16505 (2023), Section 6 (Heisenberg method)
"""
import numpy as np
from Qsun.Qsimulator.Qbase import Simulator, dense_matrix

_ONE = np.array([[[1, 0], [0, 1]], [[1, 0], [0, -1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]]])       # (x, z) = 00 I, 01 Z, 10 X, 11 Y
_BASES = {}
_TRANSFER = {}

def pauli_basis(k):
    """the 4^k Hermitian Pauli matrices on k qubits, index = int(x bits + z bits)"""
    if k not in _BASES:
        index = np.arange(4**k)
        out = np.ones((4**k, 1, 1), complex)
        for j in range(k):
            x, z = (index >> (2*k - 1 - j)) & 1, (index >> (k - 1 - j)) & 1
            out = np.einsum('aij,akl->aikjl', out, _ONE[2*x + z]).reshape(4**k, 2**(j + 1), 2**(j + 1))
        _BASES[k] = out
    return _BASES[k]

def heisenberg_transfer(kraus, tol=1e-13):
    """R[P, Q] = tr(Q sum_K K^dagger P K)/2^k for a list of Kraus operators (one unitary: [U])"""
    key = tuple(K.tobytes() for K in kraus)
    if key not in _TRANSFER:
        k = len(kraus[0]).bit_length() - 1
        basis = pauli_basis(k)
        image = sum(np.einsum('ji,ajk,kl->ail', K.conj(), basis, K, optimize=True) for K in kraus)
        R = np.real(image.reshape(4**k, -1) @ basis.conj().reshape(4**k, -1).T)/2**k
        R[np.abs(R) < tol] = 0
        if len(_TRANSFER) > 4096:
            _TRANSFER.clear()
        _TRANSFER[key] = R
    return _TRANSFER[key]

def pauli_terms(observable, n):
    """(x, z, coefficients) of a Pauli string or a Hamiltonian [(coefficient, string), ...]"""
    terms = [(1.0, observable)] if isinstance(observable, str) else list(observable)
    strings = [p.upper() for _, p in terms]
    if any(len(p) != n or set(p) - set('IXYZ') for p in strings):
        raise ValueError("every Pauli string needs one letter I, X, Y, Z per qubit")
    x = np.array([[c in 'XY' for c in p] for p in strings], bool).reshape(-1, n)
    z = np.array([[c in 'ZY' for c in p] for p in strings], bool).reshape(-1, n)
    return x, z, np.array([float(np.real(c)) for c, _ in terms])

class PauliPropagationSimulator(Simulator):
    """expectation values in the Heisenberg picture (exact when nothing is truncated)
    threshold: drop smaller coefficients; max_weight: drop heavier strings; noise: a Qsun.Qnoise.NoiseModel"""
    method = 'pauli_propagation'
    native = ('expectation',)

    def __init__(self, n, threshold=0.0, max_weight=None, max_terms=2**22, noise=None):
        super().__init__(n)
        self.threshold, self.max_weight, self.max_terms = threshold, max_weight, max_terms
        self.noise = noise
        self.maps = []                             # (qubits, transfer matrix), in circuit order
        self.truncation_error = 0.0
        self.max_terms_reached = 1

    def _dense(self, output):
        if self.noise is not None:
            raise NotImplementedError(f"the noisy '{self.method}' simulator only computes expectation values, not the {output}")
        return super()._dense(output)

    def apply(self, entry):
        super().apply(entry)
        qubits, M = dense_matrix(entry)
        if len(qubits) > 4:
            raise ValueError("Pauli propagation needs gates on at most 4 qubits (decompose them with Qsun.Qcompiler)")
        self.maps.append((qubits, heisenberg_transfer([M])))
        if self.noise is not None:
            for channel, targets in self.noise.errors_after(entry):
                self.maps.append((list(targets), heisenberg_transfer(channel.kraus)))

    def _step(self, x, z, c, qubits, R):
        k = len(qubits)
        weights = 1 << np.arange(2*k - 1, -1, -1)
        local = np.concatenate([x[:, qubits], z[:, qubits]], axis=1).astype(np.int64) @ weights
        touched = local != 0                       # the identity stays the identity (adjoint channels are unital)
        if not touched.any():
            return x, z, c
        parts = [(x[~touched], z[~touched], c[~touched])]
        for P in np.unique(local[touched]):
            rows = np.nonzero(local == P)[0]
            targets = np.nonzero(R[P])[0]
            if len(targets) == 0:
                continue
            bits = ((targets[:, None] >> np.arange(2*k - 1, -1, -1)) & 1).astype(bool)
            nx, nz = np.repeat(x[rows], len(targets), axis=0), np.repeat(z[rows], len(targets), axis=0)
            nx[:, qubits] = np.tile(bits[:, :k], (len(rows), 1))
            nz[:, qubits] = np.tile(bits[:, k:], (len(rows), 1))
            parts.append((nx, nz, np.outer(c[rows], R[P, targets]).reshape(-1)))
        x, z, c = (np.concatenate([p[i] for p in parts]) for i in range(3))
        return x, z, c

    def _merge(self, x, z, c):
        packed = np.concatenate([np.packbits(x, axis=1), np.packbits(z, axis=1)], axis=1)
        void = packed.view(np.dtype((np.void, packed.shape[1]))).reshape(-1)
        _, first, inverse = np.unique(void, return_index=True, return_inverse=True)
        total = np.bincount(inverse.reshape(-1), weights=c, minlength=len(first))
        x, z = x[first], z[first]
        keep = np.abs(total) > 1e-15
        drop = np.abs(total) < self.threshold
        if self.max_weight is not None:
            drop |= np.sum(x | z, axis=1) > self.max_weight
        self.truncation_error += float(np.abs(total[keep & drop]).sum())
        keep &= ~drop
        return x[keep], z[keep], total[keep]

    def propagate(self, observable):
        """the observable moved back to the input: (x, z, coefficients) of its Pauli strings"""
        x, z, c = pauli_terms(observable, self.n)
        self.truncation_error, self.max_terms_reached = 0.0, len(c)
        for qubits, R in reversed(self.maps):
            before = len(c)
            x, z, c = self._step(x, z, c, qubits, R)
            if len(c) != before or (self.threshold > 0 or self.max_weight is not None):
                x, z, c = self._merge(x, z, c)
            self.max_terms_reached = max(self.max_terms_reached, len(c))
            if len(c) > self.max_terms:
                raise MemoryError(f"{len(c)} Pauli strings > max_terms = {self.max_terms}: set threshold or max_weight")
        return x, z, c

    def expectation(self, observable):
        """<P> for a Pauli string, or <H> for a Hamiltonian [(coefficient, string), ...] in one propagation"""
        x, z, c = self.propagate(observable)
        return float(c[~x.any(axis=1)].sum())
