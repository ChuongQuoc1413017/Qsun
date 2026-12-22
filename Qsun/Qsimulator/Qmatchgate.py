# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Matchgate (free-fermion) simulator: polynomial time for circuits of nearest-neighbour matchgates
    Jordan-Wigner Majorana operators on n qubits:  g_{2j} = Z_0 ... Z_{j-1} X_j,   g_{2j+1} = Z_0 ... Z_{j-1} Y_j
    a gate U is fermionic linear optics when U g_a U^dagger = sum_b R_ba g_b with R orthogonal: diagonal one-qubit
    gates (Z, S, T, P, RZ), X and Y, and two-qubit gates G(A, B) on neighbouring qubits with det A = det B
    (iSWAP, sqrt(iSWAP), exp(i t XX), exp(i t YY), fermionic SWAP ...); not H, CNOT, CZ, SWAP
    the state is fixed by its covariance matrix  G_ab = i <g_a g_b>  (a != b), a 2n x 2n real antisymmetric matrix:
        gate            : G -> R G R^T                     O(n) operations
        Pauli string    : (phase) * Pfaffian of a submatrix of G (Wick's theorem), O(n^3)
        probabilities   : chain rule over the qubits, O(n^3) per bitstring; exact sampling in the same way
    the gate is recognized from its matrix, so `Unitary` gates work too. Phases of amplitudes are not available for
    large n (only probabilities).

References: L. G. Valiant, SIAM J. Comput. 31, 1229 (2002); B. M. Terhal and D. P. DiVincenzo, Phys. Rev. A 65, 032325 (2002);
            R. Jozsa and A. Miyake, Proc. R. Soc. A 464, 3089 (2008); S. Bravyi, Quantum Inf. Comput. 5, 216 (2005)
"""
import numpy as np
from Qsun.Qsimulator.Qbase import Simulator, bit_rows, count_rows, dense_matrix
from Qsun.Qsimulator.Qpauli import multiply, parse_pauli, pauli_matrix

_ROTATIONS = {}

def _majorana_rows(n):
    """Pauli rows (x, z, k) of the 2n Majorana operators"""
    x, z, k = np.zeros((2*n, n), bool), np.zeros((2*n, n), bool), np.zeros(2*n, np.int64)
    for j in range(n):
        x[2*j:2*j + 2, j] = True
        z[2*j:2*j + 2, :j] = True
        z[2*j + 1, j] = True
        k[2*j + 1] = 1                             # Y = i X Z
    return x, z, k

def majorana_rotation(M, tol=1e-9):
    """(R, parity) of a gate on consecutive qubits: U g_a U^dagger = sum_b R_ba g_b and U Z...Z U^dagger = parity * Z...Z
    None when the gate is not fermionic linear optics"""
    key = M.tobytes()
    if key in _ROTATIONS:
        return _ROTATIONS[key]
    k = len(M).bit_length() - 1
    out = None
    if k <= 4:
        g = np.array([1j**p*pauli_matrix(a, b) for a, b, p in zip(*_majorana_rows(k))])
        images = M @ g @ M.conj().T
        R = np.einsum('bij,aji->ba', g, images)/2**k
        linear = np.allclose(np.einsum('ba,bij->aij', R, g), images, rtol=0, atol=tol) and np.allclose(R.imag, 0, rtol=0, atol=tol)
        string = np.diag(pauli_matrix([0]*k, [1]*k)).real
        parity = np.real(np.vdot(np.diag(string), M @ np.diag(string) @ M.conj().T))/2**k
        if linear and abs(abs(parity) - 1) < tol:
            out = (R.real, int(np.sign(parity)))
    _ROTATIONS[key] = out
    return out

def matchgate_rotation(qubits, M):
    """(first qubit, R, parity) for a gate on neighbouring qubits (any order), or None"""
    k = len(qubits)
    first = min(qubits)
    if k > 4 or max(qubits) - first != k - 1 or isinstance(M, tuple) and k > 4:
        return None
    if isinstance(M, tuple):
        M = np.diag(M[1])
    if k > 1:
        order = list(np.argsort(qubits))
        M = np.ascontiguousarray(M.reshape([2]*(2*k)).transpose(order + [k + i for i in order]).reshape(2**k, 2**k))
    found = majorana_rotation(np.asarray(M, dtype=complex))
    return None if found is None else (first,) + found

def pfaffian(A):
    """Pfaffian of a real antisymmetric matrix (Gaussian elimination with pivoting, O(m^3))"""
    A = np.array(A, dtype=float)
    m = len(A)
    if m % 2:
        return 0.0
    value = 1.0
    for i in range(0, m - 1, 2):
        p = i + 1 + int(np.argmax(np.abs(A[i, i + 1:])))
        if A[i, p] == 0:
            return 0.0
        if p != i + 1:
            A[[i + 1, p]] = A[[p, i + 1]]
            A[:, [i + 1, p]] = A[:, [p, i + 1]]
            value = -value
        value *= A[i, i + 1]
        if i + 2 < m:                              # remove the rows / columns i, i+1 from the rest
            a, b = A[i, i + 2:]/A[i, i + 1], A[i + 1, i + 2:].copy()
            A[i + 2:, i + 2:] += np.outer(b, a) - np.outer(a, b)
    return float(value)

class MatchgateSimulator(Simulator):
    """free-fermion simulator (exact, any n); other gates raise a ValueError"""
    method = 'matchgate'
    native = ('probability', 'sample', 'expectation')

    def __init__(self, n):
        super().__init__(n)
        self.covariance = np.zeros((2*n, 2*n))
        even = np.arange(0, 2*n, 2)
        self.covariance[even, even + 1], self.covariance[even + 1, even] = -1, 1           # <Z_j> = -G_{2j,2j+1} = 1

    def apply(self, entry):
        qubits, M = dense_matrix(entry)
        found = matchgate_rotation(qubits, M)
        if found is None:
            raise ValueError(f"the gate {entry[len(qubits)]} on the qubits {qubits} is not a nearest-neighbour matchgate")
        super().apply(entry)
        first, R, parity = found
        s = slice(2*first, 2*first + len(R))
        G = self.covariance
        G[s] = R @ G[s]
        G[:, s] = G[:, s] @ R.T
        if parity < 0:                             # X-like gates flip the sign of the later Majoranas (Z string)
            G[s.stop:] *= -1
            G[:, s.stop:] *= -1

    def expectation(self, pauli):
        """<psi|P|psi>: P = phase * product of the Majoranas in S, then Wick's theorem"""
        px, pz, pk = parse_pauli(pauli)
        if len(px) != self.n:
            raise ValueError("the Pauli string needs one letter per qubit")
        chosen, tail = [], False
        for j in range(self.n - 1, -1, -1):        # the later Majoranas put a Z on qubit j when their number is odd
            x, z = px[j], pz[j] ^ tail
            own = [] if not (x or z) else ([2*j, 2*j + 1] if not x else ([2*j + 1] if z else [2*j]))
            chosen = own + chosen
            tail ^= len(own) % 2 == 1
        if len(chosen) % 2:
            return 0.0                             # odd operators vanish: the state has a definite parity
        if not chosen:
            return 1.0
        gx, gz, gk = np.zeros(self.n, bool), np.zeros(self.n, bool), 0
        rows = _majorana_rows(self.n)
        for a in chosen:
            gx, gz, gk = multiply(gx, gz, gk, rows[0][a], rows[1][a], rows[2][a])
        value = 1j**((pk - gk) % 4)*(-1j)**(len(chosen)//2)*pfaffian(self.covariance[np.ix_(chosen, chosen)])
        return float(np.real(value))

    def _measure(self, shots, rng=None, fixed=None):
        """chain rule over the qubits for a batch: sampled bits (rng) or the probabilities of the rows `fixed`"""
        G = np.repeat(self.covariance[None], shots, axis=0)
        bits, total = np.zeros((shots, self.n), bool), np.ones(shots)
        for j in range(self.n):
            z = -G[:, 0, 1]
            p0 = np.clip((1 + z)/2, 0, 1)
            one = rng.random(shots) >= p0 if fixed is None else fixed[:, j]
            bits[:, j] = one
            p = np.where(one, 1 - p0, p0)
            total *= p
            s = np.where(one, -1.0, 1.0)/(2*np.maximum(p, 1e-300))
            s[p < 1e-14] = 0
            a, b = G[:, 2:, 0], G[:, 2:, 1]
            update = a[:, :, None]*b[:, None, :]
            G = G[:, 2:, 2:] + s[:, None, None]*(update - update.transpose(0, 2, 1))
        return bits, total

    def _batches(self, m):
        size = max(1, min(256, 2**24//(4*self.n*self.n)))
        return [(i, min(size, m - i)) for i in range(0, m, size)]

    def probability(self, bits):
        rows, single = bit_rows(bits, self.n)
        out = np.concatenate([self._measure(m, fixed=rows[i:i + m])[1] for i, m in self._batches(len(rows))])
        return float(out[0]) if single else out

    def sample(self, shots, seed=None):
        """exact samples of all qubits, O(n^3) per shot (vectorized over batches of shots)"""
        rng = np.random.default_rng(seed)
        rows = [np.zeros((0, self.n), bool)] + [self._measure(m, rng)[0] for _, m in self._batches(shots)]
        return count_rows(np.concatenate(rows))
