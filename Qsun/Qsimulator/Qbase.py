# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

What the simulators added in December 2026 share
    Simulator              : base class (keeps the gate log; a small-n fallback runs the state-vector simulator for
                             the outputs that a method does not have; `native` lists the outputs that scale)
    gate_by_gate_sample    : sampling from amplitudes only (no marginals), for the Feynman-type and tensor-network
                             simulators: x = 0...0; for every gate U_t on the qubits A, the bits x_A are drawn again from
                             |<x|U_t ... U_1|0>|^2 over the 2^|A| values of x_A. After gate t, x follows exactly
                             |<x|U_t ... U_1|0>|^2, because U_t does not change the marginal of the other qubits
    apply_dense            : a k-qubit matrix on a state vector (or on a batch of columns)

Reference: S. Bravyi, D. Gosset, Y. Liu, Phys. Rev. Lett. 128, 220503 (2022) (simulating measurements without marginals)
"""
import numpy as np
from Qsun.Qsimulator.Qgates_log import entry_matrix

def bit_rows(bits, n):
    """(rows of bits as a bool array (m, n), single) for a bitstring, a list of bitstrings or an array of bits"""
    # Updated on Tuesday Dec 22, 2026: other characters or values than 0 and 1 are rejected (they were read as 0 or 1)
    digits = {'0': 0, '1': 1}
    if isinstance(bits, str):
        bits = [digits.get(c, -1) for c in bits]
    elif len(bits) and isinstance(bits[0], str):
        bits = [[digits.get(c, -1) for c in b] for b in bits]
    single = np.ndim(bits) == 1
    values = np.atleast_2d(np.asarray(bits))
    rows = values.astype(bool)
    if values.dtype != bool and not np.array_equal(values, rows):
        raise ValueError("a basis state contains only 0 and 1")
    if rows.shape[1] != n:
        raise ValueError(f"a basis state has {n} bits")
    return rows, single

def count_rows(rows):
    """(bitstrings, counts) of an array of sampled bit rows"""
    values, counts = np.unique(np.asarray(rows, dtype=np.uint8), axis=0, return_counts=True)
    return [''.join('1' if v else '0' for v in row) for row in values], counts

def dense_matrix(entry):
    """(qubits, 2^k x 2^k matrix) of a log entry (diagonal black boxes as matrices)"""
    qubits, M = entry_matrix(entry)
    if isinstance(M, tuple):
        if len(qubits) > 12:
            raise ValueError("this simulator does not support diagonal black boxes on more than 12 qubits")
        M = np.diag(M[1])
    return qubits, np.asarray(M, dtype=complex)

def apply_dense(psi, n, qubits, M):
    """M on the listed qubits of psi, an array (2^n,) or (2^n, columns); returns a new array"""
    shape = psi.shape
    k = len(qubits)
    if isinstance(M, tuple):                                       # ('diagonal', d)
        T = np.asarray(M[1]).reshape([2]*k).transpose(np.argsort(qubits))
        view = [2 if q in qubits else 1 for q in range(n)] + [1]
        return (psi.reshape([2]*n + [-1])*T.reshape(view)).reshape(shape)
    out = np.tensordot(M.reshape([2]*(2*k)), psi.reshape([2]*n + [-1]), axes=(list(range(k, 2*k)), list(qubits)))
    return np.moveaxis(out, list(range(k)), list(qubits)).reshape(shape)

def monomial(M, tol=1e-12):
    """(row of the non-zero entry of every column, its value) of a permutation-with-phases matrix, else None"""
    big = np.abs(M) > tol
    if np.any(big.sum(axis=0) != 1):
        return None
    rows = np.argmax(big, axis=0)
    return rows, M[rows, np.arange(M.shape[1])]

def sub_index(rows, qubits):
    """integer value of the listed qubits (first = most significant) of every bit row"""
    out = np.zeros(len(rows), np.int64)
    for q in qubits:
        out = (out << 1) | rows[:, q]
    return out

def set_bits(rows, qubits, values):
    """write the integer values on the listed qubits of the bit rows (in place)"""
    k = len(qubits)
    for i, q in enumerate(qubits):
        rows[:, q] = (values >> (k - 1 - i)) & 1

def gate_by_gate_sample(log, n, shots, batch, rng):
    """samples of the output distribution from amplitudes only (Bravyi, Gosset, Liu 2022)
    batch(t, x, qubits): the 2^k amplitudes <x'|U_t ... U_1|0> for every value of the listed qubits, other bits from x
    diagonal and permutation gates need no amplitude; equal samples share their amplitudes"""
    rows = np.zeros((shots, n), bool)
    for t, entry in enumerate(log):
        qubits, M = entry_matrix(entry)
        if isinstance(M, tuple):
            continue
        simple = monomial(M)
        if simple is not None:
            set_bits(rows, qubits, simple[0][sub_index(rows, qubits)])
            continue
        states, inverse = np.unique(rows, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        for i, x in enumerate(states):
            p = np.abs(batch(t + 1, x, qubits))**2
            mine = np.nonzero(inverse == i)[0]
            new = rows[mine]
            set_bits(new, qubits, rng.choice(len(p), len(mine), p=p/p.sum()))
            rows[mine] = new
    return rows

class Simulator:
    """common interface: run(log), amplitude, probability, sample, expectation, statevector"""
    method = ''
    native = ('amplitude', 'sample', 'expectation')           # outputs that do not need a 2^n state vector
    dense_limit = 20                                          # largest n of the state-vector fallback

    def __init__(self, n):
        self.n = int(n)
        self.log = []
        self._dense_cache = None

    def run(self, log):
        for entry in log:
            self.apply(entry)
        return self

    def apply(self, entry):
        self.log.append(entry)
        self._dense_cache = None

    def _dense(self, output):
        """the state-vector simulator run on the same log (small n only)"""
        if self.n > self.dense_limit:
            raise NotImplementedError(f"the '{self.method}' simulator has no {output} for n > {self.dense_limit} qubits "
                                      f"(it scales for: {', '.join(self.native)})")
        if self._dense_cache is None:
            from Qsun.Qsimulator.Qstatevector import StateVectorSimulator
            self._dense_cache = StateVectorSimulator(self.n).run(self.log)
        return self._dense_cache

    def statevector(self, max_qubits=None):
        return self._dense('state vector').statevector()

    def amplitude(self, bits):
        rows, single = bit_rows(bits, self.n)
        out = self._dense('amplitude').statevector()[sub_index(rows, range(self.n))]
        return out[0] if single else out

    def probability(self, bits):
        return np.abs(self.amplitude(bits))**2

    def expectation(self, pauli):
        return self._dense('expectation value').expectation(pauli.upper())

    def sample(self, shots, seed=None):
        psi = self.statevector()
        p = np.abs(psi)**2
        index = np.random.default_rng(seed).choice(len(p), shots, p=p/p.sum())
        return count_rows((index[:, None] >> np.arange(self.n - 1, -1, -1)) & 1)
