# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Reversible (Toffoli) simulator: circuits that map basis states to basis states
    allowed gates: one non-zero entry per column (X, CNOT, Toffoli, SWAP, Fredkin, OR, Permutation, and with a phase
    Z, S, T, P, RZ, CP, Y, iSWAP ...); the state is one bitstring and a phase, O(1) per gate, millions of qubits
    `truth_table` runs many input bitstrings together (vectorized): tests of adders, comparators and oracles

References: T. Toffoli, ICALP 1980; the Toffoli simulator of the Azure Quantum Development Kit
            (K. Young, M. Scese, A. Ebnenasir, arXiv:2311.16505 (2023), Section 3.1)
"""
import numpy as np
from Qsun.Qsimulator.Qbase import Simulator, bit_rows, monomial, set_bits, sub_index
from Qsun.Qsimulator.Qgates_log import entry_matrix

class ReversibleSimulator(Simulator):
    """basis-state simulator; initial: the starting bitstring (default 0...0)"""
    method = 'reversible'
    native = ('amplitude', 'sample', 'expectation')

    def __init__(self, n, initial=None):
        super().__init__(n)
        self.rows = np.zeros((1, n), bool) if initial is None else bit_rows(initial, n)[0].copy()
        self.phase = np.ones(len(self.rows), complex)
        self._monomials = {}

    def apply(self, entry):
        qubits, M = entry_matrix(entry)
        if isinstance(M, tuple):
            self.phase = self.phase*np.asarray(M[1])[sub_index(self.rows, qubits)]
        else:
            key = M.tobytes()
            if key not in self._monomials:
                self._monomials[key] = monomial(M)
            if self._monomials[key] is None:
                raise ValueError(f"the gate {entry[len(qubits)]} creates superpositions: it is not reversible logic")
            permutation, values = self._monomials[key]
            sub = sub_index(self.rows, qubits)
            self.phase = self.phase*values[sub]
            set_bits(self.rows, qubits, permutation[sub])
        self.log.append(entry)

    @property
    def bits(self):
        """the output bitstring"""
        return ''.join('1' if b else '0' for b in self.rows[0])

    @classmethod
    def truth_table(cls, circuit, inputs):
        """output bitstrings of a circuit for a list of input bitstrings"""
        s = cls(circuit.qubit_num, initial=list(inputs)).run(circuit.visual)
        return [''.join('1' if b else '0' for b in row) for row in s.rows]

    def amplitude(self, bits):
        rows, single = bit_rows(bits, self.n)
        out = np.where(np.all(rows == self.rows[0], axis=1), self.phase[0], 0)
        return out[0] if single else out

    def statevector(self, max_qubits=24):
        if self.n > max_qubits:
            raise MemoryError(f"a state vector of {self.n} qubits needs 2^{self.n} amplitudes")
        psi = np.zeros(2**self.n, complex)
        psi[sub_index(self.rows[:1], range(self.n))[0]] = self.phase[0]
        return psi

    def sample(self, shots, seed=None):
        return ([self.bits], np.array([shots])) if shots else ([], np.zeros(0, int))

    def expectation(self, pauli):
        pauli = pauli.upper()
        if len(pauli) != self.n or set(pauli) - set('IXYZ'):
            raise ValueError("the Pauli string needs one letter I, X, Y, Z per qubit")
        if set(pauli) & set('XY'):
            return 0.0
        return float((-1)**sum(1 for c, b in zip(pauli, self.rows[0]) if c == 'Z' and b))
