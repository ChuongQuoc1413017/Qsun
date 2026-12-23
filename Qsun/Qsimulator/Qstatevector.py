# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

State-vector simulator: the Qsun core (in-place NumPy / Numba / CuPy kernels, see Qsun.Qbackend) behind the same
interface as the other simulators; memory 16 * 2^n bytes, any gate, exact
"""
import numpy as np
from Qsun import Qgates
from Qsun.Qwave import Wavefunction
from Qsun.Qmeas import pauli_string_expectation, measure_all
from Qsun.Qbackend import to_numpy
from Qsun.Qsimulator.Qbase import bit_rows, sub_index
from Qsun.Qsimulator.Qgates_log import entry_name_qubits, entry_matrix

_REPLAY = {'H': 'H', 'X': 'X', 'Y': 'Y', 'Z': 'Z', 'S': 'S', 'T': 'T', 'XS': 'Xsquare',
           'RX': 'RX', 'RY': 'RY', 'RZ': 'RZ', 'P': 'Phase', 'CRX': 'CRX', 'CRY': 'CRY',
           'CRZ': 'CRZ', 'CP': 'CPhase', 'CX': 'CNOT', 'CCX': 'CCNOT', 'OR': 'OR',
           'SWAP': 'SWAP', 'ISWAP': 'ISWAP', 'SISWAP': 'SISWAP'}                    # functions of Qgates

class StateVectorSimulator:
    method = 'state_vector'

    def __init__(self, n, max_qubits=30):
        if n > max_qubits:
            raise MemoryError(f"a state vector of {n} qubits needs {16*2**n/2**30:.3g} GB (max_qubits = {max_qubits})")
        self.n = n
        amplitude = np.zeros(2**n, complex)
        amplitude[0] = 1
        self.wavefunction = Wavefunction(None, amplitude)

    def run(self, log):
        for entry in log:
            self.apply(entry)
        return self

    def apply(self, entry):
        name, qubits = entry_name_qubits(entry)
        wf = self.wavefunction
        if name in _REPLAY:
            # Updated on Wednesday Dec 23, 2026: every kind of angle is used (a JAX value or a 0-d array was dropped: angle 0)
            angles = [x for x in entry[len(qubits) + 1:] if not isinstance(x, dict)]
            getattr(Qgates, _REPLAY[name])(wf, *qubits, *[float(np.real(a)) for a in angles[:1]])
            return
        if name == 'CSWAP':                                   # log order: target_1, target_2, control
            Qgates.CSWAP(wf, qubits[2], qubits[0], qubits[1])
            return
        if name == 'Diffusion' and len(qubits) == self.n:     # inversion about the mean, no matrix
            from Qsun.Qapplication.Qalgorithm.Qgrover import diffusion
            diffusion(wf)
            return
        qubits, M = entry_matrix(entry)
        if isinstance(M, tuple):
            d = np.ones(2**self.n, complex)
            index = np.arange(2**self.n)
            sub = np.zeros_like(index)
            for q in qubits:
                sub = (sub << 1) | ((index >> (self.n - 1 - q)) & 1)
            Qgates.Diagonal(wf, np.asarray(M[1])[sub])
        else:
            Qgates.Unitary(wf, qubits, M)

    def statevector(self, max_qubits=None):
        return to_numpy(self.wavefunction.amplitude).copy()

    def amplitude(self, bits):
        psi = to_numpy(self.wavefunction.amplitude)
        rows, single = bit_rows(bits, self.n)      # Updated on Tuesday Dec 22, 2026: also a list of bitstrings
        out = psi[sub_index(rows, range(self.n))]
        return out[0] if single else out

    def probability(self, bits):
        return np.abs(self.amplitude(bits))**2

    def sample(self, shots, seed=None):
        if seed is not None:
            np.random.seed(seed)
        states, counts = measure_all(self.wavefunction, shots)
        return list(states), np.asarray(counts)

    def expectation(self, pauli):
        return float(np.real(pauli_string_expectation(self.wavefunction, pauli)))
