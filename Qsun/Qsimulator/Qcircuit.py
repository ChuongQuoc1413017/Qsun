# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

Lazy circuits: a gate list without a state vector
    c = Circuit(50)                 # no 2^50 amplitudes are allocated
    H(c, 0)                         # the usual Qsun gate functions only write to the log (c.visual)
    for q in range(49): CNOT(c, q, q + 1)
    c.H(0); c.CNOT(0, 1)            # or the same gates as methods
    result = simulate(c)            # Qsun.Qsimulator chooses the cheapest simulator (here: stabilizer)
The log has the same format as the log of a real Qsun circuit, so Qanalysis (circuit_resources, simulation_cost),
the drawings and Qnoise read it unchanged; Circuit.from_wavefunction copies the log of a circuit already built.
"""
import numpy as np
from Qsun import Qgates
from Qsun.Qvisual import text_circuit

_GATES = ('H', 'X', 'Y', 'Z', 'S', 'T', 'Xsquare', 'RX', 'RY', 'RZ', 'Phase', 'CRX', 'CRY', 'CRZ', 'CPhase', 'CNOT',
          'CCNOT', 'OR', 'SWAP', 'CSWAP', 'ISWAP', 'SISWAP', 'Unitary', 'CUnitary', 'Permutation', 'Diagonal')

def _copy_log(log):
    """independent entries (the arrays inside are never modified by Qsun)"""
    return [[dict(v) if isinstance(v, dict) else v for v in entry] for entry in log]

class Circuit:
    """a lazy n-qubit circuit (only the gate log is stored)"""
    _lazy = True

    def __init__(self, qubit_num):
        if qubit_num < 1:
            raise ValueError("a circuit needs at least one qubit")
        self._n = int(qubit_num)
        self.visual = []
        self.noise = None

    @property
    def qubit_num(self):
        return self._n

    @property
    def amplitude(self):
        raise AttributeError("a lazy Circuit has no amplitudes: run it with Qsun.Qsimulator.simulate(circuit)")

    @classmethod
    def from_wavefunction(cls, wavefunction):
        """a lazy copy of the gate log of a Qsun circuit (assumed to start from |0...0>), without its noise model"""
        from Qsun.Qmeas import warn_collapsed
        warn_collapsed(wavefunction, 'Circuit.from_wavefunction')
        circuit = cls(wavefunction.qubit_num)
        circuit.visual = _copy_log(wavefunction.visual)
        return circuit

    @classmethod
    def from_log(cls, qubit_num, log):
        circuit = cls(qubit_num)
        circuit.visual = list(log)
        return circuit

    def copy(self):
        """an independent copy (same noise model)
        Updated on Tuesday Dec 22, 2026: the noise model was dropped, and the entries of the log were shared"""
        circuit = Circuit.from_log(self._n, _copy_log(self.visual))
        circuit.noise = self.noise
        return circuit

    def __len__(self):
        return len(self.visual)

    def circuit_text(self, **options):
        return text_circuit(self.visual, self._n, **options)

    def to_qasm(self, version=2, measure=False):
        """OpenQASM 2 or 3 text of the circuit (Qsun.Qqasm.to_qasm)
        Updated on Tuesday Dec 08, 2026"""
        from Qsun.Qqasm import to_qasm
        return to_qasm(self, version, measure)

    def to_wavefunction(self, noise=None):
        """run the gates on a real Qsun circuit in |0...0> (Wavefunction, with its gate log)
        noise: default the noise model of this circuit (one quantum trajectory)
        Updated on Tuesday Dec 22, 2026"""
        from Qsun.Qcircuit import Qubit
        from Qsun.Qperformance.Qverify.Qcircuit_verify import replay
        noise = self.noise if noise is None else noise
        wavefunction = Qubit(self._n)
        for entry in self.visual:
            replay([entry], wavefunction)
            Qgates._record(wavefunction, entry)
            if noise is not None:
                noise.after_gate(wavefunction, entry)
        wavefunction.noise = noise
        return wavefunction

    def inverse(self):
        """the circuit of the inverse unitary (up to a global phase), with named gates when possible
        Updated on Tuesday Dec 22, 2026"""
        from Qsun.Qcompiler.Qgate_tools import inverse_entry
        return Circuit.from_log(self._n, [inverse_entry(e) for e in reversed(self.visual)])

    def __repr__(self):
        return f"Circuit({self._n} qubits, {len(self.visual)} gates)"

def _method(name):
    gate = getattr(Qgates, name)
    def method(self, *args, **kwargs):
        gate(self, *args, **kwargs)
        return self
    method.__name__ = name
    method.__doc__ = gate.__doc__
    return method

for _name in _GATES:
    setattr(Circuit, _name, _method(_name))
Circuit.CX = Circuit.CNOT
Circuit.CCX = Circuit.CCNOT
