# title: First circuit
# about: Three entangled qubits: draw, simulate and measure them.
import numpy as np
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import H, CNOT, RY
from Qsun.Qmeas import measure_all, pauli_string_expectation

circuit = Qubit(3)                       # |000>
H(circuit, 0)
CNOT(circuit, 0, 1)
CNOT(circuit, 1, 2)                      # GHZ state (|000> + |111>)/sqrt(2)
RY(circuit, 2, np.pi/8)

circuit.visual_circuit()                 # qubit 0 is the first bit of '100'
print('probabilities:', circuit.probabilities().round(3))
bits, counts = measure_all(circuit, 1000)
print('1000 shots:   ', dict(zip(bits.tolist(), counts.tolist())))
print('<ZZI> =', round(pauli_string_expectation(circuit, 'ZZI'), 3))
