# title: 300 qubits
# about: A lazy circuit stores only its gates. Qsun picks a simulator that fits.
from Qsun.Qsimulator import Circuit, simulate

circuit = Circuit(300)                   # no vector of 2^300 amplitudes
circuit.H(0)
for q in range(299):
    circuit.CNOT(q, q + 1)

result = simulate(circuit)
print('chosen simulator:', result.chosen_method)
print('<XX...X> =', round(result.expectation('X'*300), 6))
