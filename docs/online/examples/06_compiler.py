# title: Circuit compiler
# about: Rewrite a circuit with fewer gates and check that it is equivalent.
from Qsun.Qsimulator import Circuit
from Qsun.Qcompiler import compile_circuit, coupling_edges

circuit = Circuit(4).CCNOT(0, 1, 2).CCNOT(0, 1, 3)
result = compile_circuit(circuit)
print(result.summary())
print()
print(result.circuit.to_wavefunction().circuit_text(max_width=90))

# the same circuit on a device whose qubits form a line
mapped = compile_circuit(circuit, coupling_map=coupling_edges('line', 4))
print()
print('on a line, final position of the qubits:', mapped.final_layout)
