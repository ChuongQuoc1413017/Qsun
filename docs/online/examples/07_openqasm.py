# title: OpenQASM
# about: Import a program written for another tool, draw it and export it.
from Qsun.Qqasm import from_qasm

program = '''OPENQASM 3.0;
include "stdgates.inc";
gate bell a, b { h a; cx a, b; }
qubit[3] q;
bit[3] c;
bell q[0], q[1];
cry(pi/3) q[1], q[2];
c = measure q;'''

circuit = from_qasm(program)
circuit.draw()                                       # matplotlib figure
print('probabilities:', circuit.probabilities().round(3))
print(circuit.to_qasm(version=2))
circuit_file = open('circuit.qasm', 'w')             # files can be downloaded under the output
circuit_file.write(circuit.to_qasm())
circuit_file.close()
