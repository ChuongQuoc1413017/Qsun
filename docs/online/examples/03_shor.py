# title: Shor and phase estimation
# about: Factor 21 with 15 simulated qubits, then read a phase from a unitary.
import numpy as np
from Qsun.Qapplication.Qalgorithm import estimate_phase, shor

print('21 =', shor(21, seed=1))                      # 10 counting qubits + 5 work qubits

# U = diag(1, exp(2 pi i 5/16)), eigenstate |1>, 4 counting qubits
phase, probabilities = estimate_phase(np.diag([1, np.exp(2j*np.pi*5/16)]), [0, 1], n_count=4)
print('phase =', phase, ' exact =', 5/16)
