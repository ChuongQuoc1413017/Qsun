# title: Verification
# about: Compare circuits exactly, then certify a noisy state from few measurements.
import numpy as np
from Qsun.Qgates import CPhase
from Qsun.Qperformance.Qverify import circuit_equivalence, depolarized_state, direct_fidelity_estimation

cz = lambda c: CPhase(c, 0, 1, np.pi)
identity = lambda c: None
print('basis inputs: ', circuit_equivalence(cz, identity, 2, method='basis'))          # they miss relative phases
print('random inputs:', circuit_equivalence(cz, identity, 2, method='random', seed=0))

ghz = np.zeros(8)
ghz[[0, 7]] = 2**-0.5
device = depolarized_state(ghz, 0.1)                 # a 'device' with fidelity 0.9125
result = direct_fidelity_estimation(device, ghz, epsilon=0.05, delta=0.05, seed=0)
print('estimated fidelity:', round(float(result['fidelity']), 3))
