# title: Noise
# about: How depolarizing noise destroys a Bell state.
import matplotlib.pyplot as plt
import numpy as np
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import H, CNOT
from Qsun.Qnoise import NoiseModel, density_matrix, depolarizing

bell = Qubit(2)
H(bell, 0)
CNOT(bell, 0, 1)

p = np.linspace(0, 0.3, 16)
fidelity, purity = [], []
for x in p:
    model = NoiseModel().add_all_qubit_error(depolarizing(x), ['all'])     # after every gate
    rho = density_matrix(bell, model)                                      # exact noisy state
    fidelity.append(rho.fidelity(bell))
    purity.append(rho.purity())
print('p = %.2f: fidelity %.3f, purity %.3f' % (p[-1], fidelity[-1], purity[-1]))

plt.figure(figsize=(6, 3.4))
plt.plot(p, fidelity, 'o-', color='#e07a10', label='fidelity')
plt.plot(p, purity, 's--', color='#3d6b8f', label='purity')
plt.xlabel('error probability p')
plt.legend()
plt.show()
