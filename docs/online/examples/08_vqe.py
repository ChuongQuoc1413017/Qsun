# title: VQE for the Ising chain
# about: A variational circuit finds the ground-state energy at several fields.
import matplotlib.pyplot as plt
import numpy as np
from Qsun.Qapplication.Qoptimization import VQE, ground_state, transverse_field_ising

fields = np.linspace(0.2, 1.8, 5)
exact, found = [], []
for h in fields:
    hamiltonian = transverse_field_ising(4, J=1.0, h=h)
    vqe = VQE(hamiltonian, n_layers=3, iterations=100, seed=0).run()
    exact.append(ground_state(hamiltonian)[0])
    found.append(vqe.energy_)
    print('h = %.1f: VQE %.3f, exact %.3f' % (h, found[-1], exact[-1]))

plt.figure(figsize=(6, 3.4))
plt.plot(fields, exact, color='#3d6b8f', label='exact')
plt.plot(fields, found, 'o', color='#e07a10', label='VQE, 3 layers')
plt.xlabel('transverse field h')
plt.ylabel('energy')
plt.legend()
plt.show()
