Quantum physics
===============

.. rst-class:: module-line

Package ``Qsun.Qapplication.Qphysics`` · :doc:`API reference </api/physics>` · `Example notebook <https://github.com/ChuongQuoc1413017/Qsun/blob/main/examples/Quantum_Physics_Qsun.ipynb>`__

Differential equations, many-body dynamics, open systems and gauge theories. Each class returns its quantum result next to what you need to check it: an exact or classical solution, the number of qubits and, when a measurement must succeed, its probability.

.. figure:: ../../examples/physics_workflow.png
   :alt: Workflow: physics with Qsun.Qapplication.Qphysics

.. list-table::
   :header-rows: 1

   * - Sub-package
     - Main names
     - Quantum method
   * - ``Qpde``
     - ``WaveEquation``, ``AdvectionEquation``, ``MaxwellEquation``
     - Hamiltonian simulation in the Bell basis; the norm is conserved
   * -
     - ``SchrodingerEquation``
     - Split operator with the quantum Fourier transform
   * -
     - ``HeatEquation``, ``AdvectionDiffusionEquation``, ``LCHS``
     - Linear combination of Hamiltonian simulations
   * -
     - ``PoissonEquation``
     - Quantum Fourier transform, or QSVT
   * -
     - ``BurgersEquation``, ``LatticeBoltzmann``
     - Carleman linearization or Cole–Hopf; linear combination of shifts
   * - ``Qmany_body``
     - ``time_evolution``, ``trotter_circuit``, ``multi_product_expectation``
     - Product and multi-product formulas
   * -
     - ``otoc``, ``scrambling_map``, ``structure_factor``
     - Echoes, one-ancilla interferometry
   * -
     - ``krylov_diagonalization``, ``sample_krylov``
     - KQD and SKQD
   * - ``Qopen_systems``
     - ``LindbladEquation``, ``ThermalPreparation``
     - One ancilla that is reset
   * - ``Qhigh_energy``
     - ``SchwingerModel``, ``Z2GaugeTheory``, ``NeutrinoSystem``
     - Real-time dynamics, ground states

Differential equations
----------------------

A grid with 2ⁿ points per direction needs n qubits. ``n_steps=None`` gives the exact evolution of the grid; an integer runs the circuit.

.. code-block:: python

   import numpy as np
   from Qsun.Qapplication.Qphysics.Qpde import HeatEquation, WaveEquation

   pulse = lambda x: np.exp(-((x - 0.4)/0.08)**2)
   wave = WaveEquation(n_qubits=6, speed=1.0)
   out = wave.solve(pulse, 0.0, t=0.2, n_steps=60)          # initial u and du/dt
   print(out['qubits'], round(out['energy'], 4))
   print(WaveEquation(20).step_cost()['cnot'])              # one time step on 2^20 points

   heat = HeatEquation(4, diffusivity=0.02)
   start = lambda x: 1 + np.sin(2*np.pi*x)
   out = heat.solve(start, t=0.5, n_steps=20)
   print(out['qubits'], round(out['success_probability'], 2))
   print(np.abs(out['u'] - heat.classical(start, 0.5)).max() < 0.002)

.. code-block:: text

   7 7.759
   9120
   12 0.48
   True

Many-body physics
-----------------

Hamiltonians are lists of Pauli terms, as in :doc:`optimization`, so ``transverse_field_ising``, ``heisenberg`` and ``fermi_hubbard`` work directly.

.. code-block:: python

   from Qsun.Qapplication.Qoptimization import ground_state, heisenberg, transverse_field_ising
   from Qsun.Qapplication.Qphysics.Qmany_body import basis_state, otoc, sample_krylov

   H = heisenberg(8)
   result = sample_krylov(H, basis_state('01010101'), dimension=6, shots=300, seed=0)
   print(round(result['energy'], 2), round(ground_state(H)[0], 2), result['dimension'])
   print(round(otoc(transverse_field_ising(6), 'IIIZII', 'XIIIII', t=0.2).real, 3))   # not reached yet

.. code-block:: text

   -13.47 -13.5 61
   1.0

``subspace_ground_state`` accepts bitstrings from any source, for example measured on a device, with up to 62 qubits.

Thermal states and gauge theories
---------------------------------

.. code-block:: python

   from Qsun.Qapplication.Qphysics.Qopen_systems import ThermalPreparation
   from Qsun.Qapplication.Qphysics.Qhigh_energy import SchwingerModel

   cooler = ThermalPreparation(transverse_field_ising(3), beta=1.0, coupling=0.5, sigma=3.0)
   print(cooler.fixed_point()['distance'] < 0.005)          # trace distance to exp(-H)/Z
   model = SchwingerModel(12, mass=0.5, hopping=0.3)
   print(model.static_potential([1, 3, 5, 7])['energy'].round(2))     # flat at the end: the string is broken

.. code-block:: text

   True
   [1.02 2.8  3.08 3.09]

Notes
-----

- **Input and output.** The state holds 2ⁿ values, but reading all of them takes about as many measurements. Loading an arbitrary initial state is also expensive (``load=True`` includes these gates). A quantum advantage needs a simple initial state and a question with a short answer.
- **Finite steps.** A finer grid also needs more time steps: check the convergence by doubling ``n_steps``.
- **Success probability.** LCHS succeeds with probability at most (‖u(T)‖/‖u(0)‖)². It is small when the solution decays, or when ``u`` grows and a shift is needed.
- **Strong nonlinearity.** Carleman linearization is proved to converge only for R < 1 (``BurgersEquation.nonlinearity``). For the related lattice Boltzmann method, `arXiv:2511.13072 <https://arxiv.org/abs/2511.13072>`__ finds no quantum advantage at high Reynolds numbers.
- **Cooling.** The number of cycles depends on the system and can be exponential for hard ones. ``fixed_point()['gap']`` gives the rate for up to 4 qubits.
- **Size.** These are simulations: density matrices go up to 8 qubits, and state vectors to about 20.

References
----------

- Y. Sato et al., Phys. Rev. Research 6, 033246 (2024); P. C. S. Costa et al., Phys. Rev. A 99, 012323 (2019); G. Sharma et al., `arXiv:2604.25229 <https://arxiv.org/abs/2604.25229>`__ (2026).
- D. An, J.-P. Liu, L. Lin, Phys. Rev. Lett. 131, 150603 (2023); D. An, A. M. Childs, L. Lin, Commun. Math. Phys. 407, 19 (2026).
- J.-P. Liu et al., Proc. Natl. Acad. Sci. 118, e2026805118 (2021); C. Sanavio and S. Succi, AVS Quantum Sci. 6, 023802 (2024); Y. Cao et al., New J. Phys. 15, 013021 (2013).
- D. A. Abanin et al., `arXiv:2506.10191 <https://arxiv.org/abs/2506.10191>`__ (2025); N. Yoshioka et al., Nat. Commun. 16, 5014 (2025); J. Yu et al., `arXiv:2501.09702 <https://arxiv.org/abs/2501.09702>`__ (2025); W. Kirby et al., `arXiv:2603.03496 <https://arxiv.org/abs/2603.03496>`__ (2026).
- Z. Ding, Y. Zhan, J. Preskill, L. Lin, Nat. Phys. (2026), `arXiv:2508.05703 <https://arxiv.org/abs/2508.05703>`__; Z. Ding, C.-F. Chen, L. Lin, Phys. Rev. Research 6, 033147 (2024); R. C. Farrell et al., `arXiv:2605.26245 <https://arxiv.org/abs/2605.26245>`__ (2026).
- E. A. Martinez et al., Nature 534, 516 (2016); A. De et al., Nat. Phys. (2026), `arXiv:2410.13815 <https://arxiv.org/abs/2410.13815>`__; S. Grieninger et al., `arXiv:2601.08825 <https://arxiv.org/abs/2601.08825>`__ (2026); B. Hall et al., Phys. Rev. D 104, 063009 (2021).
