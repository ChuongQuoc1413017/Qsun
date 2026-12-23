.. _quantum-optimization-qsunqoptimization:

Quantum optimization
====================

.. rst-class:: module-line

Package ``Qsun.Qapplication.Qoptimization`` · :doc:`API reference </api/optimization>` · `Example notebook <https://github.com/ChuongQuoc1413017/Qsun/blob/main/examples/Quantum_Optimization_Qsun.ipynb>`__ · `Ansätze and mixers <https://github.com/ChuongQuoc1413017/Qsun/blob/main/examples/Quantum_Optimization_Recent_Qsun.ipynb>`__

Variational algorithms, quantum walks and Grover-based search for Hamiltonians and combinatorial problems (QUBO).

+------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------+
| Module                 | Main functions / classes                                                                                                                                | Content                                                                                                        |
+========================+=========================================================================================================================================================+================================================================================================================+
| ``Qhamiltonian``       | ``expectation``, ``ground_state``, ``diagonal``, ``transverse_field_ising``, ``heisenberg``, ``ising_hamiltonian``                                      | Hamiltonians as lists of Pauli terms ``[(coefficient, 'XZI'), ...]``                                           |
+------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------+
| ``Qoptimizers``        | ``parameter_shift_gradient``, ``finite_difference_gradient``, ``adam``, ``gradient_descent``, ``spsa``                                                  | Gradients, optimizers, also ``natural_gradient``, ``rotosolve``, ``bfgs``                                      |
+------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------+
| ``Qvqe``               | ``VQE``, ``hardware_efficient_ansatz``                                                                                                                  | Variational Quantum Eigensolver                                                                                |
+------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------+
| ``Qqubo``              | ``qubo_diagonal``, ``qubo_to_ising``, ``maxcut_qubo``, ``number_partitioning_qubo``, ``brute_force``, ``grover_adaptive_search``, ``quantum_annealing`` | QUBO problems and QUBO-based algorithms                                                                        |
+------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------+
| ``Qqaoa``              | ``QAOA``                                                                                                                                                | Quantum Approximate Optimization Algorithm                                                                     |
+------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------+
| ``Qwalk_optimization`` | ``QWOA``, ``ctqw_complete``, ``ctqw_hypercube``, ``ctqw_cycle``                                                                                         | Quantum Walk Optimization Algorithm, also for constrained problems (walk restricted to the feasible solutions) |
+------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------+
| ``Qansatz``            | ``build_ansatz``, ``hardware_efficient``, ``brickwork``, ``hamiltonian_variational``, ``symmetry_preserving``, ``uccsd``, ``PauliCircuit``              | Ansätze of VQE with exact (adjoint) gradients and metric, operator pools                                       |
+------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------+
| ``Qadapt``             | ``AdaptVQE``                                                                                                                                            | ADAPT-VQE and TETRIS-ADAPT-VQE: the ansatz grows operator by operator                                          |
+------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------+
| ``Qmodels``            | ``fermi_hubbard``, ``hydrogen_molecule``, ``number_operator``                                                                                           | Hamiltonians of electrons (Jordan-Wigner)                                                                      |
+------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------+
| ``Qmixers``            | ``build_mixer``, ``XYMixer``, ``XYBlockMixer``, ``GroverMixer``, ``IndependentSetMixer``, ``WarmStartMixer``, ``dicke_state_circuit``                   | Mixers of QAOA, most of them for constrained problems                                                          |
+------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------+
| ``Qqaoa_variants``     | ``AdaptQAOA``, ``recursive_qaoa``                                                                                                                       | Adaptive mixers, recursive elimination of variables                                                            |
+------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------+
| ``Qpauli_encoding``    | ``PauliCorrelationMaxCut``                                                                                                                              | Max-Cut with many more variables than qubits                                                                   |
+------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------+

.. figure:: ../../examples/optimization_workflow.png
   :class: workflow
   :alt: Workflow of Qsun.Qapplication.Qoptimization

   From a cost function to a solution with ``Qsun.Qapplication.Qoptimization``.

Example
-------

.. code:: python

   from Qsun.Qapplication.Qoptimization import (VQE, transverse_field_ising, ground_state, QAOA, QWOA, maxcut_qubo,
                                                qubo_diagonal, brute_force, grover_adaptive_search, quantum_annealing)

   # VQE: ground state of a 4-qubit transverse-field Ising chain
   hamiltonian = transverse_field_ising(4, J=1.0, h=1.0)
   vqe = VQE(hamiltonian, n_layers=3, iterations=150, seed=0).run()
   print(vqe.energy_, ground_state(hamiltonian)[0])            # -4.744 vs exact -4.759

   # Max-Cut on a 5-node graph as a QUBO
   edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (3, 4), (4, 1)]
   Q = maxcut_qubo(5, edges)
   print(brute_force(Q))                             # optimal cuts and cost -6
   qaoa = QAOA(qubo_diagonal(Q), p=3, iterations=80, seed=0).run()
   print(qaoa.best_bitstring_, qaoa.approximation_ratio_, qaoa.success_probability_)
   qwoa = QWOA(qubo_diagonal(Q), p=3, graph='complete', iterations=80, seed=0).run()
   print(grover_adaptive_search(Q, seed=0)['bitstring'])
   print(quantum_annealing(Q, total_time=50, steps=200)[1:])   # (best bitstring, probability of an optimum)

.. _ansatze-and-mixers:

Ansätze of VQE
--------------

Choose one with ``VQE(hamiltonian, ansatz=name, n_layers=...)``. Without ``ansatz``, VQE uses the hardware-efficient circuit as before.

.. list-table::
   :header-rows: 1
   :widths: 28 42 30

   * - ``ansatz``
     - Circuit
     - Use it for
   * - ``'hardware_efficient'``
     - RY (RZ) rotations and CNOTs
     - any Hamiltonian, short circuits
   * - ``'brickwork'`` [1]_
     - two-qubit blocks on alternating pairs
     - local Hamiltonians
   * - ``'hamiltonian_variational'`` [2]_ [3]_
     - exp(-iθH\ :sub:`k`) for groups of commuting terms of H
     - spin models, few parameters
   * - ``'symmetry_preserving'`` [4]_
     - gates that conserve the number of ones
     - Heisenberg, fixed number of particles
   * - ``'uccsd'`` [5]_
     - single and double excitations (Trotterized)
     - molecules
   * - ``AdaptVQE`` [6]_ [7]_
     - grows by the operator with the largest derivative
     - molecules, Hubbard model, short circuits

.. code:: python

   from Qsun.Qapplication.Qoptimization import VQE, AdaptVQE, heisenberg, hydrogen_molecule, ground_state

   H = heisenberg(4)
   vqe = VQE(H, ansatz='hamiltonian_variational', n_layers=3, optimizer='bfgs', seed=0).run()
   print(vqe.energy_, ground_state(H)[0], vqe.n_params)

   h2 = hydrogen_molecule()                                    # 4 qubits, STO-3G, 0.735 angstrom
   adapt = AdaptVQE(h2, pool='fermionic', n_electrons=2).run()
   print(adapt.energy_, ground_state(h2)[0], len(adapt.operators_))

The optimizers are ``'adam'``, ``'spsa'``, ``'bfgs'``, ``'natural'`` (quantum natural gradient [8]_) and ``'rotosolve'`` [9]_.

Mixers of QAOA
--------------

Choose one with ``QAOA(cost, mixer=name, ...)``. A mixer for constraints starts inside the feasible set and never leaves it, so no penalty term is needed. Without such a mixer, give the invalid bitstrings a finite penalty, larger than the valid costs. ``np.inf`` is accepted too: the objective is then the mean over the valid outcomes, which does not lower the probability of the invalid ones (see ``valid_probability_``).

.. list-table::
   :header-rows: 1
   :widths: 24 46 30

   * - ``mixer``
     - Feasible set
     - Option
   * - ``'x'``
     - all bitstrings (standard QAOA)
     -
   * - ``'multi_angle_x'`` [10]_
     - all bitstrings, one angle per qubit
     -
   * - ``'warm_start'`` [11]_
     - all bitstrings, starts near a classical solution
     - ``relaxed``, ``epsilon``
   * - ``'xy_ring'``, ``'xy_complete'`` [12]_ [13]_
     - exactly k ones, starts in a Dicke state [14]_
     - ``ones=k``
   * - ``'xy_blocks'`` [12]_
     - one-hot blocks (coloring, assignment)
     - ``blocks``
   * - ``'grover'`` [15]_
     - any set
     - ``feasible``
   * - ``'independent_set'`` [12]_
     - independent sets of a graph
     - ``edges``

``QAOA`` also has ``cvar=alpha`` (mean of the best fraction alpha [16]_), ``counterdiabatic=True`` (one more term per layer [17]_; with constraints, only for the mixers ``'xy_ring'`` and ``'xy_complete'``) and ``linear_ramp()`` (fixed angles, no training [18]_). ``AdaptQAOA`` [19]_, ``recursive_qaoa`` [20]_ and ``PauliCorrelationMaxCut`` [21]_ are separate.

.. code:: python

   import numpy as np
   from Qsun.Qapplication.Qoptimization import QAOA, AdaptQAOA, PauliCorrelationMaxCut, qubo_diagonal, recursive_qaoa

   Q = np.random.default_rng(0).normal(size=(6, 6)); Q = Q + Q.T
   cost = qubo_diagonal(Q)
   xy = QAOA(cost, p=3, mixer='xy_ring', ones=3, iterations=80, n_restarts=2, seed=0).run()   # choose 3 of 6
   print(xy.best_bitstring_, xy.success_probability_)
   print(QAOA(cost, p=40).linear_ramp().approximation_ratio_)                                 # no training
   print(AdaptQAOA(cost, max_layers=8).run().success_probability_)
   print(recursive_qaoa(Q, iterations=60, n_restarts=1)['cost'], cost.min())

   W = np.triu(np.random.default_rng(1).random((18, 18)) < 0.3, 1).astype(float); W = W + W.T
   pce = PauliCorrelationMaxCut(W, iterations=60).run()                                       # 18 variables, 4 qubits
   print(pce.n_qubits, pce.cut_, pce.local_search(2000))

.. figure:: ../../examples/optimization_recent_workflow.png
   :class: workflow
   :alt: Workflow of the ansätze and mixers

   From the structure of a problem to an ansatz or a mixer.

.. important::

   These problems are small enough to be solved exactly. The simulations check the algorithms, they do not show a quantum advantage. For Max-Cut with 45 nodes on 6 qubits, a classical local search with 2000 random starts is as good as the Pauli correlation encoding or better.

.. note::

   Since 22 December 2026, the starting angles of ``QAOA`` and ``QWOA`` have the opposite sign for the mixer. Before, the linear ramp led to the *maximum* of the cost, and the optimizer had to repair it. Results with a fixed seed are therefore different from earlier versions, and usually better.

.. _qaoa-gradients:

The gradients of ``QAOA`` and ``QWOA`` are exact: one forward and one backward pass, whatever the number of angles. A mixer of your own can define ``factors()`` to use them; without it, finite differences are used.

``AdaptVQE`` also tests pairs of operators when all the first derivatives are zero (``escape=True``). This solves the two-site Hubbard model with the ``'local'`` pool. For H\ :sub:`2`, the Hartree–Fock state is a true local minimum for this pool: use ``'fermionic'``.

References
----------

.. [1] M. Cerezo et al., Nat. Commun. 12, 1791 (2021). `arXiv:2001.00550 <https://arxiv.org/abs/2001.00550>`__
.. [2] D. Wecker, M. B. Hastings, M. Troyer, Phys. Rev. A 92, 042303 (2015). `arXiv:1507.08969 <https://arxiv.org/abs/1507.08969>`__
.. [3] R. Wiersema et al., PRX Quantum 1, 020319 (2020). `arXiv:2008.02941 <https://arxiv.org/abs/2008.02941>`__
.. [4] B. T. Gard et al., npj Quantum Inf. 6, 10 (2020). `arXiv:1904.10910 <https://arxiv.org/abs/1904.10910>`__
.. [5] J. Romero et al., Quantum Sci. Technol. 4, 014008 (2018). `arXiv:1701.02691 <https://arxiv.org/abs/1701.02691>`__
.. [6] H. R. Grimsley et al., Nat. Commun. 10, 3007 (2019). `arXiv:1812.11173 <https://arxiv.org/abs/1812.11173>`__
.. [7] P. G. Anastasiou et al., Phys. Rev. Research 6, 013254 (2024). `arXiv:2209.10562 <https://arxiv.org/abs/2209.10562>`__
.. [8] J. Stokes et al., Quantum 4, 269 (2020). `arXiv:1909.02108 <https://arxiv.org/abs/1909.02108>`__
.. [9] M. Ostaszewski, E. Grant, M. Benedetti, Quantum 5, 391 (2021). `arXiv:1905.09692 <https://arxiv.org/abs/1905.09692>`__
.. [10] R. Herrman et al., Sci. Rep. 12, 6781 (2022). `arXiv:2109.11455 <https://arxiv.org/abs/2109.11455>`__
.. [11] D. J. Egger, J. Mareček, S. Woerner, Quantum 5, 479 (2021). `arXiv:2009.10095 <https://arxiv.org/abs/2009.10095>`__
.. [12] S. Hadfield et al., Algorithms 12, 34 (2019). `arXiv:1709.03489 <https://arxiv.org/abs/1709.03489>`__
.. [13] Z. Wang et al., Phys. Rev. A 101, 012320 (2020). `arXiv:1904.09314 <https://arxiv.org/abs/1904.09314>`__
.. [14] A. Bärtschi, S. Eidenbenz, FCT 2019. `arXiv:1904.07358 <https://arxiv.org/abs/1904.07358>`__
.. [15] A. Bärtschi, S. Eidenbenz, IEEE QCE 2020. `arXiv:2006.00354 <https://arxiv.org/abs/2006.00354>`__
.. [16] P. K. Barkoutsos et al., Quantum 4, 256 (2020). `arXiv:1907.04769 <https://arxiv.org/abs/1907.04769>`__
.. [17] P. Chandarana et al., Phys. Rev. Research 4, 013141 (2022). `arXiv:2107.02789 <https://arxiv.org/abs/2107.02789>`__; J. Falla, I. Safro (2026). `arXiv:2605.06858 <https://arxiv.org/abs/2605.06858>`__
.. [18] J. A. Montañez-Barrera, K. Michielsen, npj Quantum Inf. 11, 131 (2025). `arXiv:2405.09169 <https://arxiv.org/abs/2405.09169>`__
.. [19] L. Zhu et al., Phys. Rev. Research 4, 033029 (2022). `arXiv:2005.10258 <https://arxiv.org/abs/2005.10258>`__
.. [20] S. Bravyi et al., Phys. Rev. Lett. 125, 260505 (2020). `arXiv:1910.08980 <https://arxiv.org/abs/1910.08980>`__
.. [21] M. Sciorilli et al., Nat. Commun. 16, 476 (2025). `arXiv:2401.09421 <https://arxiv.org/abs/2401.09421>`__
