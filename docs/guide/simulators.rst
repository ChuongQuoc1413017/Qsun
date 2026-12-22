.. _simulators-qsunqsimulator:

Simulators
==========

.. rst-class:: module-line

Package ``Qsun.Qsimulator`` · :doc:`API reference </api/simulator>`

A state vector needs 16·2ⁿ bytes, so it stops at about 30 qubits. Many circuits have structure that a different simulator can exploit. ``Qsimulator`` provides fourteen simulators behind the same interface, and ``simulate`` picks the cheapest one for each circuit.

General methods
---------------

These methods give every output: amplitudes, probabilities, samples and expectation values.

+------------------+-----------------------------------------------+-----------------------------------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------------------------------------------+
| Method           | Class                                         | Best for                                                                                      | Cost                                                                                                                                                |
+==================+===============================================+===============================================================================================+=====================================================================================================================================================+
| ``state_vector`` | ``StateVectorSimulator``                      | any circuit up to about 30 qubits                                                             | 16·2ⁿ bytes, ~2ⁿ operations per gate                                                                                                                |
+------------------+-----------------------------------------------+-----------------------------------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------------------------------------------+
| ``stabilizer``   | ``CliffordTSimulator(n, clifford_only=True)`` | Clifford circuits (H, S, CNOT, CZ, SWAP, iSWAP, Paulis, rotations by multiples of π/2), any n | O(n) per gate (Gottesman–Knill)                                                                                                                     |
+------------------+-----------------------------------------------+-----------------------------------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------------------------------------------+
| ``clifford_t``   | ``CliffordTSimulator``                        | Clifford circuits with a few T gates or other small non-Clifford gates, any n                 | the state is Σ c_b Q_b \|S⟩: Pauli operators on one stabilizer state; each T doubles the number of terms (≤ 2ᵗ), and Clifford gates never add terms |
+------------------+-----------------------------------------------+-----------------------------------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------------------------------------------+
| ``mps``          | ``MPSSimulator``                              | low-entanglement circuits (shallow, 1D, product-like), hundreds of qubits                     | O(n χ²) memory and O(χ³) per gate for bond dimension χ; truncation with ``max_bond`` and ``cutoff``                                                 |
+------------------+-----------------------------------------------+-----------------------------------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------------------------------------------+
| ``sparse``       | ``SparseSimulator``                           | nearly classical circuits (reversible arithmetic, oracles, few Hadamards), up to 62 qubits    | O(number of non-zero amplitudes) per gate                                                                                                           |
+------------------+-----------------------------------------------+-----------------------------------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------------------------------------------+

Specialized methods
-------------------

These methods use more particular structure, or compute some outputs only. ``decision_diagram`` and ``reversible`` also give every output.

+-------------------------+---------------------------------+---------------------------------------------------------------------------------+-----------------------------------------------------------------+
| Method                  | Class                           | Best for                                                                        | Limits                                                          |
+=========================+=================================+=================================================================================+=================================================================+
| ``tensor_network``      | ``TensorNetworkSimulator``      | a few amplitudes, or local expectation values, of shallow circuits on any graph | exponential in the contraction width; slicing with ``max_size`` |
+-------------------------+---------------------------------+---------------------------------------------------------------------------------+-----------------------------------------------------------------+
| ``decision_diagram``    | ``DecisionDiagramSimulator``    | states with repeated structure (GHZ, W, arithmetic), any n                      | the number of nodes is not known in advance                     |
+-------------------------+---------------------------------+---------------------------------------------------------------------------------+-----------------------------------------------------------------+
| ``feynman``             | ``FeynmanSimulator``            | amplitudes of circuits with few branching gates, little memory                  | 2^(number of branching gates) paths                             |
+-------------------------+---------------------------------+---------------------------------------------------------------------------------+-----------------------------------------------------------------+
| ``schrodinger_feynman`` | ``SchrodingerFeynmanSimulator`` | two halves joined by few gates                                                  | exponential in the gates across the cut; only on request        |
+-------------------------+---------------------------------+---------------------------------------------------------------------------------+-----------------------------------------------------------------+
| ``pauli_propagation``   | ``PauliPropagationSimulator``   | expectation values, also with noise; truncation with a rigorous error bound     | expectation values only                                         |
+-------------------------+---------------------------------+---------------------------------------------------------------------------------+-----------------------------------------------------------------+
| ``matchgate``           | ``MatchgateSimulator``          | free fermions: RZ, iSWAP, exp(iθXX) … on neighbouring qubits, any n             | nearest-neighbour matchgates and X gates only                   |
+-------------------------+---------------------------------+---------------------------------------------------------------------------------+-----------------------------------------------------------------+
| ``reversible``          | ``ReversibleSimulator``         | classical reversible circuits (X, CNOT, Toffoli, phases), any n                 | no superposition                                                |
+-------------------------+---------------------------------+---------------------------------------------------------------------------------+-----------------------------------------------------------------+

Two more methods are never chosen by ``'auto'``, because their results are not exact:

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Method
     - Idea
     - Limit
   * - ``quasi_probability``
     - Monte Carlo over the Pauli paths of an observable: any gate on at most 4 qubits, any noise, any number of qubits. Gives a standard error (``stderr``)
     - the cost grows with ``negativity_bound``², which doubles with every T gate
   * - ``neural_network``
     - the state is a restricted Boltzmann machine; diagonal gates are exact, the others are trained one by one. Reports ``fidelity_estimate`` and ``fidelity_bound``
     - a heuristic; slower than the state vector for small n, and random deep circuits need many hidden units

Example
-------

.. code:: python

   from Qsun.Qgates import H, CNOT, T
   from Qsun.Qsimulator import Circuit, simulate

   c = Circuit(300)                     # lazy: only the gate list is stored
   H(c, 0)                              # the usual Qsun gates record on it
   for q in range(299):
       CNOT(c, q, q + 1)
   T(c, 0)

   result = simulate(c)                 # method='auto': cheapest exact simulator from Qanalysis.simulation_cost
   print(result.chosen_method)          # 'mps': bond dimension 2 (clifford_t, with 2 stabilizer terms, is close)
   print(result.expectation('X'*300))   # 0.7071... = cos(pi/4)
   print(result.sample(5, seed=0))      # (['000...0', '111...1'], counts)
   print({m: v['operations'] for m, v in result.cost['methods'].items() if v.get('applicable')})

   mps = simulate(c, 'mps', max_bond=64) # force a method; every result has amplitude, probability, sample,
   print(mps.bond_dimensions()[:5])      # expectation, statevector (small n) and its own diagnostics

Tasks, noise and compilation
----------------------------

.. code:: python

   simulate(c, task='amplitude')        # only what is needed: 'amplitude', 'probability', 'sample', 'expectation'
   simulate(c, optimize=True)           # compile first (Qsun.Qcompiler); same state up to a global phase

   from Qsun.Qnoise import NoiseModel, depolarizing
   model = NoiseModel().add_all_qubit_error(depolarizing(0.01), ['all'])
   noisy = simulate(c, noise=model)     # every gate is followed by its errors
   print(noisy.chosen_method, noisy.expectation('Z'*300))

A circuit made with ``Qubit(n, noise=model)`` is simulated with its own noise model. ``simulate(Circuit.from_wavefunction(circuit))`` runs only its gates, without noise.

With ``task=None`` only the methods that give every output are compared. With a noise model these simulators are used:

+-----------------------+-------------------------------+--------------------------------------------------------------------------+
| Method                | Class                         | Description                                                              |
+=======================+===============================+==========================================================================+
| ``density_matrix``    | ``DensityMatrixSimulator``    | exact, 4ⁿ numbers                                                        |
+-----------------------+-------------------------------+--------------------------------------------------------------------------+
| ``low_rank``          | ``LowRankSimulator``          | ρ = LL†, exact or truncated (``max_rank``) with a trace-norm error bound |
+-----------------------+-------------------------------+--------------------------------------------------------------------------+
| ``pauli_frame``       | ``PauliFrameSimulator``       | Clifford circuits with Pauli noise, thousands of shots at once, any n    |
+-----------------------+-------------------------------+--------------------------------------------------------------------------+
| ``trajectories``      | ``TrajectorySimulator``       | average over random pure states, with its standard error                 |
+-----------------------+-------------------------------+--------------------------------------------------------------------------+
| ``pauli_propagation`` | ``PauliPropagationSimulator`` | expectation values in the Heisenberg picture                             |
+-----------------------+-------------------------------+--------------------------------------------------------------------------+

An output that a simulator does not support natively is computed from the state vector for at most 20 qubits, and raises ``NotImplementedError`` above.

Notes
-----

- **Choosing a method.** ``Qanalysis.simulation_cost(circuit)`` now estimates the memory and number of operations of every simulator from the gate log alone, before anything is simulated. It works on a lazy ``Circuit`` or on a circuit already run. It uses:

  - whether each gate is Clifford, from its matrix;
  - the number of Pauli terms of each non-Clifford gate;
  - an operator-Schmidt-rank bound on the MPS bond dimension across every cut;
  - the growth of the number of non-zero amplitudes.

  ``cheapest_method`` is the cheapest exact method that fits in ``max_memory``. ``cheapest_any_method`` also allows a truncated MPS. These are upper bounds: interference can make the real cost lower.

- **Lazy circuits.** A gate called on a ``Circuit`` is written to its log in the same format as on a real circuit, so drawings, ``circuit_resources`` and ``Qnoise`` work on it. ``Circuit.from_wavefunction(circuit)`` copies the log of a circuit that was already built. Functions that read amplitudes directly (for example Grover's ``phase_oracle``) need a real state vector.

- **Global phase.** The stabilizer and Clifford+T simulators are exact up to a global phase. Clifford+T sampling enumerates the support of the state, so it is limited when the support is huge; amplitudes and Pauli expectations work for any n.

- **Reviews of these methods.** Xu et al., Sci. Bull. 70, 4104 (2025) and Young, Scese, Ebnenasir, arXiv:2311.16505 (2023). Neural-network states and quasi-probability methods are not implemented.

- **Cost of the recording hook.** Gates on ordinary circuits are about 0.25 µs slower per call (about 6% on 4 qubits), because each one checks whether its circuit is lazy.
