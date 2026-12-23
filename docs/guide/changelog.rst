Changelog
=========

Qsun 2.0.0 (December 2026)
--------------------------

25 December 2026: Qsun Online
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

`Qsun Online <https://chuongquoc1413017.github.io/Qsun/online/>`__ runs Qsun in the browser, without installation (:doc:`guide <online>`): a circuit composer with noise, steps, plots against an angle, OpenQASM import and circuit optimization; a Python editor with examples; and 15 of the example notebooks. The composer can play a circuit: the bars, their phases and the Bloch vectors follow the exact state while each gate is applied. The animations stop when nothing moves, and most of them are switched off when the system asks for less motion.

Fixes found by running the test suite in the browser, where the integers of NumPy have 32 bits:

- ``query_complexity`` with a NumPy integer: ``2**n`` overflowed without an error, from 63 qubits on a computer (1 instead of 5.9·10²⁰ classical queries for Deutsch–Jozsa with 70 qubits). **Such results must be computed again.** Python integers were right.
- ``query_complexity('grover')`` computes the number of iterations directly. Before, it tried about √N values, which did not finish for large n.
- Delivery times in quantum networks (``delivery_noise``, ``optimize_placement``) stopped with a ``TypeError`` on systems with 32-bit integers.

23 December 2026: fixes from a review of all the packages
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Wrong results without an error. **Results of these kinds must be computed again:**

- Numba backend, 12 qubits or more: rotations below about 2·10⁻⁵ were dropped by the gate fusion (for example many small time steps). Trajectories of a noise model dropped such small coherent errors on all backends.
- ``simulate`` with the state vector ignored an angle given as a JAX value or a 0-d NumPy array. ``to_qasm`` and ``density_matrix`` stopped with an error. Such angles are now stored as numbers.
- ``simulate(exact=True)`` could return a truncated matrix product state for large circuits. It now raises ``MemoryError``; ``exact=False`` accepts the approximation. The sparse simulator is no longer chosen above ``max_terms``.
- ``SchrodingerisedOption.quantum_price`` did not agree with the price of its own grid for large volatilities. The evolution is refined, and a warning is given when that is not enough, or when the grid is too coarse for the volatility.
- Error correction with erasures: the decoder corrected at most one other error. It now finds a correction with the fewest errors for every syndrome. Codes of larger distance were decoded wrongly; for the Steane and Shor codes the error rates change by about 1 %.
- ``NoiseModel``: the gates can be given as one string, such as ``'CX'`` or ``'all'``. Before, this gave no noise.

Other fixes:

- Direct delivery in networks (``mode='direct'`` in ``delivery_noise``, ``block_error_rate`` and ``optimize_placement``): the losses and the noise are the ones of the routes whose failures are counted. Before, they were the ones of the best routes, so the error rate was too low when the routes differ (0.12 instead of 0.52 with a long detour). **Such results must be computed again.**
- Machine learning: targets given as a column ``(n, 1)`` are flattened. Before, the training and the scores of most models were wrong with them.
- ``simulate``, ``density_matrix``, ``to_qasm`` and ``compile_circuit`` warn when a measurement or a reset has changed the state of the circuit: the gate log does not contain it.
- ``QuantumNetwork.add_node`` and ``add_edge`` keep the attributes that are not given when they update a node or a link.
- ``calibrate_extraction`` has a term ``D`` for the circuits where one fault is enough (``'bare'``, repetition codes). ``optimize_placement`` checks ``initial``, and ``circuit_logical_error_rate`` checks ``ancilla_nodes``.
- ``SchrodingerisedOption`` with a local volatility: no flow through the ends of the grid, and the volatility is frozen at very low prices. ``quantum_greeks``: right vega for a volatility below 0.05.
- ``fidelity_test`` and ``direct_fidelity_estimation`` check the stabilizers against the target, ``shadow_expectation`` checks the Pauli string, and ``order_finding`` never returns a multiple of the order.
- Lazy circuits accept the names of the arguments: ``CNOT(c, control=0, target=1)``.
- Core: OpenQASM programs with ``reset`` after ``measure``, ``bit a = measure q[0];`` and custom gates with a name such as ``xgate``; ``collapse_one`` for states that are not exactly normalized; qubit indices of type ``np.int8``.
- Misspelled options raise an error instead of selecting another method: ``repetition_code`` (``'Bit'`` gave the phase-flip code), ``qubit_pauli_noise``, ``route_sampling``, ``functional_sampling``, ``XYMixer``, ``QSVC``, ``barren_plateau_scan`` and ``fidelity_test``.
- Networks and encodings: ``purification_rounds`` rejects unknown protocols, ``expected_time`` for links of a few centimetres, ``functional_sampling`` with large objectives, ``route_objective`` with equal terminals. ``jax.grad`` of ``Mottonen_encode`` and ``load_vector`` is right with zeros in the data (it was NaN), ``MPSLoader.fidelity`` compares with the given data, and ``dense_encode`` rejects an odd number of features.
- Compiler: correct circuits are no longer rejected on a device with spare qubits, the basis ``'clifford+t'`` also rewrites gates given as matrices, ``approximate_rz`` works for very large angles, and ``absorb_swaps`` does not increase the cost.
- Verification: ``circuit_equivalence`` counts the small rotations that the exact methods round, so many of them no longer pass as equal, and it rejects circuits of different sizes with every method. ``cross_check`` compares both the gates of the circuit and the exported program with Qiskit. ``samples_to_distinguish`` holds for a threshold at the midpoint, not for a majority vote.
- Analysis and data: ``expressibility`` of circuits with few different states (0 instead of 12.95), ``stabilizer_renyi_entropy(alpha=0)``, ``contains`` for operators with small coefficients, ``encode_dataset`` with fewer samples than qubits, distances of data with a very large offset.
- Algorithms and learning: ``hhl`` and ``qsvt_linear_solver`` for matrices with very small entries, optimal solutions of costs with a large offset or a small scale, ``converged_`` of ``AdaptVQE``, a warning when the support vector machine does not converge.
- Physics: complex data in the heat, advection–diffusion, wave and Maxwell equations, ``krylov_diagonalization`` with few shots, ``structure_factor`` for states that are not eigenstates, a negative ``shift`` in ``LCHS``.
- Finance: ``reference_price`` of digital Heston options (it was the price of a put), and Heston prices with the exact conditional moments of every step (mean error 0.02 instead of 0.2 for 150 random options with 4 steps); ``quantum_greeks`` with 2 or 3 qubits; a second ``fit`` of ``QuantumOneClassSVM``; ``rank_transform`` with equal values; the CVaR of ``nested_monte_carlo``; dates such as ``2024-10-1`` in ``load_prices``; the default penalty of ``ETFOptimizer`` (its answers respect the constraints when that is possible); ``gauss_hermite`` with 9 qubits or more.

23 December 2026: fixes from a bug report
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- ``QAOA`` and ``QWOA`` with infinite costs (invalid bitstrings) minimize the mean cost of the valid outcomes, also with ``cvar`` and in ``linear_ramp``. Before, an invalid bitstring counted as a cost of 0, so the probability moved there. **Results with infinite costs must be computed again.** The new attribute ``valid_probability_`` gives the probability of the valid bitstrings. To lower the probability of the invalid ones, a finite penalty works better than an infinite cost. Costs equal to ``NaN`` or ``-inf`` raise an error, and so does an infinite cost in ``AdaptQAOA``.
- ``QAOA(counterdiabatic=True)`` raises an error with the mixers ``'xy_blocks'``, ``'grover'`` and ``'independent_set'``: the extra term broke their constraints.
- ``SchrodingerisedOption``: the price grid covers the drift, and it is widened for a local volatility that grows away from ``S0``. Before, a price could be very wrong when the drift is large compared with the volatility (0.14 instead of 18.13 for r = 0.1, sigma = 0.02, T = 2) or with a local volatility (4.37 instead of 7.6 in one test). **Such results must be computed again.** Other prices change slightly.
- ``quantum_greeks`` gives the right rho for a negative rate. Before, the sign could be wrong for a long maturity.
- ``QuantumOneClassSVM.predict`` no longer flags the training points on the boundary: at most a fraction ``nu`` of them.
- ``brickwork`` has RZ gates on one qubit too, so ``Variational_encode`` and ``VQE(ansatz='brickwork')`` reach complex states of one qubit.
- ``PauliCorrelationMaxCut`` accepts a matrix given as nested lists. Before, it was read as a list of edges.
- ``compile_circuit(basis='clifford+t')`` leaves no RX, RY or RZ gate.
- ``cross_check`` runs the gates of Qsun. Before, it used the matrices of the gate log, so it could not see a mistake in a gate.
- ``ctqw_complete`` with JAX counts a repeated feasible state once and rejects invalid indices. On all backends, a state given by a negative and by a positive index counts once.

22 December 2026: compiler, new simulators, equivalence checking
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- New sub-package ``Qsun.Qcompiler`` (``compile_circuit``): commutation-aware cancellation, phase folding, KAK resynthesis of two-qubit blocks, Clifford resynthesis, quantum Shannon decomposition, Clifford+T approximation, variational compilation, and SABRE mapping to a coupling graph.
- New simulators in ``Qsun.Qsimulator``: tensor network, decision diagram, Feynman, Schrödinger–Feynman, Pauli propagation, matchgate and reversible, and for noisy circuits density matrix, low rank, Pauli frames and trajectories. ``simulate`` has the new arguments ``task``, ``noise`` and ``optimize``. New ``Circuit.inverse()`` and ``Circuit.to_wavefunction()``.
- ``Qverify.circuit_equivalence`` has the new methods ``'auto'``, ``'stabilizer'``, ``'path_sum'``, ``'decision_diagram'`` and ``'rewriting'`` for larger circuits, and the arguments ``epsilon`` (approximate equivalence) and ``zero_input``. ``circuit_unitary`` applies a gate log to all the columns at once.
- Fixes from a new test campaign:

  - ``YZ_CX_encode``, ``HZY_CZ_encode``, ``Chebyshev_encode`` and ``ParamZFeatureMap_encode`` without ``params`` use the same parameters at every call. Before, every sample got other random parameters, so quantum kernels with these encodings were wrong. **Results obtained this way must be computed again.** Pass ``params`` to choose the angles.
  - ``compile_circuit`` with ``basis='cx'`` or ``'clifford+t'`` no longer leaves SWAP gates.
  - The confidence level of VaR and CVaR must be between 0 and 1. Before, ``var(95)`` returned the smallest loss.
  - ``simulate(circuit)`` uses the noise model of a circuit made with ``Qubit(n, noise=model)``, and ``Circuit.copy`` keeps it. ``Circuit.from_wavefunction(circuit)`` gives the ideal circuit.
  - Invalid inputs raise an error instead of giving ``NaN`` or a wrong value: angles that are not finite, matrices that are not unitary in ``Unitary``, readout errors outside [0, 1], bitstrings with other characters than 0 and 1, negative market parameters, and data that ``amplitude_encode`` or ``unit_encode`` cannot encode.
  - ``returns_from_prices`` accepts one asset.
  - ``repetition_code(n, 'phase')`` corrects Z errors. Before, the decoder answered a Z error with Y, which is a logical error: 2.97% instead of 0.03% for 3 qubits with 1% of Z errors. **Results with this code must be computed again.** For the other codes only the choice between equally likely corrections changes, so results with a fixed seed can change slightly.
  - ``density_matrix``, ``circuit_choi``, ``Circuit.to_wavefunction`` and ``from_qasm(lazy=True, noise=model)`` also use the noise model of the circuit. ``density_matrix(circuit, NoiseModel())`` gives the ideal state.
  - ``StabilizerCode`` needs n - 1 independent stabilizers, and ``logical_error_rate`` rejects invalid probabilities.
  - ``Unitary``, ``Diagonal`` and ``Permutation`` store a copy of the array. Before, changing the array after the gate also changed the gate in the log, so ``simulate`` and ``density_matrix`` gave wrong results when one array was used for several gates. Copies of a lazy ``Circuit`` no longer share their gates.
  - ``simulate`` no longer stops with an error for a ``Diagonal`` gate equal to a string of Z.
  - ``fidelity_test(method='dfe')`` uses an interval of ± ``epsilon`` (before: ± 2 ``epsilon``, which rejected more than half of the perfect states with the default options) and 4 times more shots. ``direct_fidelity_estimation`` is about 60 times faster; its results with a fixed seed change.
  - The complexity measures of ``Qdata.Classical`` based on distances and mutual information reject NaN and infinite data.
  - ``simulate``, ``simulation_cost`` and the decision diagrams accept Grover circuits (``diffusion``), also with noise. The compiler accepts a diffusion on one qubit.
  - Clifford+T compilation is much faster for ``epsilon`` between about 5·10⁻⁴ and 2·10⁻² per gate: 0.01 s instead of several seconds for a rotation, with about 3 % more T gates.
  - ``style='ascii'`` drawings contain only ASCII characters.
  - ``simulate`` chooses the method at once for circuits with a gate on 7 qubits or more (before: 10 s for 9 qubits, minutes for 10).
  - ``QuantumNetwork.add_edge`` rejects negative lengths and invalid probabilities, and different nodes with the same text, such as ``1`` and ``'1'``, are no longer confused.

- ``simulation_cost`` no longer raises ``OverflowError`` for more than about 1000 qubits.
- Fixes: ``circuit_equivalence`` no longer accepts slightly different circuits with ``'rewriting'`` and ``'decision_diagram'``, and ``compile_circuit`` no longer rounds gates that are close to Clifford gates. ``zyz_angles`` is accurate for almost diagonal gates. The memory of the Schrödinger–Feynman simulator is bounded, and cost estimates of large dense circuits no longer overflow.
- Compiler: Clifford+T approximation with the Ross–Selinger algorithm (42 T gates instead of about 500 for a Z rotation at 10⁻⁴, in about 10 ms), ``absorb_swaps=True``, and gates with several controls without extra qubits.
- Simulators: ``'quasi_probability'`` and ``'neural_network'``. Every simulator accepts a list of bitstrings in ``amplitude``.
- Verification: ``circuit_equivalence(method='random')`` compares distances. Before, it compared fidelities and accepted circuits that differed by angles up to about 10⁻⁴. ``result.estimate`` is now this distance.
- Optimization: exact gradients for ``QAOA`` and ``QWOA`` (same results, 2 to 25 times faster in our tests), counterdiabatic term for more than 10 qubits, and an escape from stationary points in ``AdaptVQE``.
- Encodings: ``MPSLoader`` for smooth functions and tensors on many qubits, JAX support in ``Mottonen_encode`` and ``FRQI_encode``.
- Finance: ``HestonOption``, ``MultiAssetOption``, ``DerivativePortfolioRisk``, CSV loaders, and the notebook ``Quantum_Finance_Advanced_Qsun`` with tests on real data, including 284,807 credit-card transactions (``examples/fraud_study.py``). Iterative amplitude estimation no longer builds a dense matrix (17 GB for 15 qubits).
- Website: lists of parameters in the API pages, larger images in the example gallery.
- New sub-package ``Qsun.Qapplication.Qphysics``, checked against exact solutions and classical solvers:

  - ``Qpde``: wave, advection, Maxwell and Schrödinger equations by Hamiltonian simulation, heat and advection–diffusion by LCHS, Poisson, Burgers (Carleman, Cole–Hopf), and a lattice Boltzmann method.
  - ``Qmany_body``: time evolution, multi-product formulas, out-of-time-order correlators, dynamical structure factors, and Krylov and sample-based Krylov diagonalization.
  - ``Qopen_systems``: Lindblad equation with one reset ancilla, thermal and ground states with one bath qubit.
  - ``Qhigh_energy``: Schwinger model, Z2 gauge theory, collective neutrino oscillations.
  - New guide page and example notebook ``Quantum_Physics_Qsun``.

- ``Qsun.Qencodes`` is now a sub-package, with the same import path and the earlier functions unchanged:

  - Amplitude encoding with gates: ``Mottonen_encode``, ``Sparse_encode``, ``Superposition_encode``, ``MPS_encode``, ``Fourier_encode``, ``Variational_encode`` and ``ClusterEncoder``.
  - Images: ``QPIE_encode``, ``FRQI_encode`` (with compression) and ``NEQR_encode``, with their decoders.
  - Feature maps ``Pauli_encode``, ``Heisenberg_encode`` and ``Basis_encode``; ``ReuploadingRegressor`` with fixed or trainable frequencies.
  - ``encoding_fidelity``, ``encoding_cost``, ``encoding_concentration``, ``accessible_frequencies`` and ``fourier_coefficients``.
  - New guide page and example notebook ``Quantum_Encoding_Qsun``.

- New ansätze and mixers in ``Qoptimization``, checked against exact values:

  - VQE: ``ansatz='brickwork'``, ``'hamiltonian_variational'``, ``'symmetry_preserving'`` or ``'uccsd'`` with exact gradients, ``AdaptVQE`` (also TETRIS), the optimizers ``'bfgs'``, ``'natural'`` and ``'rotosolve'``, the Fermi-Hubbard chain and the hydrogen molecule.
  - QAOA: the mixers ``'multi_angle_x'``, ``'warm_start'``, ``'xy_ring'``, ``'xy_complete'``, ``'xy_blocks'``, ``'grover'`` and ``'independent_set'``, CVaR objective, counterdiabatic term, ``linear_ramp``, ``AdaptQAOA``, ``recursive_qaoa``, ``PauliCorrelationMaxCut``.
  - Fix: the starting angles of ``QAOA`` and ``QWOA`` led to the maximum of the cost (wrong sign for the mixer). The results with a fixed seed change.
  - New example notebook ``Quantum_Optimization_Recent_Qsun``.

- New models in ``Qml``, compared with classical baselines: projected and trainable quantum kernels with the geometric difference, ``QCNN``, ``QuantumGraphClassifier`` (permutation-equivariant) and ``IQPGenerativeModel`` (trained classically). New example notebook ``Quantum_ML_Recent_Qsun``.
- New methods in ``Qfinance``, checked against classical references:

  - Options: payoffs by quantum signal processing, local volatility by Schrödingerisation, Asian, lookback, barrier and Bermudan options, Greeks by quantum gradients.
  - ``CVaROptimizer`` (quantum subgradients) and ``ETFOptimizer`` (sampling-based CVaR-VQA with local search).
  - New sub-packages ``Qgenerative`` (quantum copulas), ``Qfraud_detection`` (quantum one-class SVM) and ``Qforecasting`` (volatility with a quantum reservoir).
  - New example notebook ``Quantum_Finance_Recent_Qsun``.

- New structure: ``Qalgorithm`` (before: ``Qalgorithms``), ``Qoptimization``, ``Qml`` and ``Qfinance`` are now in ``Qsun.Qapplication``; ``Qanalysis``, ``Qverify`` and ``Qdata`` are now in ``Qsun.Qperformance``. The old import paths still work, with a ``DeprecationWarning``. The entries below use the old names.
- New documentation website: quickstart, grouped navigation, example gallery, one API page per sub-package, dark mode figures.

10 December 2026: Lie algebras, network tomography
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- New module ``Qsun.Qanalysis.Qlie_algebra`` (dynamical Lie algebras of parameterized circuits):

  - ``lie_bracket``, ``lie_closure`` and ``DynamicalLieAlgebra``: exact Pauli algebra on bit masks, closure by nested commutators with the generators, Pauli-string bases for any number of qubits.
  - Structure: dimension, controllability (su(2^n)), center, simple ideals with their rank and name (su, so, sp, exceptional), g-purity.
  - ``lie_algebraic_variance``: variance of deep circuits from the DLA (Ragone et al. 2024), with a flag when it is exact. ``dla_circuit`` builds the circuit, to check the prediction by sampling.
  - ``ansatz_generators`` (TFIM, XY, Heisenberg, hardware-efficient, QAOA, multi-angle QAOA) and ``dla_scan`` (polynomial or exponential growth).
  - 6 regression tests against dense matrices, known DLAs (so(2n), u(n), su(2^n), SU(2) symmetry) and sampled variances.

- New module ``Qsun.Qnetwork.Qtomography`` (partial-access tomography of network graph states):

  - Region views: ``region_stabilizers``, ``same_region_view``, ``fiber_size`` and ``hidden_links`` describe exactly what an observer holding some nodes sees, with GF(2) linear algebra (no state vector).
  - k-views: ``k_view_twin`` finds a different network with the same k-node reduced states (exact). ``identification_bound`` is a proved bound, at most floor(2n/3), and ``two_hub_network`` builds networks that need floor(2n/3)-node regions.
  - Finite copies: ``sample_region`` (exact stabilizer sampler, optional noisy links from the networks' Werner parameters), ``learn_region``, ``copies_needed``, ``identification_copies`` and ``identify_network`` (graph-aware bases: O(Δ² log n) copies per observer without noise).
  - Link tomography: ``link_design_matrix``, ``link_identifiable``, ``estimate_link`` and ``estimate_links`` (Werner parameters from graph-state marginals).
  - 9 regression tests against Qsun reduced states, exact noisy density matrices and brute force.

9 December 2026: fixes in networks, OpenQASM and verification
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- ``subnetwork(mode='contracted')`` keeps a hidden route that is better than a direct link, so best-route fidelities equal the original network's.
- ``RepeaterChain.expected_time`` sums until convergence. It stopped after 10⁶ slots, so 600 km with 2 links gave 2634 s instead of 5625 s.
- ``random_walk`` no longer crashes when it takes every node, and it jumps to a new start only when it is stuck.
- ``snowball`` and ``functional_sampling`` return exactly ``n_nodes`` nodes. ``functional_sampling`` removes repeated start nodes and rejects a start longer than the budget. Every sampler accepts ``n_nodes = 0``, also on an empty network.
- ``route_objective`` recomputes the original fidelities when the network changes.
- ``random_edge`` picks either end of the last link.
- The normalized Laplacian gives eigenvalue 0 to isolated nodes.
- ``shortest_path`` breaks ties the same way in every run, whatever the hash seed.
- OpenQASM:

  - Parameters named ``lambda`` (or any Python keyword) are read correctly.
  - Built-in gates check their number of parameters and qubits.
  - A register declared twice is an error.

- The classical-shadow test with ``bound='empirical'`` centres its interval on the mean. Coverage was 91% instead of 95%.
- ``circuit_equivalence`` rejects non-unitary implementations.
- ``ghz_witness`` no longer certifies separable states with fidelity exactly 1/2.
- ``verify_grover`` counts repeated marked items once.
- ``cross_check`` replays the gate log from \|0...0⟩.
- ``stabilizer_test`` requires n independent generators.
- ``measure_pauli`` checks the Pauli string.
- Density matrices must be Hermitian with trace 1.
- Tolerances, ε and δ are checked.

8 December 2026: quantum networks, verification, OpenQASM
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- New sub-package ``Qsun.Qnetwork``:

  - Quantum networks: nodes, links and topologies, with a NetworkX bridge.
  - Protocols: teleportation, swapping, BBPSSW and DEJMPS purification, memory decoherence.
  - Routing and repeater chains, with cutoffs and nested purification.
  - Network QEC: stabilizer codes, lookup decoder, Pauli-frame and state-vector simulation, erasures, noisy syndromes, distributed qubits.
  - Network sampling: classical and quantum-aware samplers, induced and contracted sub-networks.
  - Graph states, quantum walks and preservation metrics.

- New sub-package ``Qsun.Qverify``:

  - Exact state, circuit and channel verification.
  - Hoare triples and runtime assertions.
  - Statistical verification: direct fidelity estimation, stabilizer testing, classical shadows, hypothesis and distribution tests.
  - Diamond distance (exact for unitaries and Pauli channels).
  - Algorithm specifications, cross-entropy benchmarking.
  - Benchmarking of verifiers and cross-check with Qiskit.

- New module ``Qsun.Qqasm``: OpenQASM 2 and 3 import and export (``to_qasm``, ``from_qasm``, ``Wavefunction.to_qasm``, ``Circuit.to_qasm``). ``from_qasm(..., lazy=True)`` gives a ``Qsimulator.Circuit`` for large programs, and ``noise=`` attaches a ``NoiseModel``.
- More tests, the ``QSUN_TEST_BACKEND`` switch, and this documentation website (``docs/``, Sphinx, published with GitHub Actions). GitHub Actions also runs the tests.
- ``QAOA`` now explains the error when it receives a QUBO matrix instead of a cost vector.
- New example notebooks: quantum networks and quantum verification.

5 December 2026: simulators, HHL and QSVT, data complexity
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- New algorithms in ``Qsun.Qalgorithms``:

  - ``Qhhl``: HHL linear-system solver.
  - ``Qsignal_processing``: Quantum Signal Processing (phase finding by Newton's method on symmetric phases).
  - ``Qsvt``: block encodings, the QSVT sequence as gates or as a matrix, polynomial transformations of singular values or eigenvalues, and a QSVT linear solver.
  - ``complexity_profile`` now has entries for ``hhl``, ``qsp`` and ``qsvt``.

- New sub-package ``Qsun.Qsimulator``. It adds lazy circuits and stabilizer, Clifford+T, MPS, sparse and state-vector simulators behind one interface. ``simulate(circuit)`` chooses the cheapest, and ``Qanalysis.simulation_cost`` now estimates every method from the gate log.
- ``Qsun/Qdata.py`` became the sub-package ``Qsun.Qdata``, with ``Classical`` and ``Quantum`` data complexity metrics (arXiv:2509.16410). The old names still import from ``Qsun.Qdata``.
- New modules in ``Qsun.Qfinance``:

  - ``Qiterative_estimation``: iterative amplitude estimation (Grinko et al. 2021). It is available as ``method='iae'`` in ``quantum_expectation``, ``EuropeanOption``, ``BasketOption`` and ``RiskAnalysis.expected_loss_quantum``, and through ``estimate_objective``.
  - ``Qstate_preparation``: state-preparation circuits (Grover–Rudolph loading with uniformly controlled RY, exact and linear payoff rotations, comparator, and a gate-level European call with ``EuropeanOption.quantum_price_circuit``).

4 December 2026: fixes and improvements
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- The ``OR`` gate is now written to the gate log. Before, it was missing from circuit drawings, resource counts, noise models and density-matrix replays.
- ``circuit_resources`` reports the real circuit depth. Before, a gate also blocked the wires it only crosses in a drawing, so the depth of circuits with long-range gates was too large.
- Grover search counts repeated marked items once (they gave a success probability above 1 and a wrong number of iterations).
- ``cvar_quantum`` estimates CVaR as VaR + E[(L − VaR)⁺] / P(L ≥ VaR). It is more accurate and can no longer fall below VaR.
- ``amplitude_encode`` accepts lists and complex samples and rejects the zero vector. ``Chebyshev_encode`` works with one feature. ``entangle`` rejects unknown patterns.
- ``EntanglementEntropy.entanglement_entropy((0, 1))`` treats a tuple of qubit indices as the subsystem. ``register_probabilities`` rejects repeated qubits. ``QAOA`` reports an approximation ratio of 1 for a constant cost.
- Noisy trajectories are 3–6× faster for Kraus channels (amplitude and phase damping, thermal relaxation): the operator is sampled from the reduced density matrix of the affected qubits, and only that operator is applied.
- ``collapse_one`` returns the measured value (0 or 1). New ``wavefunction.copy()``.
- ``bivariate_lognormal`` (used by basket options) computes each cell as the mass of a bivariate-normal rectangle. Both marginals are now exact for any correlation, and a correlation of ±1 no longer gives NaN.
- ``QPCA`` no longer drops components whose eigenvalues are close. A peak's tail is cleared only while it keeps falling. Components that share an unresolved peak are separated through the post-measurement state.
- ``QNN`` encodes every feature: feature i goes on qubit i % n_qubits, with alternating RY / RZ rotations beyond n_qubits. A refit on data with a different number of features re-derives ``n_qubits``.
- ``optimal_iterations`` and ``query_complexity('grover')`` choose the number of iterations that maximizes sin²((2k+1)θ). The floor formula was wrong when many items are marked (N = 16, M = 9: 0.316 instead of 0.5625).
- ``ConnectedCorrelator.u4`` subtracts ⟨Zi⟩⟨Zj⟩⟨Zk⟩⟨Zl⟩ once (it added 3×), so a product state gives 0.
- ``hadamard_test`` returns Re⟨ψ₁|ψ₂⟩ (Im with ``imaginary=True``). Before, its CNOT circuit returned neither the overlap nor its square.
- New test suite in ``tests/``.

3 December 2026: first release of 2.0
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Vectorized, in-place NumPy kernels for all gates and measurements, and for ``Qdata`` and ``Qkernels``.
- New ``Qsun.Qbackend`` with ``set_backend('numpy' | 'numba' | 'cupy' | 'jax', threads, fusion)``:

  - optional compiled Numba kernels (``Qsun/Qcompiled.py``), multithreaded for large registers, with control-aware loops;
  - gate fusion of single-qubit gates;
  - multithreading for the NumPy backend;
  - GPU state vectors with CuPy through the same API;
  - a JAX backend (``set_backend('jax')``, ``Qsun/Qjax.py``): pure gate kernels, traced gate angles and matrices, ``jax.jit`` / ``jax.grad`` / ``jax.vmap`` over circuits built with the usual gate API, measurement probabilities and data encodings.

- The basis bitstrings are built only when needed. Added ``Qubit(n, dtype=...)`` and ``wavefunction.qubit_num``.
- New gates ``Unitary``, ``CUnitary`` and ``Permutation``. New measurements ``register_probabilities`` and ``measure_register``.
- New sub-package ``Qsun.Qalgorithms``: QFT, QPE, Grover, Shor, Deutsch–Jozsa, Bernstein–Vazirani and Quantum Monte Carlo (amplitude estimation).
- New sub-package ``Qsun.Qoptimization``: Hamiltonian tools, optimizers (parameter shift, Adam, SPSA), VQE, QAOA, QUBO tools, Grover Adaptive Search, quantum annealing and QWOA.
- New sub-package ``Qsun.Qml``: quantum kernel methods, QSVC, QNN, QPCA and quantum reservoir computing.
- New gate ``Diagonal`` and new measurement ``pauli_string_expectation``.
- New sub-package ``Qsun.Qnoise``:

  - Kraus channels, ``NoiseModel`` with readout errors, and ``Qubit(n, noise=model)``.
  - Simulation by quantum trajectories or exact density matrices.
  - Readout mitigation and zero-noise extrapolation.

- Gates log their matrix data, so any circuit can be replayed on a density matrix.
- New sub-package ``Qsun.Qfinance``, with one sub-package per application:

  - ``Qoption_pricing``: European and basket options.
  - ``Qportfolio``: Markowitz with QAOA, QWOA, CVaR-VQE and GAS.
  - ``Qrisk``: VaR and CVaR.
  - ``Qcredit_risk``.

- New sub-package ``Qsun.Qanalysis``: entanglement, coherence and magic measures, circuit resource counting (T-count, depth), classical-simulation cost, query complexity, complexity profiles, scaling fits, expressibility and barren-plateau analysis.
- New circuit drawings (``Qsun/Qvisual.py``): compact text with angles and wrapping, ASCII mode, and a matplotlib figure (``draw()``). Gates record their angles, and ``S`` and ``T`` now appear as a single gate.
- New example notebooks in ``examples/``: a getting-started tutorial, VQE, quantum algorithms, quantum optimization, quantum machine learning, algorithm analysis, quantum finance, and a comparison with Qsun 1.0, Qiskit, PennyLane, Cirq and Qulacs.

Qsun 1.x (2021 to January 2026)
-------------------------------

- Jan 2026: new data encodings (``YZ_CX``, ``HighDim``, ``HZY_CZ``, ``Chebyshev``, ``ZFeatureMap``, ``ZZFeatureMap``, ...).
- Dec 2025: ``ISWAP``, ``SISWAP``, Hadamard test, many-body correlators and entanglement entropy.
- Oct 2025: controlled rotations ``CRX``, ``CRY``, ``CRZ``, Pauli expectations and the projected quantum kernel.
- 2021: first release (state-vector simulator, gates, measurements, encodings, quantum kernels, quantum walks).
