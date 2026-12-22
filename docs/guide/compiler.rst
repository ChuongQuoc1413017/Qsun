.. _circuit-compilation-qsunqcompiler:

Circuit compiler
================

.. rst-class:: module-line

Package ``Qsun.Qcompiler`` · :doc:`API reference </api/compiler>`

``compile_circuit`` takes a circuit and returns a cheaper one with the same unitary (up to a global phase), or with a unitary within a chosen error ``epsilon``. The result is compared with the input by ``Qsun.Qperformance.Qverify``, which does not depend on the passes. A circuit found to be different raises an error; when no method can decide (large circuits), ``result.verification`` is ``None``.

.. code:: python

   from Qsun.Qsimulator import Circuit
   from Qsun.Qcompiler import compile_circuit, coupling_edges

   c = Circuit(4)                                     # or a usual Qsun circuit: its gate log is read
   c.CCNOT(0, 1, 2).CCNOT(0, 1, 3)
   result = compile_circuit(c)
   print(result.summary())                            # 14 -> 8 T gates, verification: ACCEPTED
   result.circuit                                     # the new circuit (Qsun.Qsimulator.Circuit)
   result.circuit.to_wavefunction()                   # a usual Qsun circuit

   compile_circuit(c, objective='t_count')            # 'two_qubit' (default), 't_count', 'depth', 'gates'
   compile_circuit(c, basis='cz')                     # 'cx', 'cz', 'zyz', 'clifford+t'
   compile_circuit(c, epsilon=0.05)                   # approximate, with a rigorous result.error_bound
   compile_circuit(c, absorb_swaps=True)              # SWAP gates become a new order of the qubits, see final_layout
   mapped = compile_circuit(c, coupling_map=coupling_edges('line', 4))
   print(mapped.initial_layout, mapped.final_layout)  # physical qubit of every logical qubit

Passes
------

- **Cancellation** (``cancel_gates``): a gate moves to the left through the gates it commutes with and is merged with, or cancelled by, a gate on the same qubits.
- **Phase folding** (``fold_phases``): Z rotations that act on the same parity of the path variables are merged, however far apart they are. The T count can only decrease.
- **One-qubit fusion** (``fuse_one_qubit``): a run becomes one of the 24 Clifford words, one rotation, or RZ RY RZ. Clifford+T runs are never replaced by arbitrary rotations here.
- **Two-qubit blocks** (``resynthesize_blocks``): the KAK decomposition gives the minimal number of CNOTs (0 to 3) of every block.
- **Clifford resynthesis** (``resynthesize_clifford``): the Clifford parts are rebuilt from their tableau, for any number of qubits.
- **Synthesis** (``unitary_circuit``, ``diagonal_circuit``, ``two_qubit_circuit``): quantum Shannon decomposition, at most (9/16) 4ᵏ − (3/2) 2ᵏ CNOTs for k qubits.
- **Controlled gates** (``controlled_gate``): a one-qubit gate with k controls, without extra qubits. A rotation needs O(k) CNOTs (24 for 4 controls, 96 for 7), any other gate O(k²).
- **SWAP absorption** (``absorb_swaps=True``): SWAP gates are removed and the qubits renumbered. Qubit q of the input ends on qubit ``final_layout[q]`` of the result, so read the measured bits in this order.
- **Mapping** (``route_circuit``): SWAP insertion with the SABRE heuristic.

A pass is kept only when the objective does not increase. ``level=1`` keeps the original kind of gates, ``level=2`` (default) also decomposes and resynthesizes, and ``level=3`` also synthesizes the whole unitary for at most 3 qubits. With ``zero_input=True`` the result is equivalent for the input \|0…0⟩ only, which allows more simplifications.

Approximate compilation
-----------------------

Errors are operator norms without the global phase, min over φ of ‖U − e^{iφ}V‖, and they add up at most.

.. code:: python

   import numpy as np
   from Qsun.Qcompiler import approximate_one_qubit, compile_state, compile_unitary

   gates, error = approximate_one_qubit(np.diag([1, np.exp(0.3j)]), epsilon=0.01)   # Clifford+T word
   w = np.zeros(8); w[[1, 2, 4]] = 3**-0.5
   log, fidelities = compile_state(w)                 # W state: fidelity after 0, 1, 2, ... CNOTs

- ``approximate_one_qubit`` searches all the Clifford+T words by increasing T count, up to 27 T gates (an error of about 10⁻³). Below that it uses ``approximate_rz``, the algorithm of Ross and Selinger with exact integer arithmetic: about 3 log₂(1/ε) T gates for a Z rotation (42 for 10⁻⁴, 102 for 10⁻¹⁰), in about 10 ms. A general gate needs up to three rotations.
- ``compile_unitary`` and ``compile_state`` are variational searches for up to about 4 qubits: the CNOT count is an upper bound of the minimum.

Results on example circuits
---------------------------

Default options, dense-gate costs counted as CNOTs (a Toffoli gate counts 6 CNOTs and 7 T gates). Every result was accepted by ``result.verify()``.

+-------------------------------------+-------------+-------------+--------------------------+
| Circuit                             | CNOTs       | T gates     | Verification method      |
+=====================================+=============+=============+==========================+
| Cuccaro adder, 4 + 4 bits           | 65 → 52     | 56 → 32     | ``decision_diagram``     |
+-------------------------------------+-------------+-------------+--------------------------+
| Cuccaro adder, 16 + 16 bits         | 257 → 208   | 224 → 128   | ``decision_diagram``     |
+-------------------------------------+-------------+-------------+--------------------------+
| Toffoli ladder, 12 qubits           | 49 → 37     | 56 → 32     | ``path_sum``             |
+-------------------------------------+-------------+-------------+--------------------------+
| Random, 12 qubits, 400 Clifford     | 142 → 76    | 0           | ``stabilizer``           |
+-------------------------------------+-------------+-------------+--------------------------+
| Random, 20 qubits, 600 Clifford+T   | 621 → 603   | 621 → 475   | ``decision_diagram``     |
+-------------------------------------+-------------+-------------+--------------------------+
| QFT, 8 qubits                       | 68 → 68     | 21 → 9      | ``unitary``              |
+-------------------------------------+-------------+-------------+--------------------------+
| QFT, 8 qubits, ``absorb_swaps``     | 68 → 56     | 21 → 9      | ``unitary``              |
+-------------------------------------+-------------+-------------+--------------------------+
| Heisenberg Trotter, 10 qubits       | 162 → 162   | 0           | ``rewriting``            |
+-------------------------------------+-------------+-------------+--------------------------+

The gate count and the depth can increase, because Toffoli and controlled gates are written as CNOTs and one-qubit gates: use ``level=1`` or ``objective='gates'`` to keep the native gates.

References
----------

- Nam et al., npj Quantum Inf. 4, 23 (2018).
- Amy, Maslov, Mosca, IEEE TCAD 33, 1476 (2014).
- Vidal and Dawson, PRA 69, 010301 (2004).
- Shende, Bullock, Markov, IEEE TCAD 25, 1000 (2006).
- Bravyi et al., Quantum 5, 580 (2021).
- Li, Ding, Xie, ASPLOS 2019.
- Khatri et al., Quantum 3, 140 (2019).
- Ross and Selinger, Quantum Inf. Comput. 16, 901 (2016), `arXiv:1403.2975 <https://arxiv.org/abs/1403.2975>`__.
- Barenco et al., PRA 52, 3457 (1995).
