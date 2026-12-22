Quickstart
==========

This page builds one small circuit and takes it through the main parts of Qsun. It needs only NumPy (:doc:`installation <install>`). Every output shown was produced by the code above it.

1. Build a circuit
------------------

``Qubit(n)`` creates n qubits in the state \|0…0⟩, and every gate acts on it in place. Three gates prepare the GHZ state (\|000⟩ + \|111⟩)/√2:

.. code-block:: python

   from Qsun.Qcircuit import Qubit
   from Qsun.Qgates import H, CNOT

   circuit = Qubit(3)
   H(circuit, 0)
   CNOT(circuit, 0, 1)
   CNOT(circuit, 1, 2)
   circuit.visual_circuit()

.. code-block:: text

   |Q_0> : ──H──●─────M
                │
   |Q_1> : ─────⊕──●──M
                   │
   |Q_2> : ────────⊕──M

.. important::

   Qubit 0 is the **most significant bit**: in the bitstring ``'100'``, qubit 0 is 1. Qiskit uses the opposite order.

2. Read the results
-------------------

The simulator gives exact probabilities and expectation values, or random measurement outcomes as on a real device:

.. code-block:: python

   from Qsun.Qmeas import measure_all, pauli_string_expectation

   print(circuit.probabilities())                      # one value per bitstring, 000 to 111
   print(pauli_string_expectation(circuit, 'XXX'))     # <X X X>
   print(measure_all(circuit, 1000))                   # 1000 shots: your counts will differ

.. code-block:: text

   [0.5 0.  0.  0.  0.  0.  0.  0.5]
   1.0000000000000002
   (array(['000', '111'], dtype='<U3'), array([517, 483]))

3. Add noise
------------

A ``NoiseModel`` says which errors follow which gates. ``density_matrix`` replays the circuit with these errors:

.. code-block:: python

   from Qsun.Qnoise import NoiseModel, depolarizing, density_matrix

   model = NoiseModel().add_all_qubit_error(depolarizing(0.01), ['all'])
   rho = density_matrix(circuit, model)
   print(round(rho.fidelity(circuit), 4), round(rho.expectation('XXX'), 4))

.. code-block:: text

   0.9656 0.951

4. Simulate hundreds of qubits
------------------------------

A state vector stops at about 30 qubits. A lazy ``Circuit`` stores only its gates, and ``simulate`` picks a method that uses the structure of the circuit:

.. code-block:: python

   from Qsun.Qsimulator import Circuit, simulate

   large = Circuit(300)
   large.H(0)
   for q in range(299):
       large.CNOT(q, q + 1)
   result = simulate(large)
   print(result.chosen_method, round(result.expectation('X'*300), 6))

.. code-block:: text

   mps 1.0

5. Run an algorithm
-------------------

The sub-packages contain ready-made algorithms. This one finds the ground-state energy of a 4-qubit Ising chain with a variational circuit (VQE) and compares it with the exact value:

.. code-block:: python

   from Qsun.Qapplication.Qoptimization import VQE, transverse_field_ising, ground_state

   hamiltonian = transverse_field_ising(4, J=1.0, h=1.0)
   vqe = VQE(hamiltonian, n_layers=3, iterations=150, seed=0).run()
   print(round(vqe.energy_, 3), round(ground_state(hamiltonian)[0], 3))

.. code-block:: text

   -4.744 -4.759

Next steps
----------

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: Follow the tutorial notebook
      :link: https://github.com/ChuongQuoc1413017/Qsun/blob/main/examples/Tutorial_Qsun.ipynb

      Every feature step by step, with a cheat sheet at the end.

   .. grid-item-card:: Learn the gates and backends
      :link: circuits
      :link-type: doc

      Drawings, large circuits, compiled kernels, GPU and JAX.

   .. grid-item-card:: Choose a simulator
      :link: simulators
      :link-type: doc

      Which method suits which circuit, and what it costs.

   .. grid-item-card:: Browse the examples
      :link: examples
      :link-type: doc

      Thirteen notebooks, from VQE to quantum networks.
