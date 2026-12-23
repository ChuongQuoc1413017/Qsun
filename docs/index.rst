.. meta::
   :description: Qsun is an open-source quantum virtual machine in Python: state-vector and specialized simulators, a circuit compiler, noise, quantum algorithms, machine learning, networks and verification. NumPy is the only requirement.

Qsun
====

.. container:: hero

   .. rst-class:: tagline

   An open-source quantum virtual machine for Python: write a circuit once, then simulate, compile, analyze and verify it.

   .. button-link:: online/
      :color: primary

      Try it in the browser

   .. button-ref:: guide/quickstart
      :color: primary
      :outline:

      Get started

   .. button-ref:: guide/examples
      :color: primary
      :outline:

      Example notebooks

   .. button-ref:: api
      :color: primary
      :outline:

      API reference

A first look
------------

.. tab-set::

   .. tab-item:: Simulate

      .. code-block:: python

         from Qsun.Qcircuit import Qubit
         from Qsun.Qgates import H, CNOT
         from Qsun.Qmeas import measure_all

         circuit = Qubit(2)
         H(circuit, 0)
         CNOT(circuit, 0, 1)
         print(circuit.probabilities())        # [0.5 0.  0.  0.5]
         print(measure_all(circuit, 1000))     # (array(['00', '11']), counts)

   .. tab-item:: 300 qubits

      .. code-block:: python

         from Qsun.Qsimulator import Circuit, simulate

         circuit = Circuit(300)                # only the gate list is stored
         circuit.H(0)
         for q in range(299):
             circuit.CNOT(q, q + 1)
         result = simulate(circuit)            # picks the cheapest exact simulator
         print(result.chosen_method)           # mps
         print(result.expectation('X'*300))    # 1.0

   .. tab-item:: Compile

      .. code-block:: python

         from Qsun.Qsimulator import Circuit
         from Qsun.Qcompiler import compile_circuit

         circuit = Circuit(4).CCNOT(0, 1, 2).CCNOT(0, 1, 3)
         result = compile_circuit(circuit)
         print(result.before['t'], '->', result.after['t'])      # 14 -> 8 T gates
         print(result.verification.accepted)                     # True: checked against the original

   .. tab-item:: Add noise

      .. code-block:: python

         from Qsun.Qcircuit import Qubit
         from Qsun.Qgates import H, CNOT
         from Qsun.Qnoise import NoiseModel, depolarizing, density_matrix

         bell = Qubit(2)
         H(bell, 0)
         CNOT(bell, 0, 1)
         model = NoiseModel().add_all_qubit_error(depolarizing(0.01), ['all'])
         rho = density_matrix(bell, model)     # exact noisy density matrix
         print(rho.fidelity(bell))

Qsun in four minutes
--------------------

.. raw:: html

   <video class="introduction" controls preload="none" poster="_static/video_preview.jpg" width="1280" height="720">
     <source src="Qsun_introduction.mp4" type="video/mp4">
     Your browser cannot play this video: <a href="Qsun_introduction.mp4">download it</a> (41 MB).
   </video>

Circuits, noise, simulators, the compiler, five applications, networks, verification and speed. The video has music and text, but no voice.

Why Qsun
--------

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: Light and compatible

      NumPy is the only requirement. Circuits import and export as :doc:`OpenQASM 2 and 3 <guide/qasm>`, and code written for Qsun 1.x runs unchanged.

   .. grid-item-card:: Fast when you need it

      The same gates run on NumPy, compiled Numba kernels, NVIDIA GPUs (CuPy) or JAX with automatic differentiation. See the :doc:`benchmarks <guide/performance>`.

   .. grid-item-card:: Beyond the state vector

      Fourteen :doc:`simulators <guide/simulators>` (stabilizer, matrix product state, tensor network, decision diagram and more) reach hundreds of qubits when the circuit has structure.

   .. grid-item-card:: Results you can check

      :doc:`Verification tools <guide/verify>` compare states, circuits and channels with their specification, exactly or with a stated confidence.

Explore the packages
--------------------

.. figure:: ../examples/qsun_structure.png
   :target: _images/qsun_structure.png
   :class: workflow
   :alt: Structure of Qsun as overlapping circles: Performance contains Applications, which contains Tools, which contains Core

   The four layers of Qsun: each one builds on the layers inside it. Click to enlarge.

.. rubric:: Circuits and networks

.. grid:: 1 2 3 3
   :gutter: 2
   :class-container: package-card

   .. grid-item-card:: Circuits and gates
      :link: guide/circuits
      :link-type: doc

      Gates, measurements, drawings, backends

      ``Qsun.Qcircuit``

   .. grid-item-card:: Data encoding
      :link: guide/encoding
      :link-type: doc

      State loading, feature maps, images, re-uploading

      ``Qsun.Qencodes``

   .. grid-item-card:: Simulators
      :link: guide/simulators
      :link-type: doc

      Lazy circuits and specialized methods

      ``Qsun.Qsimulator``

   .. grid-item-card:: Compiler
      :link: guide/compiler
      :link-type: doc

      Optimization, synthesis, device mapping

      ``Qsun.Qcompiler``

   .. grid-item-card:: Noise
      :link: guide/noise
      :link-type: doc

      Channels, noise models, mitigation

      ``Qsun.Qnoise``

   .. grid-item-card:: OpenQASM
      :link: guide/qasm
      :link-type: doc

      Exchange circuits with other tools

      ``Qsun.Qqasm``

   .. grid-item-card:: Quantum networks
      :link: guide/network
      :link-type: doc

      Repeaters, routing, error correction

      ``Qsun.Qnetwork``

.. rubric:: Applications: ``Qsun.Qapplication``

.. grid:: 1 2 2 2
   :gutter: 2
   :class-container: package-card

   .. grid-item-card:: Quantum algorithms
      :link: guide/algorithms
      :link-type: doc

      QFT, Grover, Shor, HHL, QSVT

      ``Qalgorithm``

   .. grid-item-card:: Optimization
      :link: guide/optimization
      :link-type: doc

      VQE and its ansätze, QAOA and its mixers, QUBO, quantum walks

      ``Qoptimization``

   .. grid-item-card:: Machine learning
      :link: guide/ml
      :link-type: doc

      Kernels, neural and graph networks, generative models, PCA, reservoirs

      ``Qml``

   .. grid-item-card:: Finance
      :link: guide/finance
      :link-type: doc

      Pricing, Greeks, portfolios, risk, fraud, volatility

      ``Qfinance``

   .. grid-item-card:: Physics
      :link: guide/physics
      :link-type: doc

      Differential equations, many-body dynamics, thermal states, gauge theories

      ``Qphysics``

.. rubric:: Performance: ``Qsun.Qperformance``

.. grid:: 1 2 3 3
   :gutter: 2
   :class-container: package-card

   .. grid-item-card:: Algorithm analysis
      :link: guide/analysis
      :link-type: doc

      Entanglement, magic, cost, barren plateaus

      ``Qanalysis``

   .. grid-item-card:: Verification
      :link: guide/verify
      :link-type: doc

      States, circuits, channels, algorithms

      ``Qverify``

   .. grid-item-card:: Data complexity
      :link: guide/data
      :link-type: doc

      Metrics of classical and quantum data

      ``Qdata``

Citing Qsun
-----------

If Qsun helps your research, please cite Q. C. Nguyen, L. B. Ho, L. Nguyen Tran and H. Q. Nguyen, *Qsun: an open-source platform towards practical quantum machine learning applications*, Mach. Learn.: Sci. Technol. **3**, 015034 (2022), `doi:10.1088/2632-2153/ac5997 <https://doi.org/10.1088/2632-2153/ac5997>`__. A BibTeX entry is on the :doc:`citation page <guide/citation>`.

.. toctree::
   :hidden:
   :caption: Getting started

   Qsun Online <guide/online>
   Installation <guide/install>
   Quickstart <guide/quickstart>
   Example notebooks <guide/examples>
   Upgrading from 1.x <guide/upgrading>

.. toctree::
   :hidden:
   :caption: Circuits and networks

   Circuits and gates <guide/circuits>
   Data encoding <guide/encoding>
   Simulators <guide/simulators>
   Compiler <guide/compiler>
   Noise <guide/noise>
   OpenQASM <guide/qasm>
   Quantum networks <guide/network>

.. toctree::
   :hidden:
   :caption: Applications

   Quantum algorithms <guide/algorithms>
   Optimization <guide/optimization>
   Machine learning <guide/ml>
   Finance <guide/finance>
   Physics <guide/physics>

.. toctree::
   :hidden:
   :caption: Performance

   Algorithm analysis <guide/analysis>
   Verification <guide/verify>
   Data complexity <guide/data>

.. toctree::
   :hidden:
   :caption: Reference

   API reference <api>
   Performance <guide/performance>
   Testing <guide/testing>
   Changelog <guide/changelog>
   Citing Qsun <guide/citation>
