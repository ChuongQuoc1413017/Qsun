API reference
=============

Every function and class, generated from the docstrings of the source code. Each module starts with a summary of its content, the conventions it uses and its references.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Package
     - Content
   * - :doc:`Core <api/core>`
     - ``Qcircuit``, ``Qgates``, ``Qmeas``, ``Qwave``, ``Qvisual``, ``Qqasm``, ``Qbackend``, ``Qjax``, ``Qencodes``, ``Qkernels``
   * - :doc:`Qsun.Qalgorithms <api/algorithms>`
     - QFT, phase estimation, Grover, Shor, HHL, QSP, QSVT, amplitude estimation
   * - :doc:`Qsun.Qoptimization <api/optimization>`
     - Hamiltonians, optimizers, VQE, QAOA, QUBO, quantum walks
   * - :doc:`Qsun.Qml <api/ml>`
     - Quantum kernels, support vector classifier, neural network, PCA, reservoir computing
   * - :doc:`Qsun.Qfinance <api/finance>`
     - Option pricing, portfolio optimization, market and credit risk
   * - :doc:`Qsun.Qsimulator <api/simulator>`
     - Lazy circuits and simulators beyond the state vector
   * - :doc:`Qsun.Qcompiler <api/compiler>`
     - Circuit optimization, synthesis, approximation and qubit mapping
   * - :doc:`Qsun.Qnoise <api/noise>`
     - Quantum channels, noise models, trajectories, density matrices, mitigation
   * - :doc:`Qsun.Qanalysis <api/analysis>`
     - Quantum resources, circuit cost, complexity, expressibility, Lie algebras
   * - :doc:`Qsun.Qverify <api/verify>`
     - Verification of states, circuits, channels and algorithms
   * - :doc:`Qsun.Qdata <api/data>`
     - Complexity of classical and quantum data
   * - :doc:`Qsun.Qnetwork <api/network>`
     - Quantum networks, routing, error correction, sampling, tomography

The :ref:`genindex` lists every name, and the :ref:`modindex` every module.

.. toctree::
   :hidden:

   Core <api/core>
   api/algorithms
   api/optimization
   api/ml
   api/finance
   api/simulator
   api/compiler
   api/noise
   api/analysis
   api/verify
   api/data
   api/network
