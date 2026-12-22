API reference
=============

Every function and class, generated from the docstrings of the source code. Each module starts with a summary of its content, the conventions it uses and its references.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Package
     - Content
   * - :doc:`Core <api/core>`
     - ``Qcircuit``, ``Qgates``, ``Qmeas``, ``Qwave``, ``Qvisual``, ``Qqasm``, ``Qbackend``, ``Qjax``, ``Qkernels``
   * - :doc:`Qsun.Qencodes <api/encodes>`
     - Data encoding: state loading with gates, feature maps, images, data re-uploading
   * - :doc:`Qsun.Qsimulator <api/simulator>`
     - Lazy circuits and simulators beyond the state vector
   * - :doc:`Qsun.Qcompiler <api/compiler>`
     - Circuit optimization, synthesis, approximation and qubit mapping
   * - :doc:`Qsun.Qnoise <api/noise>`
     - Quantum channels, noise models, trajectories, density matrices, mitigation
   * - :doc:`Qsun.Qnetwork <api/network>`
     - Quantum networks, routing, error correction, sampling, tomography
   * - :doc:`Qsun.Qapplication <api/applications>`
     - Applications of quantum algorithms:
   * - :doc:`Qsun.Qapplication.Qalgorithm <api/algorithms>`
     - QFT, phase estimation, Grover, Shor, HHL, QSP, QSVT, amplitude estimation
   * - :doc:`Qsun.Qapplication.Qoptimization <api/optimization>`
     - Hamiltonians, ansätze, optimizers, VQE, ADAPT-VQE, QAOA and its mixers, QUBO, quantum walks
   * - :doc:`Qsun.Qapplication.Qml <api/ml>`
     - Quantum kernels, support vector classifier, neural, convolutional and graph networks, generative model, PCA, reservoir computing
   * - :doc:`Qsun.Qapplication.Qfinance <api/finance>`
     - Option pricing, Greeks, portfolios, market and credit risk, copulas, fraud detection, volatility
   * - :doc:`Qsun.Qperformance <api/performance>`
     - Resources, cost and correctness:
   * - :doc:`Qsun.Qperformance.Qanalysis <api/analysis>`
     - Quantum resources, circuit cost, complexity, expressibility, Lie algebras
   * - :doc:`Qsun.Qperformance.Qverify <api/verify>`
     - Verification of states, circuits, channels and algorithms
   * - :doc:`Qsun.Qperformance.Qdata <api/data>`
     - Complexity of classical and quantum data

The :ref:`genindex` lists every name, and the :ref:`modindex` every module.

.. toctree::
   :hidden:

   Core <api/core>
   api/encodes
   api/simulator
   api/compiler
   api/noise
   api/network
   api/applications
   api/performance
