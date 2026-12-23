.. _quantum-machine-learning-qsunqml:

Quantum machine learning
========================

.. rst-class:: module-line

Package ``Qsun.Qapplication.Qml`` · :doc:`API reference </api/ml>` · `Example notebook <https://github.com/ChuongQuoc1413017/Qsun/blob/main/examples/Quantum_ML_Qsun.ipynb>`__ · `Recent models <https://github.com/ChuongQuoc1413017/Qsun/blob/main/examples/Quantum_ML_Recent_Qsun.ipynb>`__

Quantum models for classification, regression, dimension reduction and time series, with the interface of scikit-learn.

+-----------------------+--------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------------------------------------------+
| Module                | Main functions / classes                                                       | Content                                                                                                                                            |
+=======================+================================================================================+====================================================================================================================================================+
| ``Qkernel_methods``   | ``quantum_kernel_matrix``, ``kernel_target_alignment``, ``QuantumKernelRidge`` | Fidelity quantum kernel K(x, x') = \|⟨φ(x)|φ(x')⟩\|², computed with one matrix product                                                             |
+-----------------------+--------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------------------------------------------+
| ``Qsvm``              | ``QSVC``                                                                       | Quantum support vector classifier: C-SVM (SMO solver) or least-squares SVM                                                                         |
+-----------------------+--------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------------------------------------------+
| ``Qnn``               | ``QNN``                                                                        | Variational quantum neural network (classification or regression, data re-uploading, parameter-shift training, all samples simulated as one batch) |
+-----------------------+--------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------------------------------------------+
| ``Qpca``              | ``QPCA``                                                                       | Quantum PCA: phase estimation of e^{2πiτρ} on the purified data density matrix                                                                     |
+-----------------------+--------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------------------------------------------+
| ``Qreservoir``        | ``QuantumReservoir``                                                           | Quantum reservoir computing (time series, exact input reset) and quantum extreme learning machine (static data)                                    |
+-----------------------+--------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------------------------------------------+
| ``Qprojected_kernel`` | ``projected_quantum_kernel``, ``geometric_difference``, ``TrainableKernel``    | Kernels from one-qubit reduced states, a test of the potential against a classical kernel, feature maps trained by alignment                       |
+-----------------------+--------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------------------------------------------+
| ``Qconvolutional``    | ``QCNN``, ``cluster_ising_states``                                             | Quantum convolutional network for quantum states (phases of matter)                                                                                |
+-----------------------+--------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------------------------------------------+
| ``Qgraph_network``    | ``QuantumGraphClassifier``                                                     | Permutation-equivariant network for graphs of any size                                                                                             |
+-----------------------+--------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------------------------------------------+
| ``Qgenerative``       | ``IQPGenerativeModel``, ``mmd_squared``                                        | Generative model trained classically, sampled on a quantum computer                                                                                |
+-----------------------+--------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------------------------------------------+

All models use a scikit-learn-like interface: ``fit``, ``predict``, ``score``, and ``transform`` where it applies. Features used as rotation angles should be scaled to about [0, π] (QNN) or [0, 1] (reservoir).

.. figure:: ../../examples/ml_workflow.png
   :class: workflow
   :alt: Workflow of Qsun.Qapplication.Qml

   From data to a trained model with ``Qsun.Qapplication.Qml``.

Example
-------

.. code:: python

   import numpy as np
   from Qsun.Qapplication.Qml import QSVC, QNN, QPCA, QuantumReservoir, quantum_kernel_matrix
   from Qsun.Qencodes import ZZFeatureMap_encode

   rng = np.random.default_rng(0)
   X = rng.uniform(-1, 1, (80, 2)); y = (np.sum(X**2, axis=1) < 0.5).astype(int)   # circle dataset

   feature_map = lambda x: ZZFeatureMap_encode(np.pi/2*(x + 1), n_layers=1)
   K = quantum_kernel_matrix(X, feature_map=feature_map)             # 80 x 80 kernel matrix
   svc = QSVC(feature_map, C=10).fit(X, y)
   qnn = QNN(n_layers=3, epochs=30, seed=0).fit(np.pi/2*(X + 1), y)
   print(svc.score(X, y), qnn.score(np.pi/2*(X + 1), y))

   data = rng.multivariate_normal(np.zeros(4), np.diag([3, 2, 0.6, 0.2]), 500)
   qpca = QPCA(n_components=2, n_count=9).fit(data)
   print(qpca.explained_variance_ratio_, qpca.components_)

   s = rng.uniform(0, 1, 500)                                        # memory task: recall the previous input
   reservoir = QuantumReservoir(n_qubits=6, seed=0).fit(s[:400], np.roll(s, 1)[:400], sequence=True, washout=20)
   print(reservoir.score(s[400:], np.roll(s, 1)[400:], sequence=True, washout=20))

Recent models
-------------

.. code:: python

   import numpy as np
   from Qsun.Qapplication.Qml import (QCNN, IQPGenerativeModel, QuantumGraphClassifier, TrainableKernel, cluster_ising_states,
                                      geometric_difference, projected_quantum_kernel)

   rng = np.random.default_rng(0)
   X = rng.uniform(-1, 1, (60, 2)); y = (X[:, 0]*X[:, 1] > 0).astype(int)
   K = projected_quantum_kernel(X)                                    # from the one-qubit reduced states
   rbf = np.exp(-((X[:, None] - X[None])**2).sum(axis=-1))
   print(geometric_difference(rbf, K))                                # near 1 would mean: the classical kernel is enough
   kernel = TrainableKernel(n_features=2, n_layers=3).fit(X, y)
   print(kernel.history_[0], kernel.alignment(X, y))

   fields = rng.uniform(0, 2, 20)                                     # ground states in two phases
   qcnn = QCNN(4, iterations=40, seed=0).fit(cluster_ising_states(4, fields), fields < 1)
   print(qcnn.predict(cluster_ising_states(4, [0.2, 1.8])))

   ring = lambda n: np.roll(np.eye(n), 1, axis=0) + np.roll(np.eye(n), -1, axis=0)
   star = lambda n: np.array([[float((i == 0) != (j == 0)) for j in range(n)] for i in range(n)])
   graphs = [ring(4), star(4), ring(5), star(5)]                      # graphs of different sizes
   print(QuantumGraphClassifier(n_layers=2, iterations=30).fit(graphs, [0, 1, 0, 1]).predict(graphs))

   data = rng.integers(0, 2, (500, 1)) ^ (rng.random((500, 6)) < 0.1)  # correlated bits
   model = IQPGenerativeModel(6, iterations=100, seed=0).fit(data)    # no quantum state in the training
   print(model.sample(5, seed=0))

.. list-table::
   :header-rows: 1
   :widths: 26 40 34

   * - Model
     - Idea
     - Limit
   * - Projected kernel [1]_
     - compare one-qubit states, slower concentration
     - it still concentrates with more qubits
   * - ``TrainableKernel`` [2]_
     - maximize the alignment with the labels
     - gradient by finite differences, two classes
   * - ``QCNN`` [3]_ [4]_
     - O(log n) parameters, no barren plateau
     - the usual tasks can be simulated classically [5]_
   * - ``QuantumGraphClassifier`` [6]_ [7]_
     - the answer does not depend on the numbering of the nodes
     - less accurate on sizes it has not seen
   * - ``IQPGenerativeModel`` [8]_ [9]_
     - expectation values are classical averages
     - sampling uses the state vector (at most 20 qubits)

.. figure:: ../../examples/ml_recent_workflow.png
   :class: workflow
   :alt: Workflow of the recent models of Qsun.Qapplication.Qml

   Every model uses a structure of the data, and is compared with a classical baseline.

.. important::

   In the example notebook the classical baselines are as good or better: a Gaussian kernel, a threshold on one expectation value, and a rule on the spectrum of the graph. The simulations check the algorithms, they do not show a quantum advantage.

References
----------

.. [1] H.-Y. Huang et al., Nat. Commun. 12, 2631 (2021). `arXiv:2011.01938 <https://arxiv.org/abs/2011.01938>`__
.. [2] T. Hubregtsen et al., Phys. Rev. A 106, 042431 (2022). `arXiv:2105.02276 <https://arxiv.org/abs/2105.02276>`__
.. [3] I. Cong, S. Choi, M. D. Lukin, Nat. Phys. 15, 1273 (2019). `arXiv:1810.03787 <https://arxiv.org/abs/1810.03787>`__
.. [4] A. Pesah et al., Phys. Rev. X 11, 041011 (2021). `arXiv:2011.02966 <https://arxiv.org/abs/2011.02966>`__
.. [5] P. Bermejo et al., PRX Quantum 7, 020304 (2026). `arXiv:2408.12739 <https://arxiv.org/abs/2408.12739>`__
.. [6] L. Schatzki et al., npj Quantum Inf. 10, 12 (2024). `arXiv:2210.09974 <https://arxiv.org/abs/2210.09974>`__
.. [7] F. Sauvage et al. (2026). `arXiv:2607.00698 <https://arxiv.org/abs/2607.00698>`__
.. [8] E. Recio-Armengol, S. Ahmed, J. Bowles (2025). `arXiv:2503.02934 <https://arxiv.org/abs/2503.02934>`__
.. [9] M. S. Rudolph et al., npj Quantum Inf. 10, 116 (2024). `arXiv:2305.02881 <https://arxiv.org/abs/2305.02881>`__
