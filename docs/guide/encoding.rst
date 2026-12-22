.. _quantum-data-encoding:

Data encoding
=============

.. rst-class:: module-line

Package ``Qsun.Qencodes`` · :doc:`API reference </api/encodes>` · `Example notebook <https://github.com/ChuongQuoc1413017/Qsun/blob/main/examples/Quantum_Encoding_Qsun.ipynb>`__

An encoding is a circuit that writes classical data into a quantum state. It decides what a quantum model can learn, and it is often the most expensive step.

.. figure:: ../../examples/encoding_workflow.png
   :class: workflow
   :alt: Workflow of Qsun.Qencodes

   From data to a circuit with ``Qsun.Qencodes``.

Which encoding?
---------------

.. list-table::
   :header-rows: 1
   :widths: 24 34 42

   * - Data
     - Function
     - Cost and limit
   * - Any vector, 2\ :sup:`n` numbers
     - ``Mottonen_encode`` [1]_
     - exact, 2\ :sup:`n` - 2 CNOT for real data, twice as many for complex data
   * - s non-zero values
     - ``Sparse_encode``, ``Superposition_encode`` [2]_
     - exact, O(s n) gates
   * - Little entanglement (smooth signals)
     - ``MPS_encode`` [3]_ [4]_
     - approximate, n - 1 two-qubit gates per layer
   * - Many qubits: smooth function, or matrix product state
     - ``MPSLoader``, ``function_tensors`` [19]_
     - no vector of 2\ :sup:`n` numbers; tested with 60 qubits
   * - Periodic function
     - ``Fourier_encode`` [5]_
     - exact for band-limited functions, O(M + n\ :sup:`2`) gates for 2M - 1 modes
   * - Fixed circuit depth
     - ``Variational_encode`` [6]_
     - approximate, one training per vector
   * - Many similar vectors
     - ``ClusterEncoder`` [7]_
     - one training per cluster, then a few steps per sample
   * - Image
     - ``QPIE_encode`` [8]_, ``FRQI_encode`` [9]_, ``NEQR_encode`` [10]_
     - position register, plus 0, 1 or ``bits`` color qubits; ``threshold`` compresses FRQI [11]_
   * - One feature per qubit
     - ``qubit_encode``, ``dense_encode``, ``ZFeatureMap_encode``, ``ZZFeatureMap_encode``, ``Pauli_encode`` [12]_, ``Heisenberg_encode`` [13]_, and others
     - short circuits, feature maps for quantum kernels
   * - Few features, regression
     - ``ReuploadingRegressor`` [14]_ [15]_
     - the encoding gates fix the frequencies; ``scaling`` is ``'constant'``, ``'exponential'``, ``'ternary'`` [16]_ or ``'trainable'`` [17]_

``amplitude_encode`` writes the amplitudes in the memory of the simulator, without gates. It is the fastest way to *simulate* an encoded vector. Use the functions above to get a circuit that a device can run.

Example
-------

.. code:: python

   import numpy as np
   from Qsun.Qencodes import (Mottonen_encode, MPS_encode, Sparse_encode, FRQI_encode, FRQI_decode, ReuploadingRegressor,
                              accessible_frequencies, encoding_cost, encoding_fidelity)

   t = np.arange(256)/256
   signal = np.exp(-((t - 0.5)/0.15)**2/2)                      # 256 values on 8 qubits
   for circuit in (Mottonen_encode(signal), MPS_encode(signal, n_layers=2)):
       print(encoding_fidelity(circuit, signal), encoding_cost(circuit)['cnot'])

   print(encoding_cost(Sparse_encode({'000000': 1, '010101': 2, '111111': -1})))

   image = np.add.outer(np.arange(8), np.arange(8))/14          # pixels in [0, 1]
   circuit = FRQI_encode(image, threshold=0.01)                 # drops the small rotations
   print(encoding_cost(circuit)['cnot'], abs(FRQI_decode(circuit.probabilities(), (8, 8)) - image).max())

   x = np.linspace(-3, 3, 30)
   model = ReuploadingRegressor(n_qubits=1, n_layers=2, scaling='trainable').fit(x, np.sin(1.7*x))
   print(model.score(x, np.sin(1.7*x)), accessible_frequencies(model.scales_))

Many qubits
-----------

.. code:: python

   from Qsun.Qencodes import MPSLoader
   from Qsun.Qsimulator import simulate

   loader = MPSLoader(lambda t: np.exp(-((t - 0.5)/0.15)**2/2), qubit_num=40, n_layers=3, sweeps=5)
   print(loader.fidelity())                                     # computed with tensors, never with 2^40 numbers
   state = simulate(loader.circuit(), 'mps')                    # a lazy circuit of 117 two-qubit gates
   print(state.expectation('Z' + 'I'*39))

``Mottonen_encode``, ``load_vector`` and ``FRQI_encode`` accept JAX samples (``set_backend('jax')``), so ``jax.grad`` works through them. The other loaders are found by search or training and cannot be differentiated.

Check an encoding
-----------------

- ``encoding_fidelity(circuit, sample)`` compares the state with the sample.
- ``encoding_cost(circuit)`` counts qubits, gates, CNOT and depth. The CNOT counts are those of an explicit decomposition without extra qubits.
- ``fourier_coefficients(model.predict, K)`` measures the spectrum of a model.
- ``encoding_concentration(X, encoding, labels)`` compares the average state of a data set with the maximally mixed state [18]_. Compare its ``trace_distance`` with the value for shuffled labels: it is never 0 for a finite sample.

.. important::

   Random data have no short circuit, whatever the method. ``MPS_encode`` and the trained circuits need the full vector on a classical computer, so they do not scale to many qubits in this form; ``MPSLoader`` does, when the data are smooth or already compressed. Reading all the values back takes many shots. In the example notebook, re-uploading with equal scales gives the same score as a classical Fourier fit. These simulations check the algorithms, they do not show a quantum advantage.

References
----------

.. [1] M. Möttönen et al., Quantum Inf. Comput. 5, 467 (2005). `arXiv:quant-ph/0407010 <https://arxiv.org/abs/quant-ph/0407010>`__
.. [2] N. Gleinig, T. Hoefler, DAC 2021, 433. `doi:10.1109/DAC18074.2021.9586240 <https://doi.org/10.1109/DAC18074.2021.9586240>`__
.. [3] S.-J. Ran, Phys. Rev. A 101, 032310 (2020). `arXiv:1908.07958 <https://arxiv.org/abs/1908.07958>`__
.. [4] J. Green, J. B. Wang, Phys. Rev. A 113, 052616 (2026). `arXiv:2502.16464 <https://arxiv.org/abs/2502.16464>`__
.. [5] M. Moosa et al., Quantum Sci. Technol. 9, 015002 (2024). `arXiv:2302.03888 <https://arxiv.org/abs/2302.03888>`__
.. [6] K. Nakaji et al., Phys. Rev. Research 4, 023136 (2022). `arXiv:2103.13211 <https://arxiv.org/abs/2103.13211>`__
.. [7] J. Han et al. (2025). `arXiv:2503.14473 <https://arxiv.org/abs/2503.14473>`__
.. [8] X.-W. Yao et al., Phys. Rev. X 7, 031041 (2017). `arXiv:1801.01465 <https://arxiv.org/abs/1801.01465>`__
.. [9] P. Q. Le, F. Dong, K. Hirota, Quantum Inf. Process. 10, 63 (2011). `doi:10.1007/s11128-010-0177-y <https://doi.org/10.1007/s11128-010-0177-y>`__
.. [10] Y. Zhang et al., Quantum Inf. Process. 12, 2833 (2013). `doi:10.1007/s11128-013-0567-z <https://doi.org/10.1007/s11128-013-0567-z>`__
.. [11] M. G. Amankwah et al., Sci. Rep. 12, 7712 (2022). `arXiv:2110.04405 <https://arxiv.org/abs/2110.04405>`__
.. [12] V. Havlíček et al., Nature 567, 209 (2019). `arXiv:1804.11326 <https://arxiv.org/abs/1804.11326>`__
.. [13] H.-Y. Huang et al., Nat. Commun. 12, 2631 (2021). `arXiv:2011.01938 <https://arxiv.org/abs/2011.01938>`__
.. [14] A. Pérez-Salinas et al., Quantum 4, 226 (2020). `arXiv:1907.02085 <https://arxiv.org/abs/1907.02085>`__
.. [15] M. Schuld, R. Sweke, J. J. Meyer, Phys. Rev. A 103, 032430 (2021). `arXiv:2008.08605 <https://arxiv.org/abs/2008.08605>`__
.. [16] S. Shin, Y. S. Teo, H. Jeong, Phys. Rev. A 107, 012422 (2023). `arXiv:2206.12105 <https://arxiv.org/abs/2206.12105>`__
.. [17] B. Jaderberg et al., Phys. Rev. A 109, 042421 (2024). `arXiv:2309.03279 <https://arxiv.org/abs/2309.03279>`__
.. [18] G. Li et al., NeurIPS 2022. `arXiv:2206.08273 <https://arxiv.org/abs/2206.08273>`__
.. [19] M. Lindsey (2023). `arXiv:2311.12554 <https://arxiv.org/abs/2311.12554>`__
