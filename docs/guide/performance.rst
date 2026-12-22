.. _performance-qsun-1x-vs-20:

Performance
===========

A gate on n qubits touches 2ⁿ amplitudes, so time and memory double with every qubit. A state vector needs 16·2ⁿ bytes, or 8·2ⁿ bytes with ``Qubit(n, dtype=np.complex64)``: 4 GB for 28 qubits in double precision. For circuits with structure, the :doc:`other simulators <simulators>` avoid this growth.

Backends
--------

Four layers of ``RY``, ``RZ`` and a CNOT chain, on a 10-core Apple M4. With compiled kernels, all cores and gate fusion, Qsun is about five times faster than its NumPy backend at 26 qubits and close to Qiskit Aer.

.. figure:: ../_static/performance_backends_light.svg
   :figclass: only-light
   :alt: Run time of three Qsun backends from 20 to 26 qubits on a logarithmic scale. NumPy is slowest, Numba with 10 threads and fusion is fastest.

   Run time of three backends. A straight line means exponential growth.

.. figure:: ../_static/performance_backends_dark.svg
   :figclass: only-dark
   :alt: Run time of three Qsun backends from 20 to 26 qubits on a logarithmic scale. NumPy is slowest, Numba with 10 threads and fusion is fastest.

   Run time of three backends. A straight line means exponential growth.

.. csv-table:: Time in seconds
   :file: ../_static/performance_backends.csv
   :header-rows: 1
   :class: numbers

:ref:`backends` explains how to choose one.

Qsun 1.x and 2.0
----------------

One layer of ``H``, ``RY`` and ``RZ`` on every qubit, a CNOT chain, then ⟨Z⟩, on a 10-core Apple laptop with 16 GB of memory and the NumPy backend.

.. list-table::
   :header-rows: 1
   :class: numbers

   * - Qubits
     - Gates
     - Qsun 1.x
     - Qsun 2.0
   * - 14
     - 55
     - 0.35 s
     - 0.002 s
   * - 18
     - 71
     - 5.7 s
     - 0.05 s
   * - 24
     - 95
     - about 10 min (estimated)
     - 3.6 s
   * - 28
     - 111
     - out of memory
     - 94 s (48 s with ``complex64``)

Small variational circuits are also faster: a 4-qubit encoding circuit takes 0.09 ms in 2.0, against 0.16 ms in 1.x.

.. note::

   These times depend on the computer and on the circuit. The `comparison notebook <https://github.com/ChuongQuoc1413017/Qsun/blob/main/examples/Comparison_Qsun.ipynb>`__ measures Qsun against other simulators and can be run again on your machine.
