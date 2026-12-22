Testing
=======

The unit tests live in ``tests/`` and run with pytest from the repository root:

.. code:: bash

   pip install pytest
   python -m pytest tests -q

.. code:: bash

   QSUN_TEST_BACKEND=numba python -m pytest tests -q

The second command runs the tests that do not choose a backend themselves on the Numba backend. The tests check:

- every gate against an independent dense-matrix reference, on every backend (NumPy, NumPy with threads, gate fusion, Numba, and JAX when it is installed);
- that ``jax.jit``, ``jax.grad`` and ``jax.vmap`` over a circuit agree with the NumPy backend and with finite differences (skipped without JAX);
- that every gate is written to the gate log, so drawings, density matrices, OpenQASM and ``Qverify`` see it;
- OpenQASM round trips, the parser, lazy import, and agreement with Qiskit on random circuits (skipped without Qiskit);
- the ``Qnetwork`` protocols against their closed forms, plus codes, routing and sampling;
- every verification method of ``Qverify``;
- every simulator of ``Qsimulator`` against the dense state vector or density matrix;
- every pass of ``Qcompiler`` against the dense unitary, and every equivalence method on equal and on different circuits;
- known answers of ``Qalgorithm``, ``Qoptimization``, ``Qml``, ``Qnoise``, ``Qanalysis``, ``Qfinance``, ``Qphysics``, ``Qdata`` and ``Qsimulator``, and regression tests for fixed bugs;
- that invalid inputs raise an error (``tests/test_input_checks.py``);
- closed forms for encodings, entropies, network metrics, readout errors, portfolios and error-correcting codes (``tests/test_known_values.py``).

The GitHub workflow ``.github/workflows/tests.yml`` runs them on every push.
