Qsun Online
===========

`Qsun Online <https://chuongquoc1413017.github.io/Qsun/online/>`__ runs Qsun in the browser. There is nothing to install and no account: Python is compiled for the browser (`Pyodide <https://pyodide.org>`__), so programs and data stay on your computer.

.. button-link:: https://chuongquoc1413017.github.io/Qsun/online/
   :color: primary

   Open Qsun Online

Circuit
-------

Choose a gate and click a wire, or drag the gate. Up to 10 qubits; every change is simulated at once.

- **Play**: watch the state change gate by gate, or drag the slider to any moment. Every gate :math:`U` is applied gradually, as :math:`U^t` with :math:`0 \le t \le 1`, and these states are computed by Qsun. With noise, only the states between two steps are computed, and the page mixes them.
- **Results**: probabilities, amplitudes, shots, the Bloch vector of every qubit and the expectation value of a Pauli string. The colour of a bar is the phase of the amplitude. Drag a Bloch sphere to turn the view.
- **Steps**: the arrows under the circuit show the state after each column.
- **Plot against angle**: select a rotation to see the probabilities or an expectation value for angles from −2π to 2π.
- **Noise**: five channels after every gate and readout errors, with exact density matrices (up to 6 qubits).
- **Optimize**: an equivalent circuit from :doc:`Qsun.Qcompiler <compiler>`, with its cost before and after.
- **Import and export**: :doc:`OpenQASM <qasm>` in both directions, the Python program of the circuit, the drawing (SVG), the data (CSV) and a link that contains the circuit and its settings.

Python
------

An editor with examples of every part of the package. Figures appear under the text. *Add data file* makes a file available to ``open``, and files written by the program can be downloaded. ``scipy``, ``networkx`` and other packages of Pyodide are downloaded when a program imports them.

Notebooks
---------

The :doc:`example notebooks <examples>` with their text and formulas, ready to run and change. Your own ``.ipynb`` files can be opened too. The comparison notebook is not included: it needs Qiskit, PennyLane, Cirq and Qulacs.

Limits
------

- Only the NumPy backend, on one core, with at most 4 GB of memory. :doc:`Install Qsun <install>` for large circuits.
- The default integers of NumPy have 32 bits in the browser: ``2**np.arange(40)`` overflows without an error. Write ``np.arange(40, dtype=np.int64)`` or use Python integers. Qsun itself is tested in the browser.
- *Stop* restarts Python, so the variables of a notebook are lost.
- ``input()`` does not work.

Links to an example or a notebook
---------------------------------

``online/#example=vqe`` opens an example of the editor and ``online/#notebook=Tutorial_Qsun`` a notebook. A link never runs a program by itself.
