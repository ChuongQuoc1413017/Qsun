Installation
============

.. tip::

   `Qsun Online <https://chuongquoc1413017.github.io/Qsun/online/>`__ needs no installation: circuits, programs and the example notebooks run in the browser (:doc:`guide <online>`). For large circuits or the faster backends, install Qsun as below.

Qsun needs Python and NumPy. The test suite runs on Python 3.10 and 3.12.

1. Download the source code:

   .. code-block:: bash

      git clone https://github.com/ChuongQuoc1413017/Qsun.git

2. Install NumPy:

   .. code-block:: bash

      pip install numpy

3. Run your scripts from the repository folder, or add that folder to your ``PYTHONPATH``. Check that Python finds Qsun:

   .. code-block:: python

      import Qsun
      print(Qsun.__version__)     # 2.0.0

Then continue with the :doc:`quickstart`.

Faster backends
---------------

These packages are optional. The gates stay the same: see :ref:`backends`.

.. tab-set::

   .. tab-item:: Numba (CPU)

      .. code-block:: bash

         pip install numba

      Compiled kernels on all the CPU cores, with gate fusion.

   .. tab-item:: CuPy (NVIDIA GPU)

      .. code-block:: bash

         pip install cupy-cuda12x

      Needs an NVIDIA GPU with CUDA 12.

   .. tab-item:: JAX

      .. code-block:: bash

         pip install jax

      Automatic differentiation, compilation and batching (``jax.grad``, ``jax.jit``, ``jax.vmap``). Use ``jax[cuda12]`` for a GPU.

Other optional packages
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Package
     - Used by
   * - ``matplotlib``
     - ``draw()``, network drawings, notebooks
   * - ``networkx``
     - ``QuantumNetwork.from_networkx`` and ``to_networkx``
   * - ``ripser``
     - faster persistent homology in ``Qdata``
   * - ``qiskit``
     - ``Qsun.Qperformance.Qverify.cross_check`` and the comparison notebook
   * - ``pytest``
     - the :doc:`test suite <testing>`

To build this website, install the packages of ``docs/requirements.txt`` and run this from the repository folder:

.. code-block:: bash

   sphinx-build -b html docs docs/_build/html

To build and open only Qsun Online, no package is needed:

.. code-block:: bash

   python docs/build_online.py
   python -m http.server 8000 -d docs/_build/html

The page is then at http://localhost:8000/online/.
