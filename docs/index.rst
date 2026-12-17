cmenlab
=========

**cmenlab** benchmarks metaheuristic optimizers on top of
`cmenpy <https://pypi.org/project/cmenpy/>`_,
`menzoo <https://pypi.org/project/menzoo/>`_ and
`tsp-core <https://pypi.org/project/tsp-core/>`_. It runs optimizers over
continuous, constrained engineering and combinatorial suites, computes statistical,
convergence and ECDF metrics, runs non-parametric hypothesis tests and exports each
benchmark into a single consolidated Excel, CSV, split-report or HDF5 document.

Installation
------------

Requires Python 3.11 to 3.15 and `uv <https://github.com/astral-sh/uv>`_.
From the repository root:

.. code-block:: bash

   uv sync --all-groups

For end-user installations with optional numba acceleration for custom
``@nb.njit`` / ``guvectorize`` kernels and ``opfunu`` batch evaluation:

.. code-block:: bash

   pip install "cmenlab[numba]"

Quick start
-----------

.. literalinclude:: ../examples/quickstart.py
   :language: python

.. toctree::
   :maxdepth: 2
   :caption: Contents

   guide
   architecture
   problems
   metrics
   cec
   examples
   api
