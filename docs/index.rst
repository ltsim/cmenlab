cmenlab
=======

**cmenlab** benchmarks metaheuristic optimizers on top of
`cmenpy <https://pypi.org/project/cmenpy/>`_,
`menzoo <https://pypi.org/project/menzoo/>`_ and
`tsp-core <https://pypi.org/project/tsp-core/>`_. There is no CLI—you configure an
experimental protocol with ``cml.config(...)``, bind algorithms and seed with
``cml.profile(...)``, build an executor with ``cml.create(...)``, run trials across
dimensions and ``(epoch, population)`` budgets with ``benchmark.execute(...)``,
compute per-cell metrics and non-parametric hypothesis tests, and persist or export
results via HDF5, pandas, Excel, CSV, or split reports.

Installation
------------

Requires Python 3.11 to 3.14 and `uv <https://github.com/astral-sh/uv>`_.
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
