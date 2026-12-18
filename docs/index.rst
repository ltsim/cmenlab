cmenlab
=======

**cmenlab** benchmarks metaheuristic optimizers on top of
`cmenpy <https://pypi.org/project/cmenpy/>`_,
`menzoo <https://pypi.org/project/menzoo/>`_ and
`tsp-core <https://pypi.org/project/tsp-core/>`_. There is no CLI—you declare a
benchmark class in Python, run trials across dimensions and ``(epoch, pop_size)``
budgets, compute per-cell metrics and non-parametric hypothesis tests, and export
the entire benchmark into a single Excel, CSV, split-report, or HDF5 output.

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
