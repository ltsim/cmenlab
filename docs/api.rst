API reference
=============

The main names are re-exported by the package: ``import cmenlab as cml``.

Declarative API
---------------

.. automodule:: cmenlab.declarative
   :members:

.. automodule:: cmenlab.search
   :members:

.. automodule:: cmenlab.frames
   :members:

Benchmarking
------------

.. automodule:: cmenlab.benchmarking.runner
   :members:

.. automodule:: cmenlab.benchmarking.stop
   :members:

.. automodule:: cmenlab.benchmarking.metrics
   :members:

.. automodule:: cmenlab.benchmarking.trial
   :members:

.. automodule:: cmenlab.benchmarking.evaluator
   :members:

Optimizers
----------

Optimizers are provided by ``menzoo`` (for example
``menzoo.get_optimizer("GreyWolfOptimizer")``, ``menzoo.get_optimizer("PSO")``,
``menzoo.get_optimizer("GA")``) or written as custom ``@cm.template`` classes,
and passed directly to :func:`cmenlab.profile`.

Measures
--------

.. automodule:: cmenlab.measures.base
   :members:

.. automodule:: cmenlab.measures.registry
   :members:

.. automodule:: cmenlab.measures.quality
   :members:

.. automodule:: cmenlab.measures.cost
   :members:

.. automodule:: cmenlab.measures.dynamics
   :members:

.. automodule:: cmenlab.measures.inference
   :members:

Problems
--------

.. automodule:: cmenlab.problems.base
   :members:

.. automodule:: cmenlab.problems.adapt
   :members:

.. automodule:: cmenlab.problems.registry
   :members:

.. automodule:: cmenlab.problems.opfunu_suite
   :members:

.. automodule:: cmenlab.problems.opfunu_batch
   :members:

.. automodule:: cmenlab.problems.cec_suite
   :members:

.. automodule:: cmenlab.problems.enoppy_suite
   :members:

.. automodule:: cmenlab.problems.tsp_suite
   :members:

Reporting
---------

.. automodule:: cmenlab.reporting.excel_exporter
   :members:

.. automodule:: cmenlab.reporting.csv_exporter
   :members:

.. automodule:: cmenlab.reporting.hdf5_exporter
   :members:
