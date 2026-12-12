Cogni-e-SpinID
==============

**Cogni-e-SpinID** (Cogni-e-Spin **I**\ nverse **D**\ esign) answers the question
*"which electrospinning settings give me fibres of a given diameter?"*. It trains a
surrogate model on electrospinning experiments and searches the process space for
settings whose predicted diameter matches the target.

Several different settings usually give the same diameter: the process is
*equifinal*. Cogni-e-SpinID therefore returns a **ranked set of distinct recipes**,
not a single point. Each recipe comes with its predicted diameter, an uncertainty
estimate and its distance from the training data, and laboratory constraints such as a
fixed concentration or the resolution of the power supply are respected.

It is part of the Cogni-e-Spin family of open electrospinning resources, together with
the Cogni-e-SpinDB dataset and the `electrospinning-data.org
<https://electrospinning-data.org>`_ platform, from which it reads its data.

.. code-block:: bash

   pip install git+https://github.com/taltechloc/cogni-e-spin-inverse-design.git
   cogniespinid train  --data data/dev.csv --out pva_model.joblib
   cogniespinid design --model pva_model.joblib --target 250 --objective ROBUST

Features
--------

- **Recipe sets:** multi-start search that returns distinct recipes within a tolerance
  of the target.
- **Uncertainty-aware design:** a bootstrap ensemble gives a predictive spread; the
  ``ROBUST`` objective penalises uncertain recipes and recipes far from the data.
- **Laboratory constraints:** fixed parameters and instrument resolution.
- **Model check:** cross-validation on unseen settings before design, with a warning
  when the surrogate is too weak to trust.
- **Seven optimisers** behind one interface: PSO, DE, GA, SA, BO, random and grid search.
- **Interfaces:** Python API, command-line tool and JSON-configurable pipelines.
- **Evaluation tools:** held-out evaluation, hyperparameter tuning and a
  parameter-recovery benchmark.

.. toctree::
   :maxdepth: 2
   :caption: User guide

   installation
   quickstart
   concepts
   data
   cli
   optimizers

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api
   extending
   reproducing
   citing
   changelog
