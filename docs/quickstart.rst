Quick start
===========

This example designs recipes for 250 nm poly(vinyl alcohol) (PVA) fibres from the 96
experiments of Ziabari et al. (2010) that ship with the repository.

Prepare the data
----------------

.. code-block:: bash

   python scripts/make_split.py    # writes data/dev.csv (76 rows) and data/test.csv (20 rows)

Command line
------------

.. code-block:: bash

   cogniespinid train --data data/dev.csv --out pva_model.joblib
   cogniespinid design --model pva_model.joblib --target 250 \
       --fix concentration=10 --step distance=0.5 voltage=0.5 flow_rate=0.05 \
       --objective ROBUST --n-recipes 5 --out recipes.csv

``train`` fits a bootstrap ensemble of 20 XGBoost models and saves it, with its feature
names, search bounds and training inputs, as a :class:`~cogniespinid.bundle.ModelBundle`.
Before saving, it runs the :ref:`model check <model-check>`; on ``data/dev.csv`` the
cross-validated R² is 0.89.

``design`` holds the concentration at 10 wt%, snaps distance, voltage and flow rate to
the resolution of the instrument, and prints five distinct recipes.

Python
------

.. code-block:: python

   import pandas as pd
   from xgboost import XGBRegressor
   from cogniespinid import BootstrapEnsemble, design

   dev = pd.read_csv("data/dev.csv")
   X, y = dev.drop(columns="diameter"), dev["diameter"]
   model = BootstrapEnsemble(
       XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8),
       n_members=20,
   ).fit(X.values, y.values)

   recipes = design(
       model, target=250, bounds=X,
       fixed={"concentration": 10},
       steps={"distance": 0.5, "voltage": 0.5, "flow_rate": 0.05},
       objective="ROBUST",
       objective_params={"uncertainty_weight": 1.0, "domain_weight": 100.0},
       reference_X=X.values, n_recipes=5,
   )
   print(recipes)

Reading the result
------------------

Each row of the returned :class:`pandas.DataFrame` is one recipe, best first:

=================  ==================================================================
Column             Meaning
=================  ==================================================================
parameters         one column per process parameter, in model input order
``predicted``      predicted output (ensemble mean)
``abs_error``      ``|predicted - target|``
``predicted_std``  spread across ensemble members (NaN for a single model)
``data_distance``  distance to the nearest training point, each parameter scaled to
                   [0, 1] over the search bounds (NaN without reference data)
=================  ==================================================================

``recipes.attrs`` holds the target, the tolerance used, and the number of candidates
evaluated and within tolerance.

A complete script is in the repository:

.. literalinclude:: ../examples/quickstart.py
   :language: python
   :caption: examples/quickstart.py
