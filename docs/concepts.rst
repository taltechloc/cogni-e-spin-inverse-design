Concepts
========

Inverse design
--------------

A *forward* model predicts the fibre diameter from process settings. Inverse design
asks the opposite question: given a target diameter :math:`t`, which settings
:math:`x` produce it? Cogni-e-SpinID answers it in two steps:

1. A **surrogate model** is trained on experiments to predict the output from the
   settings (by default XGBoost, optionally as a bootstrap ensemble).
2. An **optimiser** searches the process space, within bounds taken from the training
   data, for settings whose prediction is close to :math:`t`.

Any model with ``predict(X)`` can be used as the surrogate, and any of the seven
:doc:`optimisers <optimizers>` can do the search.

Recipe sets and equifinality
----------------------------

Electrospinning is *equifinal*: different combinations of concentration, distance,
voltage and flow rate give the same diameter, so the inverse problem is many-to-one.
A single optimum hides this, and it may lie where the surrogate has seen no data.

:func:`cogniespinid.design` therefore returns a **set** of recipes:

1. The optimiser is restarted ``n_restarts`` times with different seeds, and every
   candidate it evaluates is archived (:class:`~cogniespinid.objective.recording_objective.RecordingObjective`).
2. Candidates whose prediction lies within ``tolerance`` of the target are kept. The
   default tolerance is twice the best error found, and at least 1 % of the target.
3. ``n_recipes`` of them are chosen to be as different from each other as possible:
   greedy max-min selection in bounds-normalised space, starting from the best one.

The result is a short list of genuinely different ways to reach the target, from which
the experimenter can pick the one that suits the laboratory.

Uncertainty and distance to the data
------------------------------------

A :class:`~cogniespinid.models.ensemble.BootstrapEnsemble` trains several copies of a
regressor on bootstrap resamples of the data. The mean of the members is the
prediction :math:`\mu(x)`; their standard deviation :math:`\sigma(x)` estimates how
uncertain the model is at :math:`x`.

The ``ROBUST`` objective (:class:`~cogniespinid.objective.robust_objective.RobustObjective`)
uses both, together with the distance :math:`d(x)` from :math:`x` to the nearest
training point (every parameter scaled to [0, 1] over the search bounds):

.. math::

   L(x) = \bigl(\mu(x) - t\bigr)^2 + \lambda\,\sigma(x)^2 + \gamma\,d(x)^2 .

The first two terms are in output units squared (nm² for diameter). :math:`\lambda`
(``uncertainty_weight``) favours recipes the ensemble agrees on; :math:`\gamma`
(``domain_weight``) favours recipes close to conditions that were actually run. With
:math:`\lambda = \gamma = 0` the objective is the plain squared error (``SURROGATE``).
The command-line defaults are :math:`\lambda = 1` and :math:`\gamma = 100` nm².

Whatever the objective, every recipe reports ``predicted_std`` and ``data_distance``,
so the experimenter can see how far each recipe can be trusted.

Laboratory constraints
----------------------

- **Fixed parameters** (``fixed={"concentration": 10}``, ``--fix concentration=10``):
  the bounds of that parameter collapse to the given value, for example when a solution
  is already prepared.
- **Instrument resolution** (``steps={"voltage": 0.5}``, ``--step voltage=0.5``):
  candidates are rounded to the resolution *before* they are scored, so the optimiser
  only sees settings that can actually be dialled in.

.. _model-check:

Model check
-----------

Inverse design is only as reliable as the forward model it searches. Before a model is
used, :func:`cogniespinid.validation.cross_validate` estimates how well it predicts
settings it has **not** seen: k-fold cross-validation in which rows with identical
settings (replicates) always fall in the same fold. With ordinary random folds a
replicate of the test point can sit in the training data, and accuracy is overstated.

The report gives R², MAE, RMSE, the MAE of always predicting the mean (a baseline), and
the numbers of rows, distinct settings and folds. Below R² = 0.5 (``MIN_R2``)
the model is considered too weak for design:

- ``cogniespinid train`` runs the check by default, prints the result, stores it in the
  model bundle and warns when the model fails; ``--strict`` makes training fail instead.
- ``cogniespinid design`` repeats the warning when it loads a model that failed.

.. code-block:: python

   from xgboost import XGBRegressor
   from cogniespinid.validation import cross_validate, describe

   report = cross_validate(XGBRegressor(max_depth=3, n_estimators=200), X.values, y.values)
   print(describe(report))

Model bundles
-------------

A :class:`~cogniespinid.bundle.ModelBundle` stores the trained model with everything
needed to use it safely: feature names, target name, search bounds, the training inputs
(for the distance to the data), the model-check report and the package versions used.
Loading a bundle saved with a different major version of scikit-learn or XGBoost raises
a warning, because pickled models are not guaranteed to be portable.
