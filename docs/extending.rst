Extending
=========

Surrogates, objectives and optimisers are interchangeable. Contributions are welcome;
see ``CONTRIBUTING.md`` in the repository.

New surrogate
-------------

Any object with ``predict(X)`` works as a surrogate. Add ``predict_dist(X)`` returning
``(mean, std)`` to enable uncertainty-aware design. To give any scikit-learn regressor
an uncertainty estimate, wrap it in a
:class:`~cogniespinid.models.ensemble.BootstrapEnsemble`:

.. code-block:: python

   from sklearn.ensemble import RandomForestRegressor
   from cogniespinid import BootstrapEnsemble

   model = BootstrapEnsemble(RandomForestRegressor(n_estimators=200), n_members=10).fit(X, y)

New objective
-------------

Subclass :class:`~cogniespinid.objective.base_objective.BaseObjective`, implement
``predict_many(X)`` and ``evaluate_many(X, target)`` (both vectorised over rows of
``X``), and register the class in
:class:`~cogniespinid.objective.objective_type.ObjectiveType`.

New optimiser
-------------

Subclass :class:`~cogniespinid.optimizers.base_optimizer.BaseOptimizer`:

- draw random numbers from ``self.rng`` so that runs are reproducible;
- score candidates with ``self.objective.evaluate`` or, better, ``evaluate_many``;
- return an :class:`~cogniespinid.optimizers.optimization_result.OptimizationResult`;
- register the class in :class:`~cogniespinid.optimizers.optimizer_type.OptimizerType`
  and add its default settings to ``DEFAULT_OPTIMIZER_PARAMS`` in
  ``cogniespinid/design.py``.

Because :func:`cogniespinid.design` archives every evaluated candidate, a new optimiser
immediately supports recipe sets, instrument resolution and fixed parameters.

Development
-----------

.. code-block:: bash

   pip install -e ".[dev,docs]"
   pytest -q
   ruff check src tests
   sphinx-build -W docs docs/_build/html
