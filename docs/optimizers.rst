Optimisers
==========

Seven optimisers share one interface
(:class:`~cogniespinid.optimizers.base_optimizer.BaseOptimizer`). Choose one with
``optimizer=`` in :func:`cogniespinid.design` or ``--optimizer`` on the command line.
:func:`~cogniespinid.design` uses the settings tuned in the original study, listed
below; override any of them with ``optimizer_params``:

.. code-block:: python

   recipes = design(model, target=250, bounds=X, optimizer="DE",
                    optimizer_params={"generations": 300})

All optimisers draw random numbers from a seeded generator, so runs are reproducible.

.. list-table::
   :header-rows: 1
   :widths: 14 36 50

   * - Name
     - Default settings in ``design``
     - Settings
   * - ``PSO``
       particle swarm
     - ``n_iter=50, n_particles=50, w_max=0.9, w_min=0.3, c1=1.5, c2=1.5,
       max_velocity=0.3, early_stop_patience=20``
     - inertia decays from ``w_max`` to ``w_min``; ``c1``/``c2`` cognitive and social
       weights; ``max_velocity`` as a fraction of each parameter's range
   * - ``DE``
       differential evolution
     - ``population_size=70, generations=170, crossover_rate=0.6,
       mutation_factor=0.6, strategy="rand/1/bin", early_stop_patience=20``
     - ``strategy`` is ``"rand/1/bin"`` (evaluated in batches) or
       ``"current-to-best/1/bin"``
   * - ``GA``
       genetic algorithm
     - ``population_size=50, generations=100, crossover_rate=0.8,
       mutation_rate=0.05, mutation_scale=0.2``
     - Gaussian mutation with standard deviation ``mutation_scale`` (parameter units),
       applied with probability ``mutation_rate``
   * - ``SA``
       simulated annealing
     - ``initial_temperature=200, cooling_rate=0.98, iterations_per_temp=50,
       step_size=0.2, early_stop_patience=20``
     - Gaussian neighbour steps of standard deviation ``step_size`` (parameter units);
       geometric cooling
   * - ``BO``
       Bayesian optimisation
     - ``n_init=10, n_iter=50, acquisition_function="EI", kappa=2.5, xi=0.01,
       early_stop_patience=20``
     - Gaussian-process surrogate of the loss; acquisition ``"EI"``, ``"PI"`` or
       ``"UCB"`` (``kappa`` for UCB, ``xi`` for EI/PI)
   * - ``RANDOM_SEARCH``
     - ``n_iter=50``
     - uniform sampling within the bounds
   * - ``GRID_SEARCH``
     - ``steps_per_param=5``
     - regular grid of ``steps_per_param`` levels per parameter, or explicit
       ``param_levels`` (one list per parameter)

``early_stop_patience`` stops a run after that many iterations (or generations) without
improvement.

JSON pipelines
--------------

For scripted studies, a pipeline can be defined in JSON and built with
:class:`~cogniespinid.pipeline_factory.PipelineFactory`:

.. code-block:: json

   {
     "boundaries": {"method": "minmax"},
     "objective": {"type": "ROBUST",
                   "params": {"uncertainty_weight": 1.0, "domain_weight": 100.0}},
     "optimizer": {"optimizer_type": "PSO", "n_iter": 50, "n_particles": 50,
                   "w_max": 0.9, "w_min": 0.3, "c1": 1.5, "c2": 1.5,
                   "max_velocity": 0.3, "early_stop_patience": 20, "seed": 0}
   }

.. code-block:: python

   import json
   from cogniespinid.pipeline_factory import PipelineFactory

   pipeline = PipelineFactory.create_pipeline(json.load(open("pipeline.json")), data_x=X, model=model)
   result = pipeline.run(target=250)
   print(result.best_candidates, result.best_prediction)

``boundaries`` may also be ``{"method": "fixed", "values": [[min, max], ...]}``. The
evaluation configs of the original study (``paper/<optimizer>/eval_config.json``) are
complete examples.
