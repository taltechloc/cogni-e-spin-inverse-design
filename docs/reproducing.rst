Reproducing the studies
=======================

The repository contains the scripts, configurations and results of the studies built on
Cogni-e-SpinID. Run them from a clone, after ``pip install -e ".[analysis]"``.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - What
     - How
   * - Held-out evaluation of all seven optimisers
     - ``python paper/run_all.py`` (results in ``paper/<optimizer>/``)
   * - Optimiser hyperparameter tuning
     - ``cd paper/pso && python pso_parameter_tuning.py`` (likewise for the others)
   * - Exploratory analysis, regressor benchmark, SHAP
     - notebooks in ``paper/``
   * - Parameter-recovery study
     - ``python paper/extension/recovery_study.py && python paper/extension/analyze_recovery.py``
   * - Screening the data release for further datasets
     - ``python paper/extension/screen_datasets.py``
   * - Second polymer system (PAN, four studies)
     - ``python paper/extension/pan_study.py``
   * - Worked example and figures
     - ``python paper/extension/worked_example.py && python paper/extension/make_figures.py``

The code as published with the original article is tagged
`v1.0.0 <https://github.com/taltechloc/cogni-e-spin-inverse-design/tree/v1.0.0>`_.
Later corrections, some of which change optimiser results, are listed in the
:doc:`changelog`.
