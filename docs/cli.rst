Command-line interface
======================

The ``cogniespinid`` command has two subcommands: ``train`` fits and checks a surrogate,
``design`` proposes recipes from a saved model.

.. code-block:: bash

   cogniespinid train --data data/dev.csv --out pva_model.joblib
   cogniespinid design --model pva_model.joblib --target 250 \
       --fix concentration=10 --step distance=0.5 voltage=0.5 flow_rate=0.05 \
       --objective ROBUST --n-recipes 5 --out recipes.csv

Exit status: 0 on success; 2 when ``train --strict`` finds that the model fails the
model check.

.. argparse::
   :module: cogniespinid.cli
   :func: build_parser
   :prog: cogniespinid
