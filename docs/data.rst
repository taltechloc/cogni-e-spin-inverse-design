Data
====

Format
------

Training data are a CSV file with one row per experiment: one column per process
parameter and one column for the measured output. The bundled PVA data use:

==================  ===========================================
Column              Description
==================  ===========================================
``concentration``   solution concentration (wt%)
``distance``        tip-to-collector distance (cm)
``voltage``         applied voltage (kV)
``flow_rate``       feed rate (mL/h)
``diameter``        average fibre diameter (nm), the target
==================  ===========================================

Any other set of numeric parameters and any numeric output can be used; pass the
output column with ``cogniespinid train --target``. Replicate runs of the same
settings may appear as separate rows.

Bundled dataset
---------------

``data/ziabari2010_pva.csv`` holds the 96 PVA experiments of Ziabari et al. (2010),
extracted from release v5 of electrospinning-data.org
(`doi:10.5281/zenodo.25019659 <https://doi.org/10.5281/zenodo.25019659>`_, CC BY 4.0).

.. code-block:: bash

   python scripts/fetch_esd_data.py   # download the latest release, extract the PVA subset
   python scripts/make_split.py       # development/test split of the original study (76/20)

electrospinning-data.org
------------------------

`electrospinning-data.org <https://electrospinning-data.org>`_ is an open,
community-curated database of electrospinning experiments with versioned, DOI-bearing
releases. Reading data from a release ties every analysis to a citable dataset
version. New datasets are best contributed there, so that the whole community can use
them.

Is my dataset suitable?
-----------------------

Run the :ref:`model check <model-check>` first. Design works best on systematic,
multi-factor data from one laboratory or a few consistent ones, with every input varied
and replicate runs recorded. Data pooled from many studies with different materials and
set-ups often predict new settings poorly, and the check will say so.
