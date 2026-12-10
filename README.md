# 🔬 eSpinID: Inverse Design Framework for Electrospun Nanofibers

**eSpinID** (**E**lectro**Spin**ning **I**nverse **D**esign) is a Python package that implements a robust, data-driven framework for predicting and controlling the diameter of electrospun nanofibers. It moves beyond traditional trial-and-error methods by integrating a high-fidelity surrogate model with advanced optimization techniques to determine the optimal process parameters for a specified target fiber diameter.

This package provides the code supporting the article:

Mahdian, M., Ender, F. & Pardy, T. A surrogate-based inverse design framework for targeted diameter control of electrospun nanofibers. *Scientific Reports* 16, 11034 (2026). https://doi.org/10.1038/s41598-026-40692-3

The code as published with the article is tagged [`v1.0.0`](https://github.com/taltechloc/cogni-e-spin-inverse-design/tree/v1.0.0). If you use eSpinID, please cite the article (see `CITATION.cff`).

## 🌟 Core Methodology

The framework relies on a two-stage approach:

1.  **Surrogate Modeling:** An **Extreme Gradient Boosting (XGBoost)** model acts as a reliable "digital twin," predicting the fiber diameter from four key process parameters. XGBoost delivered the highest predictive accuracy with a test $R^{2}$ of $0.890$.
2.  **Inverse Optimization:** The trained XGBoost model is integrated with **Particle Swarm Optimization (PSO)**. The optimization routine finds the experimentally feasible input parameters that minimize the error between the model's prediction and the desired target diameter ($d_{target}$). In the article, PSO achieved the highest accuracy, with an $R^{2}$ of $0.991$ and a mean absolute error (MAE) of $\approx 1.777\text{ nm}$.

## 💻 Installation

### Prerequisites

Python 3.10 or newer is required. Using a virtual environment is recommended.

```bash
git clone https://github.com/taltechloc/cogni-e-spin-inverse-design.git
cd cogni-e-spin-inverse-design
pip install -e .            # core package (import name: espinid)
pip install -e ".[analysis]"  # optional: SHAP, seaborn and Jupyter for the notebooks
```

### 💾 Data

The 96 PVA experiments of Ziabari et al. (2010) are included in `data/`. They are extracted from the open [electrospinning-data.org](https://electrospinning-data.org) database (release v5, [doi:10.5281/zenodo.25019659](https://doi.org/10.5281/zenodo.25019659), CC BY 4.0). See `data/README.md` for details and attribution.

To refresh the data and recreate the development/test split used in the article:

```bash
python scripts/fetch_esd_data.py   # download the latest release and extract the Ziabari subset
python scripts/make_split.py       # data/dev.csv (76 rows) and data/test.csv (20 rows)
```

Columns of `data/ziabari2010_pva.csv`:

| Feature Name | Description                              |
|--------------|------------------------------------------|
| concentration | Solution Concentration (wt%)             |
| distance      | Tip-to-Collector Distance (cm)           |
| voltage       | Applied Voltage (kV)                     |
| flow_rate     | Feed Rate (mL/h)                         |
| diameter      | Target Output (Average Fiber Diameter (nm)) |

### 🧪 Reproducing Manuscript Figures and Tables
All scripts necessary to rerun the full analysis, including EDA, regression model benchmarking, and optimization, are located in the `paper/` folder. Run every held-out evaluation with `python paper/run_all.py`, or a single one from its own directory, for example `cd paper/pso && python pso_eval.py`.

This folder contains:

Run Codes: Scripts to execute the core inverse design workflow.

Jupyter Notebooks (.ipynb): Files containing the Exploratory Data Analysis (EDA) and benchmarking of the eleven regression models (Table 3, Figure 6).

Log Files: Detailed output logs for the optimization performance comparison.

The full analysis workflow includes:

Training and 5-fold cross-validation of all eleven regression models.

SHAP analysis on the XGBoost model (Figure 7), which confirmed applied voltage and solution concentration as the most influential factors.

Hyperparameter tuning and comparison of all seven optimization methods.

### 🔗 Code and Data Availability

#### Code Repository
The code for this study is publicly available on GitHub at:

https://github.com/taltechloc/cogni-e-spin-inverse-design.git
#### Data Source
The experimental data (96 trials on poly(vinyl alcohol) or PVA) used to train the surrogate model was sourced from:

Ziabari, M., Mottaghitalab, V. & Haghi, A. process. A new approach for optimization of electrospun nanofiber formation process. Korean J. Chem. Eng.

 27(1), 340–354 (2010). https://doi.org/10.1007/s11814-009-0309-1 

### 📜 Authors and Funding
Authors: Mehrab Mahdian, Ferenc Ender, and Tamas Pardy.

Funding: This study was funded by Estonian Research Council PSG897.
