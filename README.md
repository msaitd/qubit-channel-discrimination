# The cost of enforcing antisymmetry in qubit channel discrimination

**Mehmet Sait Dündar** · Erciyes University, Kayseri, Türkiye · [ORCID](https://orcid.org/0000-0002-0336-4825)

When we swap two measurement axes, should a classifier reverse its choice of qubit channel? This repository contains the Python implementation for the manuscript above. In each trial, one of two equally likely channels acts between two projective measurements. The classifier sees the ordered axes and whether the outcomes agree.

The study separates the cost of enforcing decision reversal from the error of learning a rotation axis with limited calibration. The simulations use a classical CPU. They require neither quantum hardware nor an external dataset.

## Reproduce the study

Use a clean checkout and a virtual environment. The code was tested with CPython 3.14.11, NumPy 2.4.4 and Matplotlib 3.11.0. Allow about 400 MB of free space. Run these commands from the repository root, with Python assertions enabled (no `-O` or `PYTHONOPTIMIZE`).

```console
python -m pip install -r requirements.txt
python run_all.py
```

The runner generates synthetic calibration counts and probe axes, fits the decision rules, computes the analytical comparisons, checks the fits and draws the figures. It uses two seeded streams, with 200 paired replicates per stream and 1,024 held-out probe pairs per replicate. Each pair is evaluated in both orders. The two orders are not independent replicates.

All generated files stay in the local, ignored `results/` directory. The runner stops if that directory is non-empty. To check a previous run without overwriting it, use:

```console
python run_all.py --check-existing
```

For a quick check without generating any data files:

```console
python -m unittest -v verify
```

## From equations to code

The study code is distributed through this repository. [run_all.py](run_all.py) runs the following steps in order.

| Step | Command | Purpose |
| --- | --- | --- |
| 1 | `python experiment.py 1` | Generate and reload the synthetic designs and counts, then fit and score six rules. Equations (1)–(4), (16) and (21)–(23). |
| 2 | `python analyse.py` | Compute paired means and Monte Carlo standard errors, crossing brackets, exact rotation losses and local coefficients. Equations (13) and (17)–(20). |
| 3 | `python envelopes.py` | Construct extremal spectra and check the matrix and physical feasibility bounds. Equations (5)–(11a) and (A.1). |
| 4 | `python verify_tables.py` | Check design files and independently recalculate pooled and per-stream summaries, paired standard errors, crossing brackets and analytical tables. |
| 5 | `python verify.py` | Test the measurement model, order reversal, spectral boundary cases and tuning by direct row deletion. Check the stored scores. |
| 6 | `python refit_all.py` | Independently reselect penalties and refit all rules from the calibration data in matrix-entry coordinates. |
| 7 | `python plot.py` | Regenerate figures 1–4 locally from the computed tables. |

Steps 4–6 run in read-only mode with `--check-existing`. The table check requires the complete study grid, both random streams, all six CSV files, the run configuration and all design archives. It rejects missing or duplicate rows and non-finite numeric values. It compares the ratio-of-means uncertainty via a paired covariance calculation and checks the integral tables by separate quadrature. It never replaces stored tables with recalculated ones.

The argument to `experiment.py` sets the number of workers, not the number of replicates. [serial.py](serial.py) is equivalent to `python experiment.py 1`. Unlike the wrapper, the individual generation commands can overwrite existing files.

The fitted rules are skew least squares, full least squares, ridge, split ridge, a skew/ridge selector and an angle-informed rotation fit. Only the last rule receives the nominal rotation angle. The known-channel oracle is a scoring reference, not a fitted model.

## Independent numerical checks

After a full run, install the additional dependencies and run the independent checks:

```console
python -m pip install -r requirements-audit.txt
python crosscheck.py
```

This script uses SciPy and mpmath to check the decision loss, reconstruct physical channel pairs, integrate the loss bounds and recompute the structural share. It does not import the simulation code. Small floating-point differences can occur across numerical libraries.

## Data and licence

This repository contains source code and instructions only. Experimental data, numerical results, figures and submission files are not tracked. To check the manuscript supplements without generating new data, install the dependencies in `requirements.txt` and create an empty `results/` directory in the repository root. Copy the following files directly into it, without nesting them in subdirectories:

- **S1** (`S1_Designs.zip`): all 20 NPZ files containing probe designs and synthetic counts.
- **S2** (`S2_Results.zip`): all six CSV files and `run.json`. The archive also contains the protocol and data dictionary.

Run `python run_all.py --check-existing` and, with the additional dependencies installed, `python crosscheck.py`. Use a separate checkout for fresh simulations.

The code is available under the [MIT licence](LICENSE).
