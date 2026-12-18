# Simulation and Lattice-Test Scripts

This archive contains the Python scripts and numerical output tables for the paper *Computational Expressivity and Resource Complexity of Detailed-Balanced Equilibrium Computation in Chemical Reaction Networks*.

## Contents

- `run_simulations.py`: Integrates the mass-action ODE systems for the bivariate binding circuit (Section 2.4) and the trimerization/bimolecular-chain approximation (Section 5.4), performs Radau/BDF cross-checks and exact dimer-pool verification (Example 5.3), writes `data/*.csv` and `data/summary.json`, and generates `binding_computation.{pdf,svg,png}` and `trimer_approximation.{pdf,svg,png}`.
- `lattice_criterion.py`: Runs the exact integer lattice-spanning criterion for fixed molecularity $q$ (Section 4.2, Corollary 4.2).
- `data/`: Saved CSV tables and summary diagnostics (`summary.json`) used for the reported bounds and figures.
- `requirements.txt`: Python package versions used for the reported runs.

## Quick Start

```bash
pip install -r requirements.txt
python lattice_criterion.py
python run_simulations.py --plot-only
```

To re-run all ODE integrations from scratch (approximately 3 minutes):

```bash
python run_simulations.py
```
