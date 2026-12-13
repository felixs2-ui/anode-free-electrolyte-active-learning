# Anode-Free Electrolyte Active Learning (Retrospective CPU Simulation)

A reproducible, leak-free Python workflow for reproducing key findings and benchmarking retrospective active learning strategies on anode-free lithium metal battery (LMB) electrolytes, based on Ma et al., *Nature Communications* (2025).

---

## Overview

This repository provides an end-to-end, CPU-reproducible pipeline covering:
1. **Manuscript Figure Reproduction (Fig. 2c & 2d)**: Tracks the evolution of ether-containing and ether-only solvent fractions across active learning recommendation batches and experimentally tested formulations, matching all 56 upstream statistics.
2. **Leak-Free Data Curation**: Filters the experimental dataset (`label_all_batches_feat.csv`) to comparable testing conditions (`conc_salt_1 = 1.0`, `theor_capacity = 150`, `amt_electrolyte = 50.0`), averages replicate measurements, and strictly isolates 25 pre-experimental input features from the target (`norm_capacity_3`, cycle-20 normalized discharge capacity) across **159 unique candidates**.
3. **Retrospective Active Learning Benchmark (`N_init = 15`, `budget = 80`)**: Compares Gaussian Process Regression with Upper Confidence Bound (`GPR-UCB`, $\beta = 1.0$) against `Random Sampling` across 10 random seeds (`0..9`), with `StandardScaler` fit strictly on observed training sets in every round.
4. **Cold-Start & Surrogate Ablation Study (`N_init = 5`, `budget = 90`)**: Stress-tests 6 strategies (`Random`, `GPR-UCB` with $\beta \in \{0.5, 1.0, 2.0\}$, `GPR-EI`, and `RF-UCB`) under zero initial top-performer hits across 10 random seeds.

---

## Key Results

### 1. Standard Retrospective Simulation (`N_init = 15`, `batch = 5`, `budget = 80`, 10 seeds)
| Strategy | Queries = 20 | Queries = 40 | Queries = 60 | Queries = 80 (Mean ± SD) | Global Optimum (`0.8276`) Hit Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Random Sampling` | 0.7790 ± 0.0581 | 0.8024 ± 0.0427 | 0.8080 ± 0.0321 | 0.8161 ± 0.0242 | 8 / 10 (80%) |
| `GPR-UCB (beta=1.0)` | **0.7844 ± 0.0376** | **0.8030 ± 0.0320** | **0.8161 ± 0.0242** | **0.8218 ± 0.0182** | **9 / 10 (90%)** |

- `GPR-UCB` reaches the final 80-query performance of `Random` (`0.8161`) in **60 queries** and plateaus at `0.8218` by **65 queries**.

### 2. Cold-Start Ablation (`N_init = 5`, `batch = 5`, `budget = 90`, 10 seeds, 0 baseline hits)
| Strategy | Queries = 45 | Queries = 60 | Queries = 75 | Queries = 90 (Mean ± SD) | Global Optimum (`0.8276`) Hit Rate | Mean / Median Queries to Hit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Random Sampling` | 0.7691 | 0.7756 | 0.7853 | 0.7926 ± 0.0377 | 5 / 10 (50%) | 46.0 / 35.0 |
| `GPR-UCB (beta=0.5)` | 0.7827 | **0.8161** | **0.8276** | **0.8276 ± 0.0000** | **10 / 10 (100%)** | 55.5 / 60.0 |
| `GPR-UCB (beta=1.0)` | 0.7754 | 0.8103 | 0.8218 | **0.8276 ± 0.0000** | **10 / 10 (100%)** | 58.5 / 60.0 |
| `GPR-UCB (beta=2.0)` | 0.7680 | 0.8087 | 0.8202 | **0.8276 ± 0.0000** | **10 / 10 (100%)** | 57.5 / 57.5 |
| `GPR-EI (xi=0.01)` | **0.7957** | **0.8161** | **0.8276** | **0.8276 ± 0.0000** | **10 / 10 (100%)** | 51.0 / 50.0 |
| `RF-UCB (beta=1.0)` | 0.7816 | 0.8122 | **0.8276** | **0.8276 ± 0.0000** | **10 / 10 (100%)** | **38.5 / 35.0** |

- Under strict cold-start (`N_init = 5`), `Random` fails to find the global optimum in half of the seeds (`5/10`), whereas **all five active learning strategies achieve 10/10 (100%) convergence**, with `RF-UCB` finding the optimum in **38.5 queries on average (median 35.0)**.

---

## Repository Structure

- `src/` — Core Python modules:
  - `survey.py` — Dataset and upstream repository audit script
  - `data_processing.py` — Condition filtering, deduplication, and leak-free feature/label separation
  - `models.py` — Surrogate models (`GaussianProcessRegressor` and `RandomForestRegressor` with per-round observed-only `StandardScaler`)
  - `acquisition.py` — `UCB`, `EI`, and `Random` acquisition functions
- `notebooks/` — Sequential Jupyter notebooks:
  1. `01_reproduce_figure.ipynb` — Reproduce manuscript Fig. 2c & 2d
  2. `02_data_cleaning.ipynb` — Data cleaning and zero-leakage audit
  3. `03_active_learning_simulation.ipynb` — 10-seed retrospective active learning simulation (`N_init = 15`, `budget = 80`)
  4. `04_results_analysis.ipynb` — Strategy comparison, threshold analysis, and uncertainty exploration case study
  5. `05_coldstart_ablation.ipynb` — Cold-start ablation across 6 strategies (`N_init = 5`, `budget = 90`)
- `data/processed/` — Leak-free processed tables (`features.csv`, `labels.csv`, `metadata.csv`, `cleaning_summary.json`)
- `results/figures/` — High-resolution (300 dpi) figures (`reproduced_figure.png`, `strategy_comparison.png`, `coldstart_ablation_comparison.png`)
- `results/tables/` — Simulation logs and summary CSV tables
- `report/` — Phase 1 dataset survey (`phase1.md`) and full project summary (`project_summary.md`)

---

## Setup & Execution

1. **Install dependencies** (Python 3.13+ recommended):
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Optional (only to re-run `01_reproduce_figure.ipynb` and `02_data_cleaning.ipynb` from raw upstream data)**:
   Clone the upstream repository into `reference/AL-anode-free/` (excluded from this repo to keep size lightweight):
   ```bash
   git clone https://github.com/AmanchukwuLab/AL-anode-free reference/AL-anode-free
   ```

3. **Run the simulation and analysis notebooks** (directly runnable from `data/processed/`):
   ```bash
   jupyter nbconvert --to notebook --execute --inplace notebooks/03_active_learning_simulation.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/04_results_analysis.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/05_coldstart_ablation.ipynb
   ```

---

## Citation & Attribution

This project builds upon the dataset, problem formulation, and original active learning framework published by Ma et al. Please cite the original article if you use the underlying data or findings:

```bibtex
@article{ma2025active,
  title={Active learning accelerates electrolyte solvent screening for anode-free lithium metal batteries},
  author={Ma, Peiyuan and Kumar, Ritesh and Wang, Ke-Hsin and Amanchukwu, Chibueze V.},
  journal={Nature Communications},
  year={2025},
  volume={16},
  pages={8396},
  doi={10.1038/s41467-025-63303-7}
}
```

- **Upstream Repository**: [AmanchukwuLab/AL-anode-free](https://github.com/AmanchukwuLab/AL-anode-free) (MIT License, Copyright (c) 2025 Ritesh Kumar)

---

## License & Copyright

- **Original Simulation & Analysis Code (`src/`, `notebooks/`, `report/`)**: Copyright (c) 2026 Felix. Released under the MIT License.
- **Third-Party Data & Upstream Reference**: Underlying electrolyte datasets and upstream reference workflows remain subject to the original publication and [AmanchukwuLab/AL-anode-free](https://github.com/AmanchukwuLab/AL-anode-free) MIT License terms.
