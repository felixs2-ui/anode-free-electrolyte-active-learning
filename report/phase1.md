# Project 3 · Phase 1 survey

## Sources and environment

GitHub [AmanchukwuLab/AL-anode-free](https://github.com/AmanchukwuLab/AL-anode-free/tree/9a39fe5c50b66470eedb9b3fbd0efb7314709f64) cloned under reference/AL-anode-free. [Zenodo record](https://zenodo.org/api/records/16174975) saved in report/record.json. Only file data/raw/AL-anode-free.zip, 91,692,564 bytes, MD5 1f1eccac289ebe39244946d6f15b635e. No skips. ZIP read directly, no duplicate extraction. Run python src/survey.py from project root to validate MD5 and rebuild report/files.csv (bytes, SHA256, matching Git path) and report/tables.csv (CSV records excluding header and blank lines, width checks and ordered original headers). Archive paths use !/.

Python 3.13.14 with numpy 2.3.5, pandas 2.3.3, scikit-learn 1.8.0, matplotlib 3.10.8, seaborn 0.13.2, scipy 1.17.1. Project .venv inherits those system packages and adds rdkit 2026.9.3, jupyter 1.1.1 and nbconvert 7.18.0. All nine imported successfully using .venv/Scripts/python.exe. report/install.log includes a PowerShell NativeCommandError wrapper on pip's update notice. Additional notebook imports thermo, optuna and shap are absent. Static audit only. No pickles loaded, no notebook execution or checkpoint compatibility test. See upstream environment.yaml before reproducing.

## notebooks/manuscript-plots

Paths below are repository-relative. All three import numpy, pandas, matplotlib, seaborn, sklearn and RDKit.

- functional_group_classification.ipynb — Fig 2c and 2d, ether and ether-only fractions among suggestions and experimentally labeled molecules. Also imports thermo. Reads datasets/label_unlabel_all_uniq_solvents.csv, datasets/in-house_label_data.csv (correct the notebook's ../../../datasets to ../../datasets), datasets/label_all_batches_feat.csv and datasets/batch-N/top_K_suggestions_batchN_uniq_solvents.csv for N=1–6 (K=10000 for 3–4, 5000 otherwise), plus datasets/batch-7/top_5000_suggestions_batch7_uniq_solvents_EI.csv (code uses lowercase ei). Writes datasets/label_unlabel_all_uniq_solvents_fgrp_class.csv.
- t-SNE_plot.ipynb — Fig 2f, batch acquisitions in embedded solvent space. Reads the classification output above, writes datasets/label_unlabel_all_uniq_solvents_fgrp_class_tsne.csv. Also imports scipy, optuna and thermo.
- shap_analysis.ipynb — Fig 2g SHAP summary, S14a–d feature plots, 2i prevalence and mean normalized capacity of three substructures. Reads datasets/label_batch1-6_feat.csv and models/batch-7/rq_batch7.pkl. Also uses shap and pickle.

## Interpretation

[Ma et al., Nature Communications 16, 8396 (2025)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12462480/) defines the screening response as cycle-20 discharge capacity divided by positive electrode theoretical capacity in anode-free cells. Li||Cu Coulombic efficiency alone does not capture full-cell retention. Fig 3b uses a separate cycle-3 baseline. The training and SHAP code select norm_capacity_3. Its mapping to cycle 20 follows the paper and Fig 2g context, not an explicit cycle dictionary in the CSV headers.

In notebooks/active-learning/active_learning_batch_7.ipynb, the two SMILES keys precede 25 standardized inputs (iloc[:,2:27]): ten ECFP principal components each for solvent and salt, both molecular weights, salt concentration, theoretical capacity and electrolyte amount. Capacity columns are outcomes. expt_test in the solvent pool codes untested as −1, initial as 0 and campaign batches as positive integers.

Four Gaussian process models (Matérn, pairwise, RBF-ESS, rational quadratic) provide predictive means and standard deviations. The BMA-style uncertainty combines within-model variance and squared deviations from the aggregate mean. Inspect the weights before reuse. Batch 7 evaluates each density at its own predicted mean and normalizes over candidates inside each model loop. This does not enforce weights summing to one across models per candidate. Expected improvement combines exploitation and exploration via σ[zΦ(z)+φ(z)], with z measured against the best training prediction plus epsilon in standard deviation units. Batch 7 ranks weighted EI and separately ranks the arithmetic mean of four predictions for greedy selection, retaining unique solvents.

## Coverage and limitations

Git has 22 CSVs, Zenodo has 21. All shared tables match line-for-line ignoring line endings. Only Git includes datasets/in-house_label_data.csv (58 × 51). The initial ZIP scan encountered a UnicodeDecodeError on binary AppleDouble metadata. The successful rerun inventories all bytes but excludes __MACOSX resource forks from table parsing. All 43 tables have consistent row widths. label_all_batches_feat.csv is 208 × 52, label_batch1-6_feat.csv is 199 × 50 and the three unique-solvent tables each have 388,013 records. Suggestion filenames are upper bounds, e.g. batch 7 has 4,346 EI and 4,996 greedy rows. Neither release includes virtual_search_space_1million.csv or batch 2–7 virtual search CSVs. The README directs users to [Box](https://uchicago.box.com/s/8ffdqrfgf7v4fogxi4nkzl2dlw6fuj72), outside this Zenodo download. Full pool acquisition replay requires these additional files.
