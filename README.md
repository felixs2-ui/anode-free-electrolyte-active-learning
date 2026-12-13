# Project 3: Electrolyte Active Learning (Retrospective CPU Simulation)

基于 Ma 等人 *Nature Communications* (2025) 无负极锂金属电池电解液筛选研究（[DOI: 10.1038/s41467-025-63303-7](https://doi.org/10.1038/s41467-025-63303-7)）构建的本地 CPU 可复现工程，包含原论文图表复现与零数据泄露回顾性主动学习模拟。

## 目录结构

- `reference/AL-anode-free/` — 官方 GitHub 仓库克隆（commit `9a39fe5`，未纳入本仓库，如需从零复现 `01_reproduce_figure.ipynb` 与 `02_data_cleaning.ipynb` 请自行克隆）
- `data/raw/` — Zenodo 公开数据集归档（`AL-anode-free.zip`，未纳入本仓库）
- `data/processed/` — 清洗后的零泄露数据表（`features.csv`、`labels.csv`、`metadata.csv`、`cleaning_summary.json`，共 159 个可比唯一候选）
- `src/` — 核心模块：
  - `survey.py` — 数据集与仓库盘点脚本
  - `data_processing.py` — 条件筛选、去重与零泄露特征/标签分离
  - `models.py` — 基于 `StandardScaler` + `GaussianProcessRegressor` 的代理模型（每轮仅在已观测训练集上拟合）
  - `acquisition.py` — `UCB`（$\mu + \beta\sigma$）与 `Random Sampling` 采集策略
- `notebooks/` — 可从头顺序运行的 Jupyter Notebooks：
  1. `01_reproduce_figure.ipynb` — 复现论文 Fig 2c & 2d（醚类/纯醚类溶剂比例演化）
  2. `02_data_cleaning.ipynb` — 数据清洗与零泄露审计
  3. `03_active_learning_simulation.ipynb` — 10 随机种子回顾性主动学习闭环模拟（`N_init=15`, `batch=5`, `budget=80`）
  4. `04_results_analysis.ipynb` — 策略对比曲线、门槛分析与 $\sigma(x)$ 探索案例拆解
  5. `05_coldstart_ablation.ipynb` — 冷启动（`N_init=5`, `budget=90`）下 6 组策略/代理模型消融对比（Random、GPR-UCB $\beta\in\{0.5,1.0,2.0\}$、GPR-EI、RF-UCB）
- `results/figures/` — `reproduced_figure.png`、`strategy_comparison.png` 与 `coldstart_ablation_comparison.png`
- `results/tables/` — `reproduced_fig2cd_fractions.csv`、`query_history.csv`、`performance_summary.csv`、`threshold_analysis.csv` 及 `coldstart_*.csv`
- `report/` — `phase1.md` 调研记录与 `project_summary.md` 最终科学总结报告

## 环境配置与运行顺序

推荐使用项目虚拟环境 `.venv`（Python 3.13 + `requirements.txt`）：

```powershell
.venv\Scripts\jupyter-nbconvert.exe --to notebook --execute --inplace notebooks/01_reproduce_figure.ipynb
.venv\Scripts\jupyter-nbconvert.exe --to notebook --execute --inplace notebooks/02_data_cleaning.ipynb
.venv\Scripts\jupyter-nbconvert.exe --to notebook --execute --inplace notebooks/03_active_learning_simulation.ipynb
.venv\Scripts\jupyter-nbconvert.exe --to notebook --execute --inplace notebooks/04_results_analysis.ipynb
.venv\Scripts\jupyter-nbconvert.exe --to notebook --execute --inplace notebooks/05_coldstart_ablation.ipynb
```

## 核心结果速览

- **论文图表复现**：Fig 2c & 2d 全部 56 个统计数值与原仓库一致。
- **主动学习对比（`N_init=15`, `budget=80`, 10 个随机种子）**：
  - **UCB (GPR, $\beta=1.0$)**：第 60 次查询均值 `0.8161 ± 0.0242`，第 65 次查询起稳定至 `0.8218 ± 0.0182`（9/10 种子命中池内全局最优 `0.8276`）。
  - **Random Sampling**：第 80 次查询均值 `0.8161 ± 0.0242`（8/10 种子命中 `0.8276`）。
- **冷启动消融对比（`N_init=5`, `budget=90`, 10 个随机种子，零初始高分命中）**：
  - **Random Sampling**：90 次查询后均值 `0.7926 ± 0.0377`，仅 `5/10` 种子命中全局最优 `0.8276`。
  - **全部 5 组主动学习策略（GPR-UCB $\beta\in\{0.5,1.0,2.0\}$、GPR-EI、RF-UCB）**：均实现 `10/10 (100%)` 命中全局最优，其中 `RF-UCB (beta=1.0)` 平均仅需 `38.5` 次查询（中位数 `35.0`）即锁定全局最优。
- 详细分析与局限性讨论见 [report/project_summary.md](report/project_summary.md)。
