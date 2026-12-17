"""Phase 6: Statistical robustness, sensitivity, time-to-hit, and OOD generalization."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit.ML.Cluster import Butina
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from src.acquisition import select_ei, select_random, select_ucb
from src.models import GPRSurrogate, RandomForestSurrogate

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
TABLES_DIR = ROOT / "results" / "tables"

# Active feature columns (drop 3 constant condition columns for clean PCA/scaling checks)
FEATURE_COLS_ALL = [f"{kind}_ecfp_pca_{i}" for kind in ("solv", "salt") for i in range(10)] + [
    "mol_wt_solv",
    "mol_wt_salt",
    "conc_salt_1",
    "theor_capacity",
    "amt_electrolyte",
]


def load_data():
    """Load leak-free features, labels, and metadata aligned by candidate_id."""
    features = pd.read_csv(DATA_DIR / "features.csv")
    labels = pd.read_csv(DATA_DIR / "labels.csv")
    metadata = pd.read_csv(DATA_DIR / "metadata.csv")
    assert (features["candidate_id"] == labels["candidate_id"]).all()
    assert (features["candidate_id"] == metadata["candidate_id"]).all()
    X = features[FEATURE_COLS_ALL].to_numpy(dtype=float)
    y = labels["norm_capacity_3"].to_numpy(dtype=float)
    return features, labels, metadata, X, y


def compute_morgan_bits(smiles_list: list[str], radius: int = 2, n_bits: int = 1024) -> np.ndarray:
    """Compute binary Morgan fingerprints from canonical SMILES."""
    gen = AllChem.GetMorganGenerator(radius=radius, fpSize=n_bits)
    arr = np.zeros((len(smiles_list), n_bits), dtype=float)
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            arr[idx] = np.array(gen.GetFingerprintAsNumPy(mol), dtype=float)
    return arr


def build_infold_features(
    solv_fp: np.ndarray,
    salt_fp: np.ndarray,
    extra_num: np.ndarray,
    train_idx: np.ndarray,
    pool_idx: np.ndarray,
    n_comp: int = 10,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit PCA strictly on observed training fingerprints and transform train & pool."""
    k_solv = min(n_comp, len(train_idx) - 1, solv_fp.shape[1])
    k_salt = min(n_comp, len(train_idx) - 1, salt_fp.shape[1])
    pca_solv = PCA(n_components=max(1, k_solv), random_state=seed)
    pca_salt = PCA(n_components=max(1, k_salt), random_state=seed)
    tr_solv = pca_solv.fit_transform(solv_fp[train_idx])
    pl_solv = pca_solv.transform(solv_fp[pool_idx])
    tr_salt = pca_salt.fit_transform(salt_fp[train_idx])
    pl_salt = pca_salt.transform(salt_fp[pool_idx])
    X_tr = np.hstack([tr_solv, tr_salt, extra_num[train_idx]])
    X_pl = np.hstack([pl_solv, pl_salt, extra_num[pool_idx]])
    return X_tr, X_pl


def _run_single_seed_strategy(
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    strategy: str,
    n_init: int,
    batch_size: int,
    budget: int,
    solv_fp: np.ndarray | None = None,
    salt_fp: np.ndarray | None = None,
    extra_num: np.ndarray | None = None,
    infold_pca: bool = False,
) -> list[dict]:
    """Execute one paired active-learning trajectory for a given seed and strategy."""
    rng = np.random.default_rng(seed)
    n_total = len(y)
    all_idx = np.arange(n_total)
    init_idx = rng.choice(all_idx, size=n_init, replace=False)
    observed = list(init_idx)
    pool = [i for i in all_idx if i not in set(observed)]

    n_rounds = budget // batch_size
    rows = [
        {
            "seed": seed,
            "strategy": strategy,
            "n_init": n_init,
            "round": 0,
            "queries": 0,
            "best_observed": float(np.max(y[observed])),
            "init_best": float(np.max(y[observed])),
            "mean_batch_y": np.nan,
        }
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for r in range(1, n_rounds + 1):
            if len(pool) < batch_size:
                break
            obs_arr = np.array(observed, dtype=int)
            pool_arr = np.array(pool, dtype=int)

            if strategy == "Random":
                sel_pos = select_random(len(pool_arr), batch_size, rng)
            else:
                if infold_pca and solv_fp is not None and salt_fp is not None and extra_num is not None:
                    X_tr, X_pl = build_infold_features(solv_fp, salt_fp, extra_num, obs_arr, pool_arr, seed=seed)
                else:
                    X_tr, X_pl = X[obs_arr], X[pool_arr]
                y_tr = y[obs_arr]

                if strategy.startswith("GPR"):
                    surrogate = GPRSurrogate(seed=seed)
                elif strategy.startswith("RF"):
                    surrogate = RandomForestSurrogate(n_estimators=200, random_state=seed)
                else:
                    raise ValueError(f"Unknown strategy: {strategy}")

                surrogate.fit(X_tr, y_tr)
                mu, sigma = surrogate.predict(X_pl)

                if strategy == "GPR-UCB (beta=0.5)":
                    sel_pos, _ = select_ucb(mu, sigma, batch_size, beta=0.5)
                elif strategy in ("GPR-UCB (beta=1.0)", "GPR-UCB-InfoldPCA (beta=1.0)"):
                    sel_pos, _ = select_ucb(mu, sigma, batch_size, beta=1.0)
                elif strategy == "GPR-UCB (beta=2.0)":
                    sel_pos, _ = select_ucb(mu, sigma, batch_size, beta=2.0)
                elif strategy == "GPR-EI (xi=0.01)":
                    sel_pos, _ = select_ei(mu, sigma, float(np.max(y_tr)), batch_size, xi=0.01)
                elif strategy in ("RF-UCB (beta=1.0)", "RF-UCB-InfoldPCA (beta=1.0)"):
                    sel_pos, _ = select_ucb(mu, sigma, batch_size, beta=1.0)
                else:
                    raise ValueError(f"Unknown acquisition rule: {strategy}")

            chosen = pool_arr[sel_pos]
            observed.extend(chosen.tolist())
            chosen_set = set(chosen.tolist())
            pool = [i for i in pool if i not in chosen_set]

            rows.append(
                {
                    "seed": seed,
                    "strategy": strategy,
                    "n_init": n_init,
                    "round": r,
                    "queries": r * batch_size,
                    "best_observed": float(np.max(y[observed])),
                    "init_best": rows[0]["init_best"],
                    "mean_batch_y": float(np.mean(y[chosen])),
                }
            )
    return rows


def run_benchmark_100seeds(
    X: np.ndarray,
    y: np.ndarray,
    solv_fp: np.ndarray,
    salt_fp: np.ndarray,
    extra_num: np.ndarray,
    n_seeds: int = 100,
    n_jobs: int = 12,
) -> pd.DataFrame:
    """Run 100-seed paired benchmark for N_init=15, budget=80 across 6+2 strategies."""
    strategies = [
        ("Random", False),
        ("GPR-UCB (beta=0.5)", False),
        ("GPR-UCB (beta=1.0)", False),
        ("GPR-UCB (beta=2.0)", False),
        ("GPR-EI (xi=0.01)", False),
        ("RF-UCB (beta=1.0)", False),
        ("GPR-UCB-InfoldPCA (beta=1.0)", True),
        ("RF-UCB-InfoldPCA (beta=1.0)", True),
    ]
    tasks = [
        (seed, strat, infold)
        for seed in range(n_seeds)
        for strat, infold in strategies
    ]
    results = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_run_single_seed_strategy)(
            X, y, seed, strat, 15, 5, 80, solv_fp, salt_fp, extra_num, infold
        )
        for seed, strat, infold in tasks
    )
    flat = [row for traj in results for row in traj]
    return pd.DataFrame(flat)


def run_ninit_sensitivity(
    X: np.ndarray,
    y: np.ndarray,
    n_seeds: int = 100,
    n_jobs: int = 12,
) -> pd.DataFrame:
    """Compare N_init in {5, 10, 15, 20} up to budget=80 across 100 paired seeds."""
    strategies = ["Random", "GPR-UCB (beta=1.0)", "GPR-EI (xi=0.01)", "RF-UCB (beta=1.0)"]
    n_inits = [5, 10, 15, 20]
    tasks = [(n_init, seed, strat) for n_init in n_inits for seed in range(n_seeds) for strat in strategies]
    results = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_run_single_seed_strategy)(X, y, seed, strat, n_init, 5, 80)
        for n_init, seed, strat in tasks
    )
    flat = [row for traj in results for row in traj]
    return pd.DataFrame(flat)


def paired_bootstrap_ci(
    diff: np.ndarray, n_boot: int = 10000, alpha: float = 0.05, seed: int = 42
) -> tuple[float, float, float]:
    """Compute mean paired difference and percentile bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100 * (alpha / 2)))
    hi = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return float(diff.mean()), lo, hi


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down adjustment to a list of p-values."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted.tolist()


def compute_statistical_comparisons(df_100: pd.DataFrame) -> pd.DataFrame:
    """Compute paired bootstrap 95% CIs, Wilcoxon, and t-tests vs Random at checkpoints & AULC."""
    strategies = [s for s in df_100["strategy"].unique() if s != "Random"]
    checkpoints = [20, 40, 60, 80]

    # Compute AULC (mean best_observed across rounds 1..16, i.e., normalized area)
    aulc = (
        df_100[df_100["queries"] > 0]
        .groupby(["strategy", "seed"])["best_observed"]
        .mean()
        .reset_index()
        .rename(columns={"best_observed": "aulc"})
    )

    records = []
    for metric_name, val_df in [
        *[(f"queries_{q}", df_100[df_100["queries"] == q].rename(columns={"best_observed": "val"})) for q in checkpoints],
        ("AULC", aulc.rename(columns={"aulc": "val"})),
    ]:
        ref = val_df[val_df["strategy"] == "Random"].set_index("seed")["val"]
        raw_p_wilcoxon = []
        temp_rows = []
        for strat in strategies:
            cur = val_df[val_df["strategy"] == strat].set_index("seed")["val"]
            aligned = pd.DataFrame({"strat": cur, "ref": ref}).dropna()
            diff = (aligned["strat"] - aligned["ref"]).to_numpy()
            mean_d, ci_lo, ci_hi = paired_bootstrap_ci(diff, n_boot=10000, seed=42)

            if np.allclose(diff, 0.0):
                p_wil = 1.0
                p_tt = 1.0
            else:
                _, p_wil = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
                _, p_tt = stats.ttest_rel(aligned["strat"], aligned["ref"])

            win_rate = float(np.mean(diff > 1e-12))
            tie_rate = float(np.mean(np.abs(diff) <= 1e-12))
            loss_rate = float(np.mean(diff < -1e-12))

            raw_p_wilcoxon.append(float(p_wil))
            temp_rows.append(
                {
                    "metric": metric_name,
                    "strategy": strat,
                    "n_seeds": len(diff),
                    "strat_mean": float(aligned["strat"].mean()),
                    "strat_sd": float(aligned["strat"].std(ddof=1)),
                    "random_mean": float(aligned["ref"].mean()),
                    "random_sd": float(aligned["ref"].std(ddof=1)),
                    "mean_diff": mean_d,
                    "boot_ci95_lo": ci_lo,
                    "boot_ci95_hi": ci_hi,
                    "p_wilcoxon": float(p_wil),
                    "p_ttest": float(p_tt),
                    "win_rate": win_rate,
                    "tie_rate": tie_rate,
                    "loss_rate": loss_rate,
                }
            )
        adj_p = holm_bonferroni(raw_p_wilcoxon)
        for row, ap in zip(temp_rows, adj_p):
            row["p_wilcoxon_holm"] = ap
            row["significant_holm_0.05"] = ap < 0.05
        records.extend(temp_rows)

    return pd.DataFrame(records)


def compute_time_to_hit(df_100: pd.DataFrame, budget: int = 80) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Perform right-censored time-to-hit analysis with Kaplan-Meier & log-rank tests."""
    thresholds = {
        "top_0.74": 0.74,
        "near_opt_0.80": 0.80,
        "global_opt_0.8276": 0.8275,
    }
    strategies = df_100["strategy"].unique().tolist()
    summary_rows = []
    curve_rows = []

    for th_name, th_val in thresholds.items():
        # Build survival table per strategy/seed
        surv_records = []
        for (strat, seed), grp in df_100.groupby(["strategy", "seed"]):
            grp = grp.sort_values("queries")
            hit_rows = grp[grp["best_observed"] >= th_val]
            if len(hit_rows) > 0:
                t = float(hit_rows.iloc[0]["queries"])
                event = 1
            else:
                t = float(budget)
                event = 0
            surv_records.append({"strategy": strat, "seed": seed, "time": t, "event": event})
        surv_df = pd.DataFrame(surv_records)

        ref_df = surv_df[surv_df["strategy"] == "Random"]
        for strat in strategies:
            sub = surv_df[surv_df["strategy"] == strat]
            kmf = KaplanMeierFitter()
            kmf.fit(sub["time"], event_observed=sub["event"], label=strat)

            # Cumulative hit probability = 1 - S(t)
            sf = kmf.survival_function_[strat]
            ci = kmf.confidence_interval_survival_function_
            lo_col = [c for c in ci.columns if "lower" in c][0]
            hi_col = [c for c in ci.columns if "upper" in c][0]
            for t_idx in sf.index:
                curve_rows.append(
                    {
                        "threshold": th_name,
                        "strategy": strat,
                        "queries": float(t_idx),
                        "cum_hit_prob": float(1.0 - sf.loc[t_idx]),
                        "ci_lo": float(1.0 - ci.loc[t_idx, hi_col]),
                        "ci_hi": float(1.0 - ci.loc[t_idx, lo_col]),
                    }
                )

            # Restricted Mean Time to Hit (RMST) over [0, budget]
            # Integral of survival function S(t) from 0 to budget
            times = np.array(sf.index, dtype=float)
            s_vals = np.array(sf.values, dtype=float)
            if times[-1] < budget:
                times = np.append(times, float(budget))
                s_vals = np.append(s_vals, s_vals[-1])
            rmst = float(np.sum(np.diff(times) * s_vals[:-1]))

            median_t = kmf.median_survival_time_
            if strat == "Random":
                p_logrank = np.nan
            else:
                lr = logrank_test(sub["time"], ref_df["time"], event_observed_A=sub["event"], event_observed_B=ref_df["event"])
                p_logrank = float(lr.p_value)

            summary_rows.append(
                {
                    "threshold": th_name,
                    "threshold_val": th_val,
                    "strategy": strat,
                    "n_seeds": len(sub),
                    "hit_count": int(sub["event"].sum()),
                    "censored_count": int((1 - sub["event"]).sum()),
                    "hit_rate": float(sub["event"].mean()),
                    "median_queries_km": float(median_t) if np.isfinite(median_t) else np.inf,
                    "rmst_queries": rmst,
                    "p_logrank_vs_random": p_logrank,
                }
            )

    return pd.DataFrame(summary_rows), pd.DataFrame(curve_rows)


def classify_solvent(smi: str) -> dict:
    """Assign chemical structural flags to a solvent SMILES using RDKit."""
    mol = Chem.MolFromSmiles(smi)
    ether_smarts = Chem.MolFromSmarts("[OX2]([#6])[#6]")
    ester_smarts = Chem.MolFromSmarts("[#6](=O)O[#6]")
    carbonate_smarts = Chem.MolFromSmarts("O=C(O[#6])O[#6]")
    has_ether = mol.HasSubstructMatch(ether_smarts)
    has_f = any(a.GetAtomicNum() == 9 for a in mol.GetAtoms())
    has_ring = mol.GetRingInfo().NumRings() > 0
    has_ester = mol.HasSubstructMatch(ester_smarts) or mol.HasSubstructMatch(carbonate_smarts)
    return {
        "has_ether": has_ether,
        "has_F": has_f,
        "has_ring": has_ring,
        "has_ester_carb": has_ester,
        "is_cyclic_ether": has_ether and has_ring and not has_ester,
    }


def butina_cluster_solvents(unique_smiles: list[str], dist_cutoff: float = 0.5) -> dict[str, int]:
    """Cluster unique solvents using Butina clustering on Tanimoto distance."""
    gen = AllChem.GetMorganGenerator(radius=2, fpSize=1024)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in unique_smiles]
    dists = []
    n = len(fps)
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend([1.0 - s for s in sims])
    clusters = Butina.ClusterData(dists, n, dist_cutoff, isDistData=True)
    mapping = {}
    for cid, members in enumerate(clusters):
        for m in members:
            mapping[unique_smiles[m]] = cid
    return mapping


def run_ood_generalization(
    X: np.ndarray,
    y: np.ndarray,
    metadata: pd.DataFrame,
    solv_fp: np.ndarray,
    salt_fp: np.ndarray,
    extra_num: np.ndarray,
) -> pd.DataFrame:
    """Evaluate GPR and RF generalization across chemical-class, salt, and Tanimoto OOD splits."""
    solv_flags = pd.DataFrame([classify_solvent(s) for s in metadata["solv_comb_sm"]])
    unique_solv = sorted(metadata["solv_comb_sm"].unique().tolist())
    cluster_map = butina_cluster_solvents(unique_solv, dist_cutoff=0.5)
    cluster_ids = metadata["solv_comb_sm"].map(cluster_map).to_numpy()

    # Identify top-3 largest Butina clusters for leave-cluster-out
    top_clusters = pd.Series(cluster_ids).value_counts().head(3).index.tolist()

    splits = [
        ("Leave-Salt-Out: LiFSI", metadata["salt_comb_sm"] == "O=S(=O)(F)[N-]S(=O)(=O)F.[Li+]"),
        ("Leave-Salt-Out: LiDFOB", metadata["salt_comb_sm"] == "O=C1O[B-](F)(F)OC1=O.[Li+]"),
        ("Leave-Salt-Out: LiPF6", metadata["salt_comb_sm"] == "F[P-](F)(F)(F)(F)F.[Li+]"),
        ("Chem-Class-OOD: Cyclic Ethers", solv_flags["is_cyclic_ether"]),
        ("Chem-Class-OOD: Fluorinated Solvents", solv_flags["has_F"]),
        ("Chem-Class-OOD: All Ethers", solv_flags["has_ether"]),
    ]
    for cid in top_clusters:
        splits.append((f"Butina-Cluster-OOD: C{cid}", cluster_ids == cid))

    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for split_name, test_mask in splits:
            test_mask = np.asarray(test_mask, dtype=bool)
            train_mask = ~test_mask
            tr_idx = np.where(train_mask)[0]
            te_idx = np.where(test_mask)[0]
            if len(tr_idx) < 10 or len(te_idx) < 5:
                continue

            for feat_mode in ("Upstream-PCA", "Infold-RDKit-PCA"):
                if feat_mode == "Upstream-PCA":
                    X_tr, X_te = X[tr_idx], X[te_idx]
                else:
                    X_tr, X_te = build_infold_features(solv_fp, salt_fp, extra_num, tr_idx, te_idx, seed=0)

                for model_name, model in [
                    ("GPR", GPRSurrogate(seed=0)),
                    ("RF", RandomForestSurrogate(n_estimators=200, random_state=0)),
                ]:
                    model.fit(X_tr, y[tr_idx])
                    mu_te, sigma_te = model.predict(X_te)
                    rmse = float(np.sqrt(mean_squared_error(y[te_idx], mu_te)))
                    r2 = float(r2_score(y[te_idx], mu_te)) if np.std(y[te_idx]) > 1e-12 else np.nan
                    rho, p_rho = stats.spearmanr(y[te_idx], mu_te)

                    # Top-5 recall within the OOD test set (if test set has high performers >= 0.60)
                    top_k = min(5, len(te_idx))
                    pred_top_idx = np.argsort(-mu_te)[:top_k]
                    true_top_idx = np.argsort(-y[te_idx])[:top_k]
                    top5_overlap = len(set(pred_top_idx) & set(true_top_idx)) / top_k

                    rows.append(
                        {
                            "split": split_name,
                            "feature_mode": feat_mode,
                            "model": model_name,
                            "n_train": len(tr_idx),
                            "n_test": len(te_idx),
                            "test_max_y": float(np.max(y[te_idx])),
                            "test_mean_y": float(np.mean(y[te_idx])),
                            "rmse": rmse,
                            "r2": r2,
                            "spearman_rho": float(rho) if np.isfinite(rho) else np.nan,
                            "mean_pred_sigma": float(np.mean(sigma_te)),
                            "top5_overlap": float(top5_overlap),
                        }
                    )
    return pd.DataFrame(rows)


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    features, labels, metadata, X, y = load_data()

    solv_fp = compute_morgan_bits(metadata["solv_comb_sm"].tolist(), radius=2, n_bits=1024)
    salt_fp = compute_morgan_bits(metadata["salt_comb_sm"].tolist(), radius=2, n_bits=512)
    extra_num = features[["mol_wt_solv", "mol_wt_salt", "conc_salt_1", "theor_capacity", "amt_electrolyte"]].to_numpy(dtype=float)

    print("1. Running 100-seed paired benchmark (N_init=15, budget=80)...")
    df_100 = run_benchmark_100seeds(X, y, solv_fp, salt_fp, extra_num, n_seeds=100, n_jobs=12)
    df_100.to_csv(TABLES_DIR / "phase6_100seed_trajectories.csv", index=False)

    print("2. Computing paired bootstrap 95% CIs & Wilcoxon/Holm tests...")
    df_stats = compute_statistical_comparisons(df_100)
    df_stats.to_csv(TABLES_DIR / "phase6_statistical_tests.csv", index=False)

    print("3. Computing right-censored Time-to-Hit (Kaplan-Meier & Log-Rank)...")
    df_tth, df_km = compute_time_to_hit(df_100, budget=80)
    df_tth.to_csv(TABLES_DIR / "phase6_time_to_hit_summary.csv", index=False)
    df_km.to_csv(TABLES_DIR / "phase6_km_curves.csv", index=False)

    print("4. Running N_init sensitivity (5, 10, 15, 20) across 100 seeds...")
    df_ninit = run_ninit_sensitivity(X, y, n_seeds=100, n_jobs=12)
    df_ninit.to_csv(TABLES_DIR / "phase6_ninit_sensitivity.csv", index=False)

    print("5. Running chemical-space OOD generalization & PCA scope audit...")
    df_ood = run_ood_generalization(X, y, metadata, solv_fp, salt_fp, extra_num)
    df_ood.to_csv(TABLES_DIR / "phase6_ood_generalization.csv", index=False)

    print("Phase 6 computation complete!")


if __name__ == "__main__":
    main()
