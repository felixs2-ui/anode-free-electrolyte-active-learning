"""Phase 7: RDKit chemical descriptors, SHAP/permutation stability, AL trajectory, and C0076 analogs."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold

from src.acquisition import select_ucb
from src.models import GPRSurrogate, RandomForestSurrogate

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
TABLES_DIR = ROOT / "results" / "tables"

SALT_MAP = {
    "O=S(=O)(F)[N-]S(=O)(=O)F.[Li+]": "LiFSI",
    "O=C1O[B-](F)(F)OC1=O.[Li+]": "LiDFOB",
    "F[P-](F)(F)(F)(F)F.[Li+]": "LiPF6",
}

RDKIT_FEATURE_COLS = [
    "solv_mw",
    "solv_logp",
    "solv_tpsa",
    "solv_hba",
    "solv_rot_bonds",
    "solv_ring_count",
    "solv_f_csp3",
    "solv_n_ether",
    "solv_n_cyclic_ether",
    "solv_n_fluorine",
    "solv_f_to_c",
    "solv_o_to_c",
    "solv_has_ester_carb",
    "salt_is_LiFSI",
    "salt_is_LiDFOB",
    "salt_is_LiPF6",
]


def extract_rdkit_features(metadata: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Extract chemically interpretable RDKit descriptors and functional group flags."""
    ether_smarts = Chem.MolFromSmarts("[OX2]([#6])[#6]")
    ester_smarts = Chem.MolFromSmarts("[#6](=O)O[#6]")
    carb_smarts = Chem.MolFromSmarts("O=C(O[#6])O[#6]")

    rows = []
    for _, row in metadata.iterrows():
        smi = row["solv_comb_sm"]
        mol = Chem.MolFromSmiles(smi)
        atoms = list(mol.GetAtoms())
        n_c = max(1, sum(1 for a in atoms if a.GetAtomicNum() == 6))
        n_f = sum(1 for a in atoms if a.GetAtomicNum() == 9)
        n_o = sum(1 for a in atoms if a.GetAtomicNum() == 8)

        ether_matches = mol.GetSubstructMatches(ether_smarts)
        n_ether = len(ether_matches)
        n_cyclic_ether = sum(1 for m in ether_matches if mol.GetAtomWithIdx(m[0]).IsInRing())
        has_ester_carb = int(mol.HasSubstructMatch(ester_smarts) or mol.HasSubstructMatch(carb_smarts))
        salt_name = SALT_MAP.get(row["salt_comb_sm"], "Other")

        rows.append(
            {
                "candidate_id": row["candidate_id"],
                "solv_comb_sm": smi,
                "salt_name": salt_name,
                "solv_mw": float(Descriptors.MolWt(mol)),
                "solv_logp": float(Descriptors.MolLogP(mol)),
                "solv_tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
                "solv_hba": int(rdMolDescriptors.CalcNumHBA(mol)),
                "solv_rot_bonds": int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
                "solv_ring_count": int(mol.GetRingInfo().NumRings()),
                "solv_f_csp3": float(rdMolDescriptors.CalcFractionCSP3(mol)),
                "solv_n_ether": int(n_ether),
                "solv_n_cyclic_ether": int(n_cyclic_ether),
                "solv_is_ether": int(n_ether > 0 and has_ester_carb == 0),
                "solv_is_cyclic_ether": int(n_cyclic_ether > 0 and has_ester_carb == 0),
                "solv_n_fluorine": int(n_f),
                "solv_is_fluorinated": int(n_f > 0),
                "solv_f_to_c": float(n_f / n_c),
                "solv_o_to_c": float(n_o / n_c),
                "solv_has_ester_carb": has_ester_carb,
                "salt_is_LiFSI": int(salt_name == "LiFSI"),
                "salt_is_LiDFOB": int(salt_name == "LiDFOB"),
                "salt_is_LiPF6": int(salt_name == "LiPF6"),
            }
        )
    df = pd.DataFrame(rows).merge(labels, on="candidate_id")
    return df


def compute_structure_property_stats(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute univariate correlations and chemical-group performance comparisons."""
    corr_rows = []
    for col in RDKIT_FEATURE_COLS:
        rho, p_val = stats.spearmanr(df[col], df["norm_capacity_3"])
        r_pear, p_pear = stats.pearsonr(df[col], df["norm_capacity_3"])
        corr_rows.append(
            {
                "feature": col,
                "spearman_rho": float(rho),
                "spearman_p": float(p_val),
                "pearson_r": float(r_pear),
                "pearson_p": float(p_pear),
            }
        )
    corr_df = pd.DataFrame(corr_rows).sort_values("spearman_rho", key=abs, ascending=False)

    group_rows = []
    for grp_name, col in [
        ("Ether (non-ester)", "solv_is_ether"),
        ("Cyclic Ether", "solv_is_cyclic_ether"),
        ("Fluorinated Solvent", "solv_is_fluorinated"),
        ("Ester / Carbonate", "solv_has_ester_carb"),
        ("Ring-Containing", "solv_ring_count"),
        ("LiFSI Salt", "salt_is_LiFSI"),
    ]:
        pos = df[df[col] > 0]["norm_capacity_3"]
        neg = df[df[col] == 0]["norm_capacity_3"]
        u_stat, p_u = stats.mannwhitneyu(pos, neg, alternative="two-sided")
        group_rows.append(
            {
                "group": grp_name,
                "n_pos": len(pos),
                "n_neg": len(neg),
                "pos_mean": float(pos.mean()),
                "pos_median": float(pos.median()),
                "pos_max": float(pos.max()),
                "pos_frac_gt05": float((pos >= 0.5).mean()),
                "neg_mean": float(neg.mean()),
                "neg_median": float(neg.median()),
                "neg_frac_gt05": float((neg >= 0.5).mean()),
                "p_mannwhitney": float(p_u),
            }
        )

    # Also salt breakdown
    for salt in ["LiFSI", "LiDFOB", "LiPF6"]:
        sub = df[df["salt_name"] == salt]["norm_capacity_3"]
        group_rows.append(
            {
                "group": f"Salt == {salt}",
                "n_pos": len(sub),
                "n_neg": len(df) - len(sub),
                "pos_mean": float(sub.mean()),
                "pos_median": float(sub.median()),
                "pos_max": float(sub.max()),
                "pos_frac_gt05": float((sub >= 0.5).mean()),
                "neg_mean": np.nan,
                "neg_median": np.nan,
                "neg_frac_gt05": np.nan,
                "p_mannwhitney": np.nan,
            }
        )
    return corr_df, pd.DataFrame(group_rows)


def compute_shap_and_permutation_stability(df: pd.DataFrame, n_seeds: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate SHAP & permutation importance stability across 10x 5-fold CV splits."""
    X = df[RDKIT_FEATURE_COLS].to_numpy(dtype=float)
    y = df["norm_capacity_3"].to_numpy(dtype=float)

    shap_records = []
    perm_records = []
    cv_r2s = []
    shap_oof = np.zeros_like(X)

    for seed in range(n_seeds):
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        seed_shap = np.zeros_like(X)
        seed_perm = np.zeros((5, X.shape[1]))
        oof_pred = np.zeros_like(y)

        for fold, (tr_idx, te_idx) in enumerate(kf.split(X)):
            rf = RandomForestRegressor(n_estimators=300, random_state=seed * 10 + fold)
            rf.fit(X[tr_idx], y[tr_idx])
            oof_pred[te_idx] = rf.predict(X[te_idx])

            explainer = shap.TreeExplainer(rf)
            sv = explainer.shap_values(X[te_idx])
            seed_shap[te_idx] = sv

            pi = permutation_importance(rf, X[te_idx], y[te_idx], n_repeats=10, random_state=seed * 10 + fold)
            seed_perm[fold] = pi.importances_mean

        if seed == 0:
            shap_oof = seed_shap.copy()

        ss_res = np.sum((y - oof_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        cv_r2s.append(1.0 - ss_res / ss_tot)

        mean_abs_shap = np.mean(np.abs(seed_shap), axis=0)
        mean_perm = np.mean(seed_perm, axis=0)
        for j, feat in enumerate(RDKIT_FEATURE_COLS):
            shap_records.append({"seed": seed, "feature": feat, "mean_abs_shap": float(mean_abs_shap[j])})
            perm_records.append({"seed": seed, "feature": feat, "perm_importance": float(mean_perm[j])})

    shap_df = pd.DataFrame(shap_records)
    perm_df = pd.DataFrame(perm_records)

    summary_shap = (
        shap_df.groupby("feature")["mean_abs_shap"]
        .agg(["mean", "std"])
        .rename(columns={"mean": "shap_mean", "std": "shap_std"})
    )
    summary_perm = (
        perm_df.groupby("feature")["perm_importance"]
        .agg(["mean", "std"])
        .rename(columns={"mean": "perm_mean", "std": "perm_std"})
    )
    summary = summary_shap.join(summary_perm).reset_index().sort_values("shap_mean", ascending=False)
    summary["cv_r2_mean"] = float(np.mean(cv_r2s))
    summary["cv_r2_std"] = float(np.std(cv_r2s))

    # Save OOF SHAP values for seed 0 for beeswarm / dependence plots
    oof_df = pd.DataFrame(shap_oof, columns=[f"shap_{c}" for c in RDKIT_FEATURE_COLS])
    oof_df["candidate_id"] = df["candidate_id"].values
    oof_df["norm_capacity_3"] = y
    return summary, oof_df


def analyze_al_selection_trajectory(
    features: pd.DataFrame, df_chem: pd.DataFrame, n_seeds: int = 20
) -> pd.DataFrame:
    """Track per-round chemical composition & exploration/exploitation metrics across 20 seeds."""
    feat_cols = [c for c in features.columns if c != "candidate_id"]
    X = features[feat_cols].to_numpy(dtype=float)
    y = df_chem["norm_capacity_3"].to_numpy(dtype=float)

    gen = AllChem.GetMorganGenerator(radius=2, fpSize=1024)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in df_chem["solv_comb_sm"]]

    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for strat_name in ("GPR-UCB (beta=1.0)", "RF-UCB (beta=1.0)"):
            for seed in range(n_seeds):
                rng = np.random.default_rng(seed)
                all_idx = np.arange(len(y))
                init_idx = rng.choice(all_idx, size=15, replace=False)
                observed = list(init_idx)
                pool = [i for i in all_idx if i not in set(observed)]

                for r in range(1, 17):
                    obs_arr = np.array(observed, dtype=int)
                    pool_arr = np.array(pool, dtype=int)
                    model = GPRSurrogate(seed=seed) if strat_name.startswith("GPR") else RandomForestSurrogate(200, seed)
                    model.fit(X[obs_arr], y[obs_arr])
                    mu, sigma = model.predict(X[pool_arr])
                    sel_pos, _ = select_ucb(mu, sigma, batch_size=5, beta=1.0)
                    chosen = pool_arr[sel_pos]

                    # Tanimoto novelty: min distance of each chosen solvent to observed training solvents
                    obs_fps = [fps[i] for i in obs_arr]
                    novelties = []
                    for c_idx in chosen:
                        sims = DataStructs.BulkTanimotoSimilarity(fps[c_idx], obs_fps)
                        novelties.append(1.0 - max(sims))

                    sub = df_chem.iloc[chosen]
                    rows.append(
                        {
                            "strategy": strat_name,
                            "seed": seed,
                            "round": r,
                            "queries": r * 5,
                            "mean_pred_mu": float(np.mean(mu[sel_pos])),
                            "mean_pred_sigma": float(np.mean(sigma[sel_pos])),
                            "mean_true_y": float(np.mean(y[chosen])),
                            "mean_tanimoto_novelty": float(np.mean(novelties)),
                            "frac_ether": float(sub["solv_is_ether"].mean()),
                            "frac_cyclic_ether": float(sub["solv_is_cyclic_ether"].mean()),
                            "frac_fluorinated": float(sub["solv_is_fluorinated"].mean()),
                            "frac_LiFSI": float(sub["salt_is_LiFSI"].mean()),
                            "mean_mw": float(sub["solv_mw"].mean()),
                        }
                    )
                    observed.extend(chosen.tolist())
                    chosen_set = set(chosen.tolist())
                    pool = [i for i in pool if i not in chosen_set]
    return pd.DataFrame(rows)


def analyze_c0076_analogs(df_chem: pd.DataFrame) -> pd.DataFrame:
    """Find closest structural analogs to C0076 (COC1CCCC1 + LiFSI) and activity cliffs."""
    target_row = df_chem[df_chem["candidate_id"] == "C0076"].iloc[0]
    target_smi = target_row["solv_comb_sm"]
    gen = AllChem.GetMorganGenerator(radius=2, fpSize=1024)
    target_fp = gen.GetFingerprint(Chem.MolFromSmiles(target_smi))

    sims = []
    for smi in df_chem["solv_comb_sm"]:
        fp = gen.GetFingerprint(Chem.MolFromSmiles(smi))
        sims.append(float(DataStructs.TanimotoSimilarity(target_fp, fp)))

    out = df_chem[
        [
            "candidate_id",
            "solv_comb_sm",
            "salt_name",
            "norm_capacity_3",
            "solv_mw",
            "solv_is_ether",
            "solv_is_cyclic_ether",
            "solv_is_fluorinated",
            "solv_o_to_c",
        ]
    ].copy()
    out["tanimoto_to_C0076_solv"] = sims
    out["capacity_diff_from_C0076"] = float(target_row["norm_capacity_3"]) - out["norm_capacity_3"]
    return out.sort_values(["tanimoto_to_C0076_solv", "norm_capacity_3"], ascending=[False, False])


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(DATA_DIR / "features.csv")
    labels = pd.read_csv(DATA_DIR / "labels.csv")
    metadata = pd.read_csv(DATA_DIR / "metadata.csv")

    print("1. Extracting RDKit chemical descriptors...")
    df_chem = extract_rdkit_features(metadata, labels)
    df_chem.to_csv(TABLES_DIR / "phase7_rdkit_descriptors.csv", index=False)

    print("2. Computing structure-performance relationships...")
    corr_df, group_df = compute_structure_property_stats(df_chem)
    corr_df.to_csv(TABLES_DIR / "phase7_feature_correlations.csv", index=False)
    group_df.to_csv(TABLES_DIR / "phase7_group_comparisons.csv", index=False)

    print("3. Computing SHAP & Permutation Importance stability (10x 5-fold CV)...")
    imp_summary, oof_shap = compute_shap_and_permutation_stability(df_chem, n_seeds=10)
    imp_summary.to_csv(TABLES_DIR / "phase7_shap_permutation_stability.csv", index=False)
    oof_shap.to_csv(TABLES_DIR / "phase7_oof_shap_values.csv", index=False)

    print("4. Analyzing AL round-by-round selection trajectory (20 seeds)...")
    traj_df = analyze_al_selection_trajectory(features, df_chem, n_seeds=20)
    traj_df.to_csv(TABLES_DIR / "phase7_al_chemical_trajectory.csv", index=False)

    print("5. Analyzing C0076 structural analogs & activity cliffs...")
    analogs_df = analyze_c0076_analogs(df_chem)
    analogs_df.to_csv(TABLES_DIR / "phase7_c0076_analogs.csv", index=False)

    print("Phase 7 computation complete!")


if __name__ == "__main__":
    main()
