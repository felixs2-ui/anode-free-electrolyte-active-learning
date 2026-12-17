"""Generate Phase 7 publication-quality figures (300 dpi) from saved CSV tables."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)


def plot_phase7_figures():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df_chem = pd.read_csv(TABLES_DIR / "phase7_rdkit_descriptors.csv")
    df_imp = pd.read_csv(TABLES_DIR / "phase7_shap_permutation_stability.csv")
    df_oof = pd.read_csv(TABLES_DIR / "phase7_oof_shap_values.csv")
    df_traj = pd.read_csv(TABLES_DIR / "phase7_al_chemical_trajectory.csv")
    df_analogs = pd.read_csv(TABLES_DIR / "phase7_c0076_analogs.csv")

    # 1. Structure-Property Overview
    df_chem["chem_class"] = np.where(
        df_chem["solv_has_ester_carb"] == 1,
        "Ester / Carbonate",
        np.where(
            (df_chem["solv_is_ether"] == 1) & (df_chem["solv_ring_count"] > 0),
            "Ring-Containing Ether",
            np.where(df_chem["solv_is_ether"] == 1, "Acyclic Ether", "Other Non-Ether"),
        ),
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    order = ["Acyclic Ether", "Ring-Containing Ether", "Ester / Carbonate", "Other Non-Ether"]
    sns.boxplot(data=df_chem, x="chem_class", y="norm_capacity_3", order=order, ax=axes[0], color="#d9e8f5", showfliers=False)
    sns.stripplot(data=df_chem, x="chem_class", y="norm_capacity_3", order=order, hue="salt_name", ax=axes[0], alpha=0.8, size=5, dodge=False)
    axes[0].set_title("A. Cycle-20 Capacity by Solvent Class & Lithium Salt")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Normalized Capacity (Cycle 20)")
    axes[0].tick_params(axis="x", rotation=18)
    axes[0].legend(title="Salt", fontsize=8)

    df_chem["ether_label"] = np.where(df_chem["solv_is_ether"] == 1, "Ether Solvent", "Non-Ether Solvent")
    sns.boxplot(data=df_chem, x="salt_name", y="norm_capacity_3", hue="ether_label", order=["LiFSI", "LiDFOB", "LiPF6"], ax=axes[1])
    axes[1].set_title("B. Salt Type × Ether Solvent Interaction")
    axes[1].set_xlabel("Lithium Salt")
    axes[1].set_ylabel("Normalized Capacity (Cycle 20)")
    axes[1].legend(title="Solvent Type", fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "phase7_structure_property_overview.png", dpi=300)
    plt.close(fig)

    # 2. SHAP & Permutation Importance Stability
    top_feats = df_imp.head(10).copy()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    y_pos = np.arange(len(top_feats))
    axes[0].barh(y_pos, top_feats["shap_mean"], xerr=top_feats["shap_std"], color="#1f77b4", alpha=0.85, capsize=3)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(top_feats["feature"])
    axes[0].invert_yaxis()
    axes[0].set_title("A. SHAP Importance Stability (10× 5-Fold CV, Mean ± SD)")
    axes[0].set_xlabel("Mean |SHAP Value|")

    # Panel B: Directional SHAP dot plot for top 8 features
    top8 = top_feats["feature"].head(8).tolist()
    for rank, feat in enumerate(top8):
        sv = df_oof[f"shap_{feat}"].to_numpy()
        vals = df_chem[feat].to_numpy(dtype=float)
        vmin, vmax = np.min(vals), np.max(vals)
        norm_vals = (vals - vmin) / (vmax - vmin) if vmax > vmin else np.zeros_like(vals)
        jitter = np.random.default_rng(rank).normal(0, 0.12, size=len(sv))
        sc = axes[1].scatter(sv, np.full_like(sv, rank) + jitter, c=norm_vals, cmap="coolwarm", s=16, alpha=0.75)
    axes[1].axvline(0.0, color="black", linestyle="--", linewidth=0.9)
    axes[1].set_yticks(np.arange(len(top8)))
    axes[1].set_yticklabels(top8)
    axes[1].invert_yaxis()
    axes[1].set_title("B. Out-of-Fold SHAP Directionality (Red = High Feature Value)")
    axes[1].set_xlabel("SHAP Value (Impact on Predicted Capacity)")
    cbar = plt.colorbar(sc, ax=axes[1])
    cbar.set_label("Normalized Feature Value", fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "phase7_shap_and_stability.png", dpi=300)
    plt.close(fig)

    # 3. AL Selection Trajectory & C0076 Activity Cliffs
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    traj_mean = df_traj.groupby(["strategy", "round"])[["frac_ether", "frac_LiFSI", "frac_fluorinated", "mean_tanimoto_novelty"]].mean().reset_index()
    for strat, ls in [("RF-UCB (beta=1.0)", "-"), ("GPR-UCB (beta=1.0)", "--")]:
        sub = traj_mean[traj_mean["strategy"] == strat]
        axes[0].plot(sub["round"], sub["frac_ether"], linestyle=ls, color="#1f77b4", marker="o", markersize=4, label=f"{strat}: Ether")
        axes[0].plot(sub["round"], sub["frac_LiFSI"], linestyle=ls, color="#2ca02c", marker="s", markersize=4, label=f"{strat}: LiFSI")
        axes[0].plot(sub["round"], sub["mean_tanimoto_novelty"], linestyle=ls, color="#d62728", marker="^", markersize=4, label=f"{strat}: Tanimoto Novelty")
    axes[0].set_title("A. AL Round-by-Round Chemical Trajectory (20 Seeds)")
    axes[0].set_xlabel("Active Learning Round (5 Queries/Round)")
    axes[0].set_ylabel("Fraction / Mean Tanimoto Novelty")
    axes[0].legend(fontsize=7.2, ncol=2, loc="center right")

    # Panel B: C0076 structural analogs (Activity Cliffs)
    sns.scatterplot(
        data=df_analogs,
        x="tanimoto_to_C0076_solv",
        y="norm_capacity_3",
        hue="salt_name",
        style="solv_is_ether",
        s=55,
        alpha=0.85,
        ax=axes[1],
    )
    annotations = [
        ("C0076", "C0076 (CPME+LiFSI, 0.828)"),
        ("C0079", "C0079 (CHME+LiFSI, 0.587)"),
        ("C0114", "C0114 (0.466)"),
        ("C0082", "C0082 (Keto-ether, 0.000)"),
    ]
    for cid, text in annotations:
        row = df_analogs[df_analogs["candidate_id"] == cid].iloc[0]
        axes[1].annotate(
            text,
            xy=(row["tanimoto_to_C0076_solv"], row["norm_capacity_3"]),
            xytext=(row["tanimoto_to_C0076_solv"] - 0.32, row["norm_capacity_3"] + 0.05),
            arrowprops=dict(arrowstyle="->", color="black", lw=0.8),
            fontsize=7.5,
        )
    axes[1].set_title("B. C0076 Structural Analogs & Activity Cliffs (Tanimoto vs Capacity)")
    axes[1].set_xlabel("Solvent Tanimoto Similarity to C0076 (COC1CCCC1)")
    axes[1].set_ylabel("Normalized Capacity (Cycle 20)")
    axes[1].legend(fontsize=7.5, loc="upper left")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "phase7_al_trajectory_and_c0076.png", dpi=300)
    plt.close(fig)
    print("Saved 3 Phase 7 figures to", FIG_DIR)


if __name__ == "__main__":
    plot_phase7_figures()
