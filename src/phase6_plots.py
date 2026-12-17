"""Generate Phase 6 publication-quality figures (300 dpi) from saved CSV tables."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)


def plot_phase6_figures():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df_100 = pd.read_csv(TABLES_DIR / "phase6_100seed_trajectories.csv")
    df_stats = pd.read_csv(TABLES_DIR / "phase6_statistical_tests.csv")
    df_km = pd.read_csv(TABLES_DIR / "phase6_km_curves.csv")
    df_ninit = pd.read_csv(TABLES_DIR / "phase6_ninit_sensitivity.csv")
    df_ood = pd.read_csv(TABLES_DIR / "phase6_ood_generalization.csv")

    # 1. 100-seed Learning Curves + Paired Difference Forest Plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)
    main_strats = [
        "Random",
        "GPR-UCB (beta=0.5)",
        "GPR-UCB (beta=1.0)",
        "GPR-UCB (beta=2.0)",
        "GPR-EI (xi=0.01)",
        "RF-UCB (beta=1.0)",
    ]
    palette = sns.color_palette("tab10", len(main_strats))
    for strat, col in zip(main_strats, palette):
        sub = df_100[df_100["strategy"] == strat]
        grp = sub.groupby("queries")["best_observed"].agg(["mean", "sem"]).reset_index()
        axes[0].plot(grp["queries"], grp["mean"], label=strat, color=col, linewidth=2.0)
        axes[0].fill_between(
            grp["queries"],
            grp["mean"] - 1.96 * grp["sem"],
            grp["mean"] + 1.96 * grp["sem"],
            color=col,
            alpha=0.14,
        )
    axes[0].axhline(0.827567, color="black", linestyle="--", linewidth=1.0, label="Global Optimum (0.8276)")
    axes[0].set_title("A. 100-Seed Paired Learning Curves (Mean ± 95% SEM)")
    axes[0].set_xlabel("Cumulative Queries")
    axes[0].set_ylabel("Best Observed Norm. Capacity")
    axes[0].legend(fontsize=8, loc="lower right")

    # Panel B: Paired Bootstrap 95% CI on AULC & Queries=60
    sub_st = df_stats[df_stats["metric"].isin(["AULC", "queries_40", "queries_60"])].copy()
    sub_st["label"] = sub_st["strategy"] + " | " + sub_st["metric"]
    y_pos = np.arange(len(sub_st))
    colors = ["#2ca02c" if sig else "#7f7f7f" for sig in sub_st["significant_holm_0.05"]]
    for yp, md, lo, hi, col in zip(
        y_pos, sub_st["mean_diff"], sub_st["boot_ci95_lo"], sub_st["boot_ci95_hi"], colors
    ):
        axes[1].plot([lo, hi], [yp, yp], color=col, linewidth=2.2, zorder=2)
        axes[1].scatter([md], [yp], color=col, zorder=3, s=38)
    axes[1].axvline(0.0, color="red", linestyle="--", linewidth=1.0)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(sub_st["label"], fontsize=7.5)
    axes[1].invert_yaxis()
    axes[1].set_title("B. Paired Bootstrap 95% CI vs Random (Green = Holm p < 0.05)")
    axes[1].set_xlabel("Mean Paired Difference (Strategy - Random)")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "phase6_100seed_bootstrap.png", dpi=300)
    plt.close(fig)

    # 2. Kaplan-Meier Time-to-Hit & N_init Sensitivity
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), dpi=300)
    km_sub = df_km[(df_km["threshold"] == "global_opt_0.8276") & (df_km["strategy"].isin(main_strats + ["GPR-UCB-InfoldPCA (beta=1.0)", "RF-UCB-InfoldPCA (beta=1.0)"]))]
    for strat in km_sub["strategy"].unique():
        s = km_sub[km_sub["strategy"] == strat]
        ls = "--" if "InfoldPCA" in strat else ("-" if strat != "Random" else ":")
        axes[0].step(s["queries"], s["cum_hit_prob"], where="post", label=strat, linestyle=ls, linewidth=1.8)
    axes[0].set_title("A. Kaplan-Meier Cumulative Hit Rate (Global Optimum 0.8276)")
    axes[0].set_xlabel("Cumulative Queries (Right-Censored at 80)")
    axes[0].set_ylabel("Cumulative Hit Probability")
    axes[0].set_ylim(-0.02, 1.05)
    axes[0].legend(fontsize=7.5, loc="lower right")

    # Panel B: N_init sensitivity at queries = 40 and queries = 80
    ni_sub = df_ninit[df_ninit["queries"].isin([40, 80])].groupby(["n_init", "queries", "strategy"])["best_observed"].mean().reset_index()
    ni_40 = ni_sub[ni_sub["queries"] == 40]
    sns.lineplot(data=ni_40, x="n_init", y="best_observed", hue="strategy", marker="o", ax=axes[1], linewidth=2.0)
    axes[1].set_title("B. Initial Sample Size Sensitivity at Budget = 40 Queries")
    axes[1].set_xlabel("Initial Sample Size (N_init)")
    axes[1].set_ylabel("Mean Best Observed Capacity (100 Seeds)")
    axes[1].set_xticks([5, 10, 15, 20])
    axes[1].legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "phase6_time_to_hit_and_ninit.png", dpi=300)
    plt.close(fig)

    # 3. OOD Chemical Space Generalization & PCA Leakage Audit
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    ood_sub = df_ood[df_ood["split"].str.contains("Leave-Salt-Out|Chem-Class-OOD")].copy()
    ood_sub["short_split"] = ood_sub["split"].str.replace("Leave-Salt-Out: ", "Salt: ").str.replace("Chem-Class-OOD: ", "Class: ")
    ood_up = ood_sub[ood_sub["feature_mode"] == "Upstream-PCA"]
    sns.barplot(data=ood_up, x="short_split", y="spearman_rho", hue="model", ax=axes[0])
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_title("A. OOD Generalization (Spearman Rank Correlation, Upstream PCA)")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Spearman rho on Held-Out Space")
    axes[0].tick_params(axis="x", rotation=25)

    # Panel B: Upstream PCA vs Infold-RDKit-PCA on AL AULC / queries=40,60,80
    pca_strats = ["Random", "GPR-UCB (beta=1.0)", "GPR-UCB-InfoldPCA (beta=1.0)", "RF-UCB (beta=1.0)", "RF-UCB-InfoldPCA (beta=1.0)"]
    pca_df = df_100[df_100["strategy"].isin(pca_strats)]
    for strat in pca_strats:
        sub = pca_df[pca_df["strategy"] == strat].groupby("queries")["best_observed"].mean().reset_index()
        ls = "--" if "InfoldPCA" in strat else (":" if strat == "Random" else "-")
        axes[1].plot(sub["queries"], sub["best_observed"], label=strat, linestyle=ls, linewidth=2.0)
    axes[1].set_title("B. Upstream Transductive PCA vs Strictly In-Fold RDKit PCA")
    axes[1].set_xlabel("Cumulative Queries")
    axes[1].set_ylabel("Mean Best Observed Capacity (100 Seeds)")
    axes[1].legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "phase6_ood_and_pca_audit.png", dpi=300)
    plt.close(fig)
    print("Saved 3 Phase 6 figures to", FIG_DIR)


if __name__ == "__main__":
    plot_phase6_figures()
