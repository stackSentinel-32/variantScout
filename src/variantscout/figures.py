"""Publication-grade benchmark figures for VariantScout."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .msa import AA

ASSAY_TYPE_COLORS: dict[str, str] = {
    "Activity": "#D97706",          # Amber
    "OrganismalFitness": "#2563EB", # Royal Blue
    "Expression": "#059669",        # Emerald
    "Stability": "#7C3AED",         # Violet
}


def _apply_clean_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
        }
    )


def plot_signal_vs_msa_depth(signals_df: pd.DataFrame, out_path: Path) -> None:
    """Two-panel figure: top = per-signal Spearman vs Neff/L; bottom = paired Δρ (ESM-2 − Evo)."""
    _apply_clean_style()
    df = signals_df.sort_values("neff_L").reset_index(drop=True)

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(10.5, 7.6), sharex=True, gridspec_kw={"height_ratios": [1.35, 1.0]}
    )

    # Top panel: Individual signals
    series = [
        ("rho_evo", "o", "-", "#1E293B", "Evolutionary log-odds (MSA)"),
        ("rho_rsa", "s", "--", "#0F766E", "Burial / RSA (AlphaFold2)"),
        ("rho_esm_35m", "^", ":", "#EA580C", "ESM-2 35M (local)"),
    ]
    if "rho_esm_650m" in df.columns and df["rho_esm_650m"].notna().any():
        series.append(("rho_esm_650m", "D", "-.", "#7C3AED", "ESM-2 650M (reference)"))

    for col, marker, ls, color, label in series:
        ax_top.plot(
            df["neff_L"],
            df[col],
            color=color,
            linestyle=ls,
            linewidth=1.4,
            alpha=0.65,
            zorder=2,
        )
        ax_top.scatter(
            df["neff_L"],
            df[col],
            color=color,
            marker=marker,
            s=48,
            label=label,
            zorder=3,
            edgecolors="white",
            linewidths=0.5,
        )

    ax_top.axhline(0.0, color="#64748B", linewidth=0.8, linestyle="-")
    ax_top.set_ylabel("Spearman ρ vs DMS fitness", fontsize=10.5, fontweight="bold")
    ax_top.set_title(
        "Signal Accuracy vs. MSA Depth Across 20 ProteinGym Assays",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax_top.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.8, ncol=2)
    ax_top.set_ylim(-0.12, 0.82)

    # Bottom panel: Paired gain (ESM-2 minus Evo)
    delta_35 = df["rho_esm_35m"] - df["rho_evo"]
    ax_bot.axhline(0.0, color="#0F172A", linewidth=1.0, linestyle="-")
    ax_bot.axhspan(0.0, 0.45, color="#ECFDF5", alpha=0.45, zorder=0)
    ax_bot.axhspan(-0.75, 0.0, color="#FEF2F2", alpha=0.45, zorder=0)

    ax_bot.scatter(
        df["neff_L"],
        delta_35,
        color="#EA580C",
        marker="^",
        s=55,
        label="ESM-2 35M − Evo",
        zorder=3,
        edgecolors="white",
        linewidths=0.5,
    )
    if "rho_esm_650m" in df.columns and df["rho_esm_650m"].notna().any():
        delta_650 = df["rho_esm_650m"] - df["rho_evo"]
        ax_bot.scatter(
            df["neff_L"],
            delta_650,
            color="#7C3AED",
            marker="D",
            s=52,
            label="ESM-2 650M − Evo",
            zorder=4,
            edgecolors="white",
            linewidths=0.5,
        )
        # Draw vertical connectors from 35M to 650M
        for x, y1, y2 in zip(df["neff_L"], delta_35, delta_650):
            ax_bot.plot([x, x], [y1, y2], color="#94A3B8", linewidth=1.1, alpha=0.7, zorder=2)

    # Annotate key illustrative proteins cleanly without overlap
    highlights = {
        "GFP_AEQVI_Sarkisyan_2016": ("GFP", (7, -11), "rho_esm_35m"),
        "P53_HUMAN_Kotler_2018": ("P53", (7, -10), "rho_esm_35m"),
        "R1AB_SARS2_Flynn_2022": ("R1AB", (7, -4), "rho_esm_35m"),
        "UBC9_HUMAN_Weile_2017": ("UBC9", (-34, -12), "rho_esm_35m"),
        "CCDB_ECOLI_Tripathi_2016": ("CCDB", (-36, -11), "rho_esm_35m"),
        "BLAT_ECOLX_Stiffler_2015": ("TEM-1", (-44, 3), "rho_esm_650m"),
        "KKA2_KLEPN_Melnikov_2014": ("KKA2", (6, 5), "rho_esm_650m"),
        "IF1_ECOLI_Kelsic_2016": ("IF1", (-10, 8), "rho_esm_650m"),
    }
    for _, row in df.iterrows():
        spec = highlights.get(row["assay"])
        if spec is None:
            continue
        short, offset, col_key = spec
        if col_key in row and pd.notna(row[col_key]):
            y_val = float(row[col_key] - row["rho_evo"])
            ax_bot.annotate(
                short,
                (row["neff_L"], y_val),
                xytext=offset,
                textcoords="offset points",
                fontsize=8.2,
                fontweight="bold",
                color="#1E293B",
            )

    ax_bot.set_xscale("log")
    ax_bot.set_xlabel("MSA Effective Depth  (Neff / L, log scale)", fontsize=10.5, fontweight="bold")
    ax_bot.set_ylabel("Paired Δρ  (ESM-2 − Evo)", fontsize=10.5, fontweight="bold")
    ax_bot.set_ylim(-0.72, 0.44)
    ax_bot.text(0.015, 0.90, "ESM-2 beats MSA ↑", transform=ax_bot.transAxes, fontsize=8.5, color="#065F46", fontweight="bold")
    ax_bot.text(0.015, 0.06, "MSA beats ESM-2 ↓", transform=ax_bot.transAxes, fontsize=8.5, color="#991B1B", fontweight="bold")
    ax_bot.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_esm_scaling_vs_depth(signals_df: pd.DataFrame, out_path: Path) -> None:
    """Dumbbell chart comparing ESM-2 35M vs 650M vs Evo across all 20 proteins sorted by Neff/L."""
    _apply_clean_style()
    df = signals_df.sort_values("neff_L", ascending=True).reset_index(drop=True)
    y = np.arange(len(df))
    labels = [
        f"{row['assay'].split('_')[0]} ({row['neff_L']:.2f})" if row["neff_L"] < 10
        else f"{row['assay'].split('_')[0]} ({row['neff_L']:.0f})"
        for _, row in df.iterrows()
    ]

    fig, ax = plt.subplots(figsize=(10.2, 7.2))

    # Draw horizontal improvement arrows/connectors between 35M and 650M
    for idx, row in df.iterrows():
        r35 = float(row["rho_esm_35m"])
        r650 = float(row["rho_esm_650m"])
        gain = r650 - r35
        seg_color = "#7C3AED" if gain >= 0.25 else "#94A3B8"
        lw = 2.4 if gain >= 0.25 else 1.4
        ax.plot([r35, r650], [idx, idx], color=seg_color, linewidth=lw, zorder=2, alpha=0.85)
        if gain >= 0.30:
            ax.text(
                max(r35, r650) + 0.018,
                idx,
                f"+{gain:.2f}",
                va="center",
                fontsize=8.2,
                fontweight="bold",
                color="#6D28D9",
            )

    ax.scatter(df["rho_esm_35m"], y, color="#EA580C", marker="^", s=64, label="ESM-2 35M (local)", zorder=4)
    ax.scatter(df["rho_esm_650m"], y, color="#7C3AED", marker="D", s=60, label="ESM-2 650M (reference)", zorder=5)
    ax.scatter(df["rho_evo"], y, color="#0F172A", marker="o", s=46, alpha=0.85, label="MSA Evo Log-Odds", zorder=3)

    ax.axvline(0.0, color="#64748B", linewidth=0.9, linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Spearman ρ vs. Measured DMS Fitness", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Protein (MSA Neff / L, shallow → deep)", fontsize=10.5, fontweight="bold")
    ax.set_title(
        "Two Distinct PLM Failure Modes: Capacity-Limited (P53, UBC9, CCDB) vs. MSA-Starved (GFP, R1AB)",
        fontsize=11.5,
        fontweight="bold",
        pad=32,
    )
    ax.set_xlim(-0.08, 0.84)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=3,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=9,
    )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_model_benchmark_comparison(
    scaling_summary_df: pd.DataFrame, out_path: Path
) -> None:
    """Horizontal bar chart comparing VariantScout models and ProteinGym baselines with 95% CIs."""
    _apply_clean_style()
    df = scaling_summary_df.sort_values("mean_spearman", ascending=True).reset_index(drop=True)
    y = np.arange(len(df))

    colors = [
        "#2563EB" if str(cat) == "VariantScout (LOO CV)"
        else "#7C3AED" if "ESM2" in str(name)
        else "#64748B"
        for name, cat in zip(df["model"], df["category"])
    ]

    fig, ax = plt.subplots(figsize=(10.0, 6.2))
    bars = ax.barh(y, df["mean_spearman"], color=colors, height=0.66, alpha=0.92, zorder=3)

    xerr_lo = (df["mean_spearman"] - df["ci_lower"]).clip(lower=0.0).to_numpy()
    xerr_hi = (df["ci_upper"] - df["mean_spearman"]).clip(lower=0.0).to_numpy()
    ax.errorbar(
        df["mean_spearman"],
        y,
        xerr=[xerr_lo, xerr_hi],
        fmt="none",
        ecolor="#0F172A",
        elinewidth=1.2,
        capsize=3,
        zorder=4,
    )

    for bar, (_, row) in zip(bars, df.iterrows()):
        val = float(row["mean_spearman"])
        hi = float(row["ci_upper"])
        ax.text(
            hi + 0.008,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            fontsize=8.6,
            fontweight="bold" if row["category"] == "VariantScout (LOO CV)" else "normal",
            color="#0F172A",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(df["model"], fontsize=9.2)
    ax.set_xlabel("Mean Spearman ρ Across 20 Held-Out ProteinGym Proteins (with 95% Bootstrap CI)", fontsize=10, fontweight="bold")
    ax.set_title(
        "VariantScout vs. ProteinGym Zero-Shot Baselines (Matched 20-Protein Cohort)",
        fontsize=12,
        fontweight="bold",
        pad=32,
    )
    ax.set_xlim(0.0, max(df["ci_upper"].max() + 0.08, 0.64))

    legend_handles = [
        Line2D([0], [0], color="#2563EB", lw=7, label="VariantScout (LOO CV)"),
        Line2D([0], [0], color="#7C3AED", lw=7, label="ESM-2 Scaling Ladder"),
        Line2D([0], [0], color="#64748B", lw=7, label="ProteinGym Baselines"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=3,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=8.8,
    )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_fitness_heatmap(df: pd.DataFrame, title: str, out_path: Path) -> None:
    """Render a clean position × amino-acid DMS fitness heatmap."""
    _apply_clean_style()
    grid = df.pivot_table(index="mt", columns="pos", values="DMS_score").reindex(list(AA))
    fig, ax = plt.subplots(figsize=(15.5, 4.8))
    sns.heatmap(
        grid,
        cmap="viridis",
        ax=ax,
        cbar_kws={"label": "Measured DMS Fitness Score", "pad": 0.015},
    )
    ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
    ax.set_xlabel("Residue Position (1-based sequential)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Mutant Amino Acid", fontsize=10, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
