"""Interactive Altair charts for mutational landscapes, centered attribution, and combinatorics."""

from __future__ import annotations

import altair as alt
import pandas as pd

from variantscout.msa import AA
from variantscout.scoring import LinearRankModel, compute_feature_attributions

# Disable Altair's 5,000-row cap so full-protein landscapes (L * 19 > 5,000) work everywhere
alt.data_transformers.disable_max_rows()


def make_interactive_heatmap(
    df: pd.DataFrame,
    seq: str,
    score_col: str,
    title: str,
    *,
    has_evo: bool = True,
) -> alt.LayerChart:
    """Build a full-width interactive Altair position × amino-acid mutational heatmap."""
    aa_list = list(AA)
    seq_len = len(seq)

    mut_df = df[["pos", "wt", "mt", "mutant", score_col, "esm", "rsa"]].copy()
    mut_df = mut_df.rename(columns={score_col: "score"})
    mut_df["evo"] = df["evo"] if has_evo and "evo" in df.columns else None
    mut_df["is_wt"] = False

    wt_df = pd.DataFrame(
        [
            {
                "pos": pos1,
                "wt": aa,
                "mt": aa,
                "mutant": f"{aa}{pos1} (WT)",
                "score": None,
                "esm": None,
                "rsa": None,
                "evo": None,
                "is_wt": True,
            }
            for pos1, aa in enumerate(seq, start=1)
        ]
    )

    tooltips = [
        alt.Tooltip("mutant:N", title="Substitution"),
        alt.Tooltip("pos:O", title="Position"),
        alt.Tooltip("wt:N", title="Wild-Type"),
        alt.Tooltip("mt:N", title="Mutant"),
        alt.Tooltip("score:Q", title="Model Score", format=".3f"),
        alt.Tooltip("esm:Q", title="ESM-2 Log-Odds", format=".3f"),
        alt.Tooltip("rsa:Q", title="RSA Burial", format=".3f"),
    ]
    if has_evo:
        tooltips.append(alt.Tooltip("evo:Q", title="MSA Evo Score", format=".3f"))

    step = max(10, min(50, max(1, seq_len // 10)))
    axis_ticks = list(range(1, seq_len + 1, step))
    if seq_len not in axis_ticks:
        axis_ticks.append(seq_len)

    base = (
        alt.Chart(mut_df)
        .mark_rect()
        .encode(
            x=alt.X("pos:O", title="Residue Position", axis=alt.Axis(values=axis_ticks, labelAngle=0)),
            y=alt.Y("mt:N", sort=aa_list, title="Mutant Amino Acid"),
            color=alt.Color("score:Q", scale=alt.Scale(scheme="viridis"), title="Predicted Score"),
            tooltip=tooltips,
        )
    )
    wt_rect = (
        alt.Chart(wt_df)
        .mark_rect(color="#1E293B")
        .encode(
            x=alt.X("pos:O"),
            y=alt.Y("mt:N", sort=aa_list),
            tooltip=[
                alt.Tooltip("mutant:N", title="Wild-Type Residue"),
                alt.Tooltip("pos:O", title="Position"),
            ],
        )
    )
    wt_dot = (
        alt.Chart(wt_df)
        .mark_text(text="•", color="white", fontSize=12, baseline="middle")
        .encode(x=alt.X("pos:O"), y=alt.Y("mt:N", sort=aa_list))
    )
    return (base + wt_rect + wt_dot).properties(width="container", height=330, title=title)


def make_feature_attribution_chart(
    model: LinearRankModel,
    rank_row: dict[str, float],
    mutant_name: str,
) -> tuple[alt.LayerChart, pd.DataFrame]:
    """Render a centered divergent bar chart showing favorable (+) vs unfavorable (−) drivers."""
    chart_df = compute_feature_attributions(model, rank_row)
    bars = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadius=4)
        .encode(
            x=alt.X(
                "Contribution:Q",
                title="Centered Signal Contribution  [weight × (percentile − 0.50)]",
            ),
            y=alt.Y("Signal:N", sort="-x", title=""),
            color=alt.Color(
                "Direction:N",
                scale=alt.Scale(
                    domain=["Favorable (+)", "Unfavorable (−)"],
                    range=["#10B981", "#EF4444"],
                ),
                legend=alt.Legend(title="Effect vs. Median"),
            ),
            tooltip=["Signal", "Contribution", "Weight", "Percentile", "Direction"],
        )
    )
    zero_rule = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color="#475569", strokeWidth=1.2).encode(x="x:Q")
    chart = (bars + zero_rule).properties(
        title=f"Centered Signal Attribution — {mutant_name}",
        height=max(180, len(model.features) * 38),
    )
    return chart, chart_df


def make_combinatorial_scatter(
    df_doubles: pd.DataFrame, min_dist_filter: float
) -> alt.LayerChart:
    """Scatter of C-alpha 3D distance vs. additive double-mutant score with synced status colors."""
    distant_label = f"✅ Distant (≥ {min_dist_filter:.1f}Å)"
    contact_label = f"⚠️ Contact (< {min_dist_filter:.1f}Å)"
    unknown_label = "❓ Unknown (No PDB)"

    scatter = (
        alt.Chart(df_doubles)
        .mark_circle(size=90, opacity=0.88)
        .encode(
            x=alt.X("ca_dist:Q", title="Cα–Cα Distance (Å)", scale=alt.Scale(zero=False)),
            y=alt.Y("score_double:Q", title="Additive Heuristic Score", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "status:N",
                title="Spatial Status",
                scale=alt.Scale(
                    domain=[distant_label, contact_label, unknown_label],
                    range=["#10B981", "#EF4444", "#94A3B8"],
                ),
            ),
            tooltip=[
                alt.Tooltip("pair:N", title="Double Mutant"),
                alt.Tooltip("Tier:N", title="Rank Tier"),
                alt.Tooltip("score_double:Q", title="Additive Score", format=".3f"),
                alt.Tooltip("ca_dist:Q", title="Cα Distance (Å)", format=".1f"),
                alt.Tooltip("mut1:N", title="Mutation 1"),
                alt.Tooltip("mut2:N", title="Mutation 2"),
            ],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"x": [min_dist_filter]}))
        .mark_rule(color="#EF4444", strokeDash=[4, 4], strokeWidth=2)
        .encode(x="x:Q")
    )
    return (scatter + rule).properties(width="container", height=320)
