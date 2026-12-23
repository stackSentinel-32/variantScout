"""Interactive 3Dmol.js AlphaFold/PDB structure viewer component."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import py3Dmol
import streamlit as st


def _render_html(html_markup: str, height: int) -> None:
    """Embed HTML via st.iframe (Streamlit >= 1.50) with fallback for older releases."""
    if hasattr(st, "iframe"):
        st.iframe(html_markup, height=height, width="stretch")
    else:
        import streamlit.components.v1 as components

        components.html(html_markup, height=height)


def _residue_style(cartoon_color: str, *, include_sidechains: bool) -> dict:
    """Build a 3Dmol style dict that preserves sidechain sticks when requested."""
    style: dict = {"cartoon": {"color": cartoon_color}}
    if include_sidechains:
        style["stick"] = {"colorscheme": "lightGreyCarbon", "radius": 0.15}
    return style


def render_3d_structure(
    pdb_text: str,
    top_positions: list[int] | None = None,
    catalytic_positions: list[int] | None = None,
    custom_positions: list[int] | None = None,
    color_mode: str = "Highlight Candidates & Catalytic Sites",
    rep_style: str = "Cartoon",
    bg_hex: str = "#0F172A",
    plddt_dict: dict[int, float] | None = None,
    mean_scores_dict: dict[int, float] | None = None,
    rsa_dict: dict[int, float] | None = None,
    spin: bool = False,
    height: int = 540,
) -> str:
    """Generate interactive 3Dmol.js HTML for a PDB structure."""
    view = py3Dmol.view(width="100%", height=height)
    view.addModel(pdb_text, "pdb")
    view.setBackgroundColor(bg_hex)

    top_positions = top_positions or []
    catalytic_positions = catalytic_positions or []
    custom_positions = custom_positions or []
    plddt_dict = plddt_dict or {}
    mean_scores_dict = mean_scores_dict or {}
    rsa_dict = rsa_dict or {}

    show_sidechains = rep_style == "Cartoon + Sidechains"
    view.setStyle({}, _residue_style("#94A3B8", include_sidechains=show_sidechains))
    if rep_style == "Surface (Semi-transparent)":
        view.addSurface(py3Dmol.VDW, {"opacity": 0.65, "color": "#CBD5E1"})

    if color_mode == "AlphaFold pLDDT Confidence":
        for pos, plddt in plddt_dict.items():
            if plddt >= 90:
                col = "#0053D6"
            elif plddt >= 70:
                col = "#65CBF3"
            elif plddt >= 50:
                col = "#FFDB13"
            else:
                col = "#FF7D45"
            view.setStyle({"resi": pos}, _residue_style(col, include_sidechains=show_sidechains))

    elif color_mode == "Mean Predicted Tolerance Score" and mean_scores_dict:
        scores = list(mean_scores_dict.values())
        min_s, max_s = min(scores), max(scores)
        span = max_s - min_s if max_s > min_s else 1.0
        cmap = plt.get_cmap("coolwarm")
        for pos, val in mean_scores_dict.items():
            hex_col = mcolors.to_hex(cmap((val - min_s) / span))
            view.setStyle({"resi": pos}, _residue_style(hex_col, include_sidechains=show_sidechains))

    elif color_mode == "Surface Accessibility (RSA)" and rsa_dict:
        for pos, rsa in rsa_dict.items():
            col = "#1E3A8A" if rsa < 0.20 else ("#10B981" if rsa < 0.50 else "#F59E0B")
            view.setStyle({"resi": pos}, _residue_style(col, include_sidechains=show_sidechains))

    if top_positions:
        view.addStyle(
            {"resi": top_positions},
            {
                "sphere": {"color": "#EC4899", "radius": 0.95},
                "stick": {"colorscheme": "magentaCarbon", "radius": 0.25},
            },
        )
    if catalytic_positions:
        view.addStyle(
            {"resi": catalytic_positions},
            {
                "sphere": {"color": "#FACC15", "radius": 0.85},
                "stick": {"colorscheme": "yellowCarbon", "radius": 0.25},
            },
        )
    if custom_positions:
        view.addStyle(
            {"resi": custom_positions},
            {
                "sphere": {"color": "#06B6D4", "radius": 0.90},
                "stick": {"colorscheme": "cyanCarbon", "radius": 0.25},
            },
        )

    view.spin(bool(spin))
    view.setHoverable(
        {},
        True,
        """function(atom,viewer,event,container) {
            if(!atom.label) {
                atom.label = viewer.addLabel(atom.resn + atom.resi + ":" + atom.atom, {
                    position: atom,
                    backgroundColor: 'rgba(15,23,42,0.85)',
                    fontColor: 'white',
                    fontSize: 12
                });
            }
        }""",
        """function(atom,viewer) {
            if(atom.label) {
                viewer.removeLabel(atom.label);
                delete atom.label;
            }
        }""",
    )
    view.zoomTo()
    return view._make_html()


def _parse_positions(raw: str) -> list[int]:
    return [int(tok.strip()) for tok in raw.replace(";", ",").split(",") if tok.strip().isdigit()]


def render_3d_tab(
    *,
    pdb_text: str,
    label: str,
    is_tem1: bool,
    top_rec_df: pd.DataFrame,
    df: pd.DataFrame,
    seq: str,
    plddt_dict: dict[int, float],
    rsa_dict: dict[int, float],
    mean_score_col: str,
) -> None:
    """Render the interactive 3D structure tab inside Streamlit."""
    st.subheader(f"🏛️ Interactive 3D Structure — {label}")
    st.caption(
        "AlphaFold/PDB coordinates rendered with 3Dmol.js. Highlight recommended mutation sites, "
        "catalytic residues, pLDDT confidence, RSA burial, and predicted tolerance."
    )

    c_mode, c_rep, c_bg, c_spin = st.columns([3, 2, 2, 1])
    with c_mode:
        color_mode = st.selectbox(
            "Color Scheme",
            [
                "Highlight Candidates & Catalytic Sites",
                "AlphaFold pLDDT Confidence",
                "Mean Predicted Tolerance Score",
                "Surface Accessibility (RSA)",
            ],
            key="viewer_color_mode",
        )
    with c_rep:
        rep_style = st.selectbox(
            "Representation",
            ["Cartoon", "Cartoon + Sidechains", "Surface (Semi-transparent)"],
            key="viewer_rep_style",
        )
    with c_bg:
        bg_choice = st.selectbox(
            "Background",
            ["Dark Slate (#0F172A)", "Deep Charcoal (#1E1E2F)", "Clean White (#FFFFFF)"],
            key="viewer_bg",
        )
        bg_hex = bg_choice.split("(")[-1].replace(")", "").strip()
    with c_spin:
        st.write("")
        st.write("")
        spin_toggle = st.checkbox("Spin", value=False, key="viewer_spin")

    col_cust, col_cat = st.columns(2)
    with col_cust:
        custom_input = st.text_input(
            "Custom residue positions to highlight (cyan)",
            value="",
            placeholder="e.g. 104, 180, 236",
            key="viewer_custom_input",
        )
    with col_cat:
        default_cat = "68, 71, 164, 232" if is_tem1 else ""
        cat_input = st.text_input(
            "Catalytic / active-site positions (yellow)",
            value=default_cat,
            placeholder="e.g. 68, 71, 164",
            key="viewer_cat_input",
        )

    top_candidate_pos = list(dict.fromkeys(top_rec_df["pos"].tolist()))[:10]
    mean_scores_dict = df.groupby("pos")[mean_score_col].mean().to_dict()

    html_3d = render_3d_structure(
        pdb_text=pdb_text,
        top_positions=top_candidate_pos,
        catalytic_positions=_parse_positions(cat_input),
        custom_positions=_parse_positions(custom_input),
        color_mode=color_mode,
        rep_style=rep_style,
        bg_hex=bg_hex,
        plddt_dict=plddt_dict,
        mean_scores_dict=mean_scores_dict,
        rsa_dict=rsa_dict,
        spin=spin_toggle,
        height=540,
    )
    _render_html(html_3d, height=560)

    st.markdown("##### Structural Legend")
    if color_mode == "Highlight Candidates & Catalytic Sites":
        l1, l2, l3, l4 = st.columns(4)
        l1.markdown("🌸 **Hot Pink:** Top-10 Candidate Sites")
        l2.markdown("⭐ **Yellow:** Catalytic / Active Sites")
        l3.markdown("🔷 **Cyan:** Custom Residues")
        l4.markdown("🔘 **Slate:** Neutral Backbone")
    elif color_mode == "AlphaFold pLDDT Confidence":
        l1, l2, l3, l4 = st.columns(4)
        l1.markdown("🟦 **Blue:** Very High (> 90)")
        l2.markdown("🩵 **Cyan:** Confident (70–90)")
        l3.markdown("🟨 **Yellow:** Low (50–70)")
        l4.markdown("🟧 **Orange:** Very Low (≤ 50)")
    elif color_mode == "Mean Predicted Tolerance Score":
        st.caption("Coolwarm gradient: **Blue** = conserved / low tolerance; **White** = neutral; **Red** = plastic / high tolerance.")
    elif color_mode == "Surface Accessibility (RSA)":
        l1, l2, l3 = st.columns(3)
        l1.markdown("🟦 **Navy:** Buried Core (RSA < 0.20)")
        l2.markdown("🟩 **Emerald:** Partial (0.20–0.50)")
        l3.markdown("🟧 **Amber:** Exposed (RSA ≥ 0.50)")

    with st.expander("🔍 Inspect Structural Properties of Top Highlighted Sites"):
        rows = []
        for pos in top_candidate_pos:
            wt_aa = seq[pos - 1] if 1 <= pos <= len(seq) else "?"
            site_df = df[df["pos"] == pos].sort_values(by=mean_score_col, ascending=False)
            best_mut = site_df.iloc[0]["mutant"] if not site_df.empty else "N/A"
            best_score = float(site_df.iloc[0][mean_score_col]) if not site_df.empty else np.nan
            plddt_val = plddt_dict.get(pos, np.nan)
            rows.append(
                {
                    "Position": pos,
                    "Wild-Type": wt_aa,
                    "Top Candidate": best_mut,
                    "Score": round(best_score, 3) if pd.notna(best_score) else np.nan,
                    "RSA": round(float(rsa_dict.get(pos, np.nan)), 3),
                    "pLDDT": round(float(plddt_val), 1) if pd.notna(plddt_val) else np.nan,
                    "Confidence": "Confident" if pd.notna(plddt_val) and plddt_val >= 70 else "Disordered / Low",
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch")
