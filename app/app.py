"""VariantScout — Interactive Protein Mutation Ranking App.

Launch with:
    streamlit run app/app.py
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy.stats import spearmanr
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
SRC_DIR = ROOT / "src"
for path_entry in (str(APP_DIR), str(SRC_DIR)):
    if path_entry not in sys.path:
        sys.path.insert(0, path_entry)

from components.charts import (
    make_combinatorial_scatter,
    make_feature_attribution_chart,
    make_interactive_heatmap,
)
from components.viewer_3d import render_3d_tab
from variantscout.cache_io import atomic_output
from variantscout.data import (
    APP_CACHE_DIR,
    COHORT_UNIPROT_ACCESSIONS,
    STRUCT_DIR,
    TEM1_ALIASES,
    TEM1_DEMO_MSA,
    TEM1_DEMO_SEQUENCE,
    get_training_cohort_identifiers,
)
from variantscout.esm import AVAILABLE_MODELS, _load_model, score_sequence
from variantscout.msa import estimate_neff, frequencies, load_msa, parse_msa
from variantscout.scoring import (
    FEATURES_FALLBACK,
    FEATURES_FULL,
    LinearRankModel,
    format_candidates_table,
    generate_combinatorial_mutants,
    is_valid_feature_cache,
    load_model_bundle,
    parse_fasta,
    rank_score_mutations,
    score_all_mutations,
    validate_sequence,
)
from variantscout.structure import (
    compute_rsa_plddt,
    extract_ca_coords,
    validate_structure_mapping,
)

_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


# ---------------------------------------------------------------------------
# Cached external helpers & portable model loading
# ---------------------------------------------------------------------------


@st.cache_resource
def get_model_bundle() -> dict[str, Any]:
    """Load portable JSON Ridge weights once per server process (instant, no pickle)."""
    return load_model_bundle()


@st.cache_data
def resolve_uniprot_id(query_id: str) -> tuple[str, str]:
    """Resolve a UniProt primary accession or entry name via local table then UniProt REST API."""
    clean = query_id.strip()
    if not clean:
        return "", ""
    upper = clean.upper()
    if upper in TEM1_ALIASES:
        return "P62593", "BLAT_ECOLX"

    for entry, acc in COHORT_UNIPROT_ACCESSIONS.items():
        if upper in (entry.upper(), acc.upper()):
            return acc, entry

    try:
        resp = requests.get(f"https://rest.uniprot.org/uniprotkb/{clean}.json", timeout=8)
        if resp.status_code == 200:
            payload = resp.json()
            return payload.get("primaryAccession", clean), payload.get("uniProtkbId", clean)
    except Exception:
        pass
    return clean, clean


def fetch_alphafold_pdb(uniprot_id: str) -> str | None:
    """Fetch AlphaFold PDB structure from local ProteinGym cache or EBI AlphaFold DB."""
    acc, entry = resolve_uniprot_id(uniprot_id)
    candidates = [
        c
        for c in dict.fromkeys(
            [uniprot_id, entry, acc, uniprot_id.upper(), entry.upper(), acc.upper()]
        )
        if c and _ID_PATTERN.fullmatch(c)
    ]

    for candidate in candidates:
        local_pdb = STRUCT_DIR / f"{candidate}.pdb"
        if local_pdb.resolve().parent == STRUCT_DIR.resolve() and local_pdb.is_file():
            return local_pdb.read_text(encoding="utf-8")

    for candidate in [c for c in dict.fromkeys([acc, uniprot_id, entry]) if c and _ID_PATTERN.fullmatch(c)]:
        try:
            api = requests.get(f"https://alphafold.ebi.ac.uk/api/prediction/{candidate}", timeout=10)
            if api.status_code == 200:
                records = api.json()
                if records and "pdbUrl" in records[0]:
                    pdb_resp = requests.get(records[0]["pdbUrl"], timeout=20)
                    if pdb_resp.status_code == 200:
                        return pdb_resp.text
        except Exception:
            pass
        try:
            url = f"https://alphafold.ebi.ac.uk/files/AF-{candidate}-F1-model_v4.pdb"
            resp = requests.get(url, timeout=10)
            if resp.status_code == 200:
                return resp.text
        except Exception:
            pass
    return None


# ---------------------------------------------------------------------------
# Sidebar state helpers
# ---------------------------------------------------------------------------


def reset_submission_inputs(use_demo: bool) -> None:
    """Reset sidebar inputs and bump uploader keys so stale browser attachments clear."""
    state = st.session_state
    state["fasta_input_val"] = TEM1_DEMO_SEQUENCE if use_demo else ""
    state["uniprot_id_val"] = "P62593" if use_demo else ""
    state["use_demo_msa_val"] = use_demo
    state["upload_generation"] = state.get("upload_generation", 0) + 1
    if not use_demo:
        state.pop("completed_submission", None)


# ---------------------------------------------------------------------------
# Core submission scoring pipeline
# ---------------------------------------------------------------------------


def score_submission(
    *,
    fasta_text: str,
    uniprot_id: str,
    pdb_file: Any,
    msa_file: Any,
    use_demo_msa: bool,
    esm_model_choice: str,
) -> dict[str, Any]:
    """Validate inputs, compute or load content-addressed features, and rank mutations."""
    if not fasta_text.strip():
        st.error("Please provide a protein sequence.")
        st.stop()

    try:
        seq = parse_fasta(fasta_text)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    is_valid, err_msg = validate_sequence(seq)
    if not is_valid:
        st.error(f"❌ {err_msg}")
        st.stop()

    clean_id = uniprot_id.strip()
    if pdb_file is None and not clean_id:
        st.error("Provide either a UniProt ID (for AlphaFold lookup) or upload a custom .pdb file.")
        st.stop()

    if clean_id and not _ID_PATTERN.fullmatch(clean_id):
        st.error("Use a UniProt identifier containing only letters, digits, underscores, or hyphens.")
        st.stop()

    primary_acc, entry_name = resolve_uniprot_id(clean_id) if clean_id else ("CUSTOM", "CUSTOM")
    label = entry_name or clean_id or Path(pdb_file.name).stem
    model_tag = "650M" if "650M" in esm_model_choice else "35M"
    selected_esm_model = AVAILABLE_MODELS[model_tag]

    progress = st.progress(0, text="Initializing scoring pipeline …")

    # Step 1/4: Structure (custom PDB upload or AlphaFold fetch)
    progress.progress(20, text="Step 1/4: Loading 3D structure and computing RSA / pLDDT …")
    if pdb_file is not None:
        try:
            pdb_text = pdb_file.getvalue().decode("utf-8-sig")
        except UnicodeDecodeError:
            st.error("Uploaded PDB file must be valid UTF-8 text.")
            st.stop()
    else:
        pdb_text = fetch_alphafold_pdb(clean_id)

    if pdb_text is None:
        st.error("Structure unavailable. Required RSA coverage is missing.")
        st.stop()

    try:
        validate_structure_mapping(pdb_text, seq)
        rsa_dict, plddt_dict = compute_rsa_plddt(pdb_text)
    except (ValueError, KeyError, IndexError, FileNotFoundError) as exc:
        st.error(f"Invalid structure: {exc}")
        st.stop()

    if any(not np.isfinite(rsa_dict.get(pos, np.nan)) for pos in range(1, len(seq) + 1)):
        st.error("Structure has incomplete RSA coverage.")
        st.stop()
    ca_coords = extract_ca_coords(pdb_text)
    low_plddt_positions = {p for p, v in plddt_dict.items() if v < 70.0}

    # Step 2/4: Optional MSA
    progress.progress(45, text="Step 2/4: Processing alignment & computing site conservation …")
    freq = None
    neff_L = None
    neff_is_exact = True
    msa_seq_count = 0
    msa_digest = "none"

    msa_mat = None
    if msa_file is not None:
        raw_bytes = msa_file.getvalue()
        msa_digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
        try:
            query, msa_mat = parse_msa(raw_bytes.decode("utf-8-sig"))
        except ValueError as exc:
            st.error(f"Invalid alignment: {exc}")
            st.stop()
    elif use_demo_msa and TEM1_DEMO_MSA.is_file():
        msa_digest = "demo_tem1"
        try:
            query, msa_mat = load_msa(TEM1_DEMO_MSA)
        except ValueError as exc:
            st.error(f"Invalid reference alignment: {exc}")
            st.stop()

    if msa_mat is not None:
        if query != seq:
            st.error("Alignment query sequence does not match the submitted protein sequence.")
            st.stop()
        freq = frequencies(msa_mat)
        msa_seq_count = int(msa_mat.shape[0])
        neff, neff_is_exact = estimate_neff(msa_mat, theta=0.8)
        if np.isfinite(neff):
            neff_L = neff / len(seq)

    # Content-addressed cache key: alias/case-insensitive & sensitive to seq + PDB + MSA + model
    pdb_digest = hashlib.sha256(pdb_text.encode("utf-8")).hexdigest()[:16]
    seq_digest = hashlib.sha256(seq.encode("ascii")).hexdigest()[:16]
    cache_key = f"{seq_digest}_{pdb_digest}_{msa_digest}_{model_tag}"
    APP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    parquet_path = APP_CACHE_DIR / f"{cache_key}.parquet"

    if msa_file is None and is_valid_feature_cache(parquet_path, seq, with_alignment=freq is not None):
        progress.progress(85, text="Loading verified feature cache …")
        df = pd.read_parquet(parquet_path)
    else:
        progress.progress(70, text=f"Step 3/4: Computing ESM-2 ({model_tag}) masked-marginal log-odds …")
        tok, _, _ = _load_model(selected_esm_model)
        logprobs = score_sequence(seq, model_name=selected_esm_model)

        progress.progress(90, text="Step 4/4: Assembling features and ranking variants …")
        df = score_all_mutations(seq, freq, rsa_dict, plddt_dict, logprobs, tok)
        if msa_file is None:
            with atomic_output(parquet_path) as pending:
                df.to_parquet(pending, index=False)

    required = FEATURES_FULL if freq is not None else FEATURES_FALLBACK
    if not set(required).issubset(df.columns) or not np.isfinite(df[required].to_numpy()).all():
        st.error("Required scoring features are missing or non-finite.")
        st.stop()

    if "plddt" not in df.columns:
        df["plddt"] = np.nan
    df["low_plddt"] = df["plddt"].apply(
        lambda v: "Unknown" if pd.isna(v) else ("⚠️ < 70" if v < 70 else "✅ ≥ 70")
    )

    bundle = get_model_bundle()
    has_full = freq is not None
    df, feat_fallback, feat_full, ridge_full, ridge_fallback = rank_score_mutations(
        df, bundle, model_tag=model_tag, has_msa=has_full
    )

    progress.progress(100, text="✅ Scoring complete!")
    time.sleep(0.2)
    progress.empty()

    return {
        "seq": seq,
        "clean_id": clean_id or label,
        "primary_acc": primary_acc,
        "entry_name": entry_name,
        "label": label,
        "model_tag": model_tag,
        "pdb_text": pdb_text,
        "rsa_dict": rsa_dict,
        "plddt_dict": plddt_dict,
        "ca_coords": ca_coords,
        "low_plddt_positions": low_plddt_positions,
        "neff_L": neff_L,
        "neff_is_exact": neff_is_exact,
        "msa_seq_count": msa_seq_count,
        "has_full": has_full,
        "df": df,
        "ridge_full": ridge_full,
        "ridge_fallback": ridge_fallback,
        "feat_full": feat_full,
        "feat_fallback": feat_fallback,
    }


# ---------------------------------------------------------------------------
# Reusable result tab renderers
# ---------------------------------------------------------------------------


def _render_model_tab(
    *,
    mode_label: str,
    mode_key: str,
    candidate_df: pd.DataFrame,
    df: pd.DataFrame,
    seq: str,
    label: str,
    clean_id: str,
    score_col: str,
    tier_col: str,
    rank_col: str,
    feat_cols: list[str],
    model: LinearRankModel,
    feat_ranks: pd.DataFrame,
    filter_note: str,
    max_per_pos: int,
    has_evo: bool,
) -> pd.DataFrame:
    """Render top-20 table, CSV downloads, centered attribution, and interactive heatmap."""
    st.subheader(f"Top-20 Predicted Substitutions — {mode_label}{filter_note}")
    top_table = format_candidates_table(
        candidate_df,
        score_col=score_col,
        tier_col=tier_col,
        feat_cols=feat_cols,
        max_per_pos=max_per_pos,
        top_n=20,
    )
    st.dataframe(top_table, width="stretch")

    export_cols = ["pos", "wt", "mt", "mutant", score_col, tier_col, rank_col, *feat_cols, "plddt"]
    export_df = (
        df[export_cols]
        .copy()
        .rename(columns={score_col: "final_score", tier_col: "rank_tier", rank_col: "model_rank"})
        .sort_values(by="final_score", ascending=False)
    )
    float_cols = [c for c in export_df.columns if pd.api.types.is_float_dtype(export_df[c])]
    export_df[float_cols] = export_df[float_cols].round(4)

    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        st.download_button(
            "📥 Download Top-20 Candidates CSV",
            top_table.to_csv(index=False).encode("utf-8"),
            f"{clean_id}_top20_{mode_key}.csv",
            "text/csv",
            width="stretch",
        )
    with col_dl2:
        st.download_button(
            f"📊 Download Full Landscape CSV ({len(export_df):,} variants)",
            export_df.to_csv(index=False).encode("utf-8"),
            f"{clean_id}_landscape_{mode_key}.csv",
            "text/csv",
            width="stretch",
        )

    st.divider()
    st.subheader("Centered Signal Attribution")
    col_sel, _ = st.columns([2, 2])
    with col_sel:
        selected_mut = st.selectbox(
            "Select variant to inspect signal drivers:",
            top_table["mutant"].tolist(),
            key=f"sel_{mode_key}_mut",
        )
    row_idx = df[df["mutant"] == selected_mut].index[0]
    chart, _ = make_feature_attribution_chart(model, feat_ranks.loc[row_idx].to_dict(), selected_mut)
    st.altair_chart(chart, width="stretch")

    st.divider()
    st.subheader(f"Interactive Mutational Landscape — {mode_label}")
    st.caption("Hover over cells for exact signal scores. Dark cells with white dots (•) mark wild-type residues.")
    heatmap_chart = make_interactive_heatmap(
        df, seq, score_col, f"Mutational Landscape — {label} ({mode_label})", has_evo=has_evo
    )
    st.altair_chart(heatmap_chart, width="stretch")
    return top_table


def _render_shift_tab(df: pd.DataFrame) -> None:
    """Compare rankings between the Full (MSA + Structure + ESM) and Fallback models."""
    st.subheader("🔄 Evolutionary Shift Analysis")
    st.caption(
        "Compares the Full Model (Evo + Structure + ESM-2) against the Fallback Model (Structure + ESM-2). "
        "Positive shift marks variants promoted by homolog conservation."
    )
    rho = float(spearmanr(df["score_full"], df["score_fallback"]).statistic)
    max_promo = df.nlargest(1, "rank_shift").iloc[0]
    max_pen = df.nsmallest(1, "rank_shift").iloc[0]

    m1, m2, m3 = st.columns(3)
    m1.metric("Model Rank Correlation (ρ)", f"{rho:.3f}")
    m2.metric("Top Promoted Variant", f"{max_promo.mutant}", f"+{int(max_promo.rank_shift)} ranks")
    m3.metric("Top Penalized Variant", f"{max_pen.mutant}", f"{int(max_pen.rank_shift)} ranks")

    st.divider()
    cols = ["mutant", "pos", "wt", "mt", "rank_full", "rank_fallback", "rank_shift", "evo", "rsa", "esm"]
    rename_base = {
        "rank_full": "Full Rank",
        "rank_fallback": "Fallback Rank",
        "evo": "Evo Score",
        "rsa": "RSA",
        "esm": "ESM-2",
    }

    c_promo, c_pen = st.columns(2)
    with c_promo:
        st.markdown("#### 🚀 Top 10 Promoted by Evolution")
        promo = df.nlargest(10, "rank_shift")[cols].rename(
            columns={**rename_base, "rank_shift": "Rank Gain (+)"}
        )
        st.dataframe(promo.round(3), width="stretch")
    with c_pen:
        st.markdown("#### 🛑 Top 10 Penalized by Evolution")
        pen = df.nsmallest(10, "rank_shift")[cols].rename(
            columns={**rename_base, "rank_shift": "Rank Drop (−)"}
        )
        st.dataframe(pen.round(3), width="stretch")


def _render_combinatorial_tab(
    *,
    candidate_df: pd.DataFrame,
    score_col: str,
    tier_col: str,
    ca_coords: dict[int, np.ndarray],
    clean_id: str,
    label: str,
) -> None:
    """Render additive double-mutant pairing with working tier & C-alpha distance filters."""
    st.info("ℹ️ Double-mutant scores use an unvalidated additive heuristic with 3D Cα proximity checks.")
    st.subheader(f"🧪 Combinatorial (Double) Mutants — {label}")

    c_pool, c_dist, c_tier = st.columns(3)
    with c_pool:
        pool_size = st.slider("Candidate Pool (Top Singles)", 6, 25, 12, key="comb_pool_size")
    with c_dist:
        min_dist_filter = st.slider(
            "Min Cα Distance Filter (Å)", 0.0, 15.0, 5.0, step=0.5, key="comb_dist_filter"
        )
    with c_tier:
        only_tolerant = st.checkbox(
            "Only include Tier 1 & 2 singles", value=True, key="comb_only_tolerant"
        )

    df_doubles = generate_combinatorial_mutants(
        single_df=candidate_df,
        score_col=score_col,
        tier_col=tier_col,
        ca_coords=ca_coords,
        pool_size=pool_size,
        min_dist_filter=min_dist_filter,
        only_tolerant=only_tolerant,
    )
    if df_doubles.empty:
        st.warning("No combinatorial double mutants matched the current tier/pool criteria.")
        return

    filtered = (
        df_doubles[df_doubles["ca_dist"].isna() | (df_doubles["ca_dist"] >= min_dist_filter)].copy()
        if min_dist_filter > 0.0
        else df_doubles.copy()
    )

    m1, m2, m3, m4 = st.columns(4)
    total_gen = len(df_doubles)
    passed = len(filtered)
    clashes = total_gen - passed
    avg_dist = filtered["ca_dist"].dropna().mean() if not filtered.empty else np.nan
    m1.metric("Pairs Generated", f"{total_gen}")
    m2.metric(f"Distant Pairs (≥ {min_dist_filter:.1f}Å)", f"{passed}", f"-{clashes} contacts" if clashes else "0 filtered")
    m3.metric("Mean Cα Distance", f"{avg_dist:.1f} Å" if pd.notna(avg_dist) else "N/A")
    if not filtered.empty:
        m4.metric("Top Double Candidate", str(filtered.iloc[0]["pair"]))

    st.divider()
    if df_doubles["ca_dist"].notna().any():
        st.markdown("#### Spatial Distance vs. Additive Score")
        st.altair_chart(make_combinatorial_scatter(df_doubles, min_dist_filter), width="stretch")

    st.markdown(f"#### 🏆 Top Recommended Double Mutants (Cα ≥ {min_dist_filter:.1f} Å)")
    st.dataframe(filtered.head(30), width="stretch")
    st.download_button(
        "📥 Download Combinatorial Double Mutants CSV",
        filtered.to_csv(index=False).encode("utf-8"),
        f"{clean_id}_double_mutants.csv",
        "text/csv",
        width="stretch",
    )


def render_result(
    *,
    seq: str,
    clean_id: str,
    primary_acc: str,
    entry_name: str,
    label: str,
    model_tag: str,
    pdb_text: str,
    rsa_dict: dict[int, float],
    plddt_dict: dict[int, float],
    ca_coords: dict[int, np.ndarray],
    low_plddt_positions: set[int],
    neff_L: float | None,
    neff_is_exact: bool,
    msa_seq_count: int,
    has_full: bool,
    df: pd.DataFrame,
    ridge_full: LinearRankModel,
    ridge_fallback: LinearRankModel,
    feat_full: pd.DataFrame | None,
    feat_fallback: pd.DataFrame,
    exclude_disordered: bool,
    max_per_pos: int,
) -> None:
    """Display warnings, confidence flags, and result tabs for a completed submission."""
    upper_ids = {clean_id.upper(), entry_name.upper(), primary_acc.upper()}
    is_tem1 = bool(upper_ids & TEM1_ALIASES)
    if is_tem1:
        st.warning(
            "⚠️ **Numbering Notice:** Predictions use sequential 1-based numbering (1–286). "
            "TEM-1 literature commonly uses **Ambler numbering**, where **Ambler Pos = App Pos + 2** "
            "across the active-site/core region (positions 24–236; e.g., App S68→S70, M180T→M182T; "
            "offset shifts past Ambler 238)."
        )

    if upper_ids & get_training_cohort_identifiers():
        st.info(
            "ℹ️ **In-sample protein:** This protein is part of VariantScout's 20-protein training cohort. "
            "Evaluate on a protein outside the training set for strict zero-shot inference."
        )

    st.info(
        "ℹ️ **Scope:** Scores represent relative mutational tolerance within this submission. "
        "High scores indicate predicted tolerance to substitution, not guaranteed gain-of-function."
    )

    st.subheader("Confidence Flags")
    col1, col2, col3 = st.columns(3)
    with col1:
        if neff_L is not None:
            qualifier = f"(exact, {msa_seq_count:,} seqs)" if neff_is_exact else f"(lower bound from {msa_seq_count:,} seqs)"
            op = "=" if neff_is_exact else "≥"
            if neff_L < 10.0 and neff_is_exact:
                st.warning(f"⚠️ Shallow MSA — Neff/L {op} {neff_L:.1f} {qualifier}")
            else:
                st.success(f"✅ MSA depth — Neff/L {op} {neff_L:.1f} {qualifier}")
        else:
            st.info("No MSA uploaded — running Fallback Model (Structure + ESM-2 + BLOSUM62).")
    with col2:
        if df["plddt"].isna().any():
            st.info("Structural confidence (pLDDT) is unknown at one or more positions.")
        if low_plddt_positions:
            st.warning(f"⚠️ {len(low_plddt_positions)} positions have pLDDT < 70 (low structural confidence).")
        elif df["plddt"].notna().all():
            st.success("✅ All positions have pLDDT ≥ 70.")
    with col3:
        active_name = ridge_full.name if has_full else ridge_fallback.name
        st.info(f"Active Model: **{active_name}**")

    candidate_df = df.copy()
    if exclude_disordered and low_plddt_positions:
        candidate_df = candidate_df[~candidate_df["pos"].isin(low_plddt_positions)]
        filter_note = f" *(excluded {len(low_plddt_positions)} positions with pLDDT < 70; max {max_per_pos}/site)*"
    else:
        filter_note = f" *(max {max_per_pos}/site)*"

    if candidate_df.empty:
        st.info("No eligible substitutions remain under the current filters. Adjust sidebar filters to view candidates.")
        st.download_button(
            "Download complete landscape CSV",
            df.to_csv(index=False).encode("utf-8"),
            f"{clean_id}_complete_landscape.csv",
            "text/csv",
            width="stretch",
        )
        return

    if has_full and feat_full is not None:
        tab_full, tab_fb, tab_shift, tab_3d, tab_double = st.tabs(
            [
                "🧬 Full Model (Evo + Structure + ESM-2)",
                "⚡ Fallback Model (Structure + ESM-2)",
                "🔄 Evolutionary Shift",
                "🏛️ 3D Structure Viewer",
                "🧪 Combinatorial Mutants",
            ]
        )
        with tab_full:
            top_full = _render_model_tab(
                mode_label="Full Model",
                mode_key="full",
                candidate_df=candidate_df,
                df=df,
                seq=seq,
                label=label,
                clean_id=clean_id,
                score_col="score_full",
                tier_col="tier_full",
                rank_col="rank_full",
                feat_cols=FEATURES_FULL,
                model=ridge_full,
                feat_ranks=feat_full,
                filter_note=filter_note,
                max_per_pos=max_per_pos,
                has_evo=True,
            )
        with tab_fb:
            _render_model_tab(
                mode_label="Fallback Model",
                mode_key="fallback",
                candidate_df=candidate_df,
                df=df,
                seq=seq,
                label=label,
                clean_id=clean_id,
                score_col="score_fallback",
                tier_col="tier_fallback",
                rank_col="rank_fallback",
                feat_cols=FEATURES_FALLBACK,
                model=ridge_fallback,
                feat_ranks=feat_fallback,
                filter_note=filter_note,
                max_per_pos=max_per_pos,
                has_evo=False,
            )
        with tab_shift:
            _render_shift_tab(df)
        with tab_3d:
            render_3d_tab(
                pdb_text=pdb_text,
                label=label,
                is_tem1=is_tem1,
                top_rec_df=top_full,
                df=df,
                seq=seq,
                plddt_dict=plddt_dict,
                rsa_dict=rsa_dict,
                mean_score_col="score_full",
            )
        with tab_double:
            _render_combinatorial_tab(
                candidate_df=candidate_df,
                score_col="score_full",
                tier_col="tier_full",
                ca_coords=ca_coords,
                clean_id=clean_id,
                label=label,
            )
    else:
        st.info("💡 Upload an `.a2m` / `.fasta` MSA in the sidebar to unlock the Full Evolutionary Model and Shift Analysis.")
        tab_fb, tab_3d, tab_double = st.tabs(
            [
                "⚡ Fallback Model (Structure + ESM-2)",
                "🏛️ 3D Structure Viewer",
                "🧪 Combinatorial Mutants",
            ]
        )
        with tab_fb:
            top_fb = _render_model_tab(
                mode_label="Fallback Model",
                mode_key="fallback",
                candidate_df=candidate_df,
                df=df,
                seq=seq,
                label=label,
                clean_id=clean_id,
                score_col="score_fallback",
                tier_col="tier_fallback",
                rank_col="rank_fallback",
                feat_cols=FEATURES_FALLBACK,
                model=ridge_fallback,
                feat_ranks=feat_fallback,
                filter_note=filter_note,
                max_per_pos=max_per_pos,
                has_evo=False,
            )
        with tab_3d:
            render_3d_tab(
                pdb_text=pdb_text,
                label=label,
                is_tem1=is_tem1,
                top_rec_df=top_fb,
                df=df,
                seq=seq,
                plddt_dict=plddt_dict,
                rsa_dict=rsa_dict,
                mean_score_col="score_fallback",
            )
        with tab_double:
            _render_combinatorial_tab(
                candidate_df=candidate_df,
                score_col="score_fallback",
                tier_col="tier_fallback",
                ca_coords=ca_coords,
                clean_id=clean_id,
                label=label,
            )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title="VariantScout — Mutation Picker", page_icon="🧬", layout="wide")
    st.title("🧬 VariantScout")
    st.caption(
        "Prioritizes single and combinatorial protein substitutions by integrating "
        "MSA conservation, AlphaFold2 solvent burial (RSA), BLOSUM62, and ESM-2 log-likelihoods."
    )

    with st.sidebar:
        st.header("Inputs")
        st.session_state.setdefault("fasta_input_val", TEM1_DEMO_SEQUENCE)
        st.session_state.setdefault("uniprot_id_val", "P62593")
        st.session_state.setdefault("use_demo_msa_val", True)
        gen = st.session_state.get("upload_generation", 0)

        col_d1, col_d2 = st.columns(2)
        with col_d1:
            st.button(
                "🧪 Load TEM-1 Demo",
                width="stretch",
                on_click=reset_submission_inputs,
                args=(True,),
            )
        with col_d2:
            st.button(
                "🔄 Clear",
                width="stretch",
                on_click=reset_submission_inputs,
                args=(False,),
            )

        fasta_text = st.text_area(
            "Protein sequence (FASTA or raw)",
            key="fasta_input_val",
            height=145,
            placeholder=">MyProtein\nMKTAYIAKQRQ...",
            help="20 standard amino acids (10–1022 residues), 1-indexed sequential numbering.",
        )

        uniprot_id = st.text_input(
            "UniProt ID (for AlphaFold structure)",
            key="uniprot_id_val",
            placeholder="e.g. P62593 or BLAT_ECOLX",
            help="Optional if uploading a custom .pdb file below.",
        )

        pdb_file = st.file_uploader(
            "Custom PDB structure (.pdb, optional)",
            type=["pdb"],
            key=f"pdb_upload_{gen}",
            help="Upload a custom or de novo single-chain PDB matching the sequence 1..L.",
        )

        msa_file = st.file_uploader(
            "MSA file (.a2m / .fasta, optional)",
            type=["a2m", "fasta", "fa"],
            key=f"msa_upload_{gen}",
        )

        is_tem1_demo = uniprot_id.strip().upper() in TEM1_ALIASES
        use_demo_msa = False
        if is_tem1_demo and TEM1_DEMO_MSA.is_file() and msa_file is None:
            use_demo_msa = st.checkbox(
                "Use bundled TEM-1 reference MSA",
                value=st.session_state.get("use_demo_msa_val", True),
            )
            st.session_state["use_demo_msa_val"] = use_demo_msa

        st.header("Shortlist Filters")
        exclude_disordered = st.checkbox(
            "Exclude disordered positions (pLDDT < 70)",
            value=True,
        )
        max_per_pos = st.slider("Max mutations per position", 1, 5, 2)

        with st.expander("⚙️ Advanced Settings"):
            esm_model_choice = st.selectbox(
                "ESM-2 Model",
                [
                    "esm2_t12_35M_UR50D (Fast, 35M)",
                    "esm2_t33_650M_UR50D (High-accuracy, 650M)",
                ],
                index=0,
            )

        run_btn = st.button("Score mutations", type="primary", width="stretch")

    msa_digest = hashlib.sha256(msa_file.getbuffer()).hexdigest() if msa_file is not None else None
    pdb_digest = hashlib.sha256(pdb_file.getbuffer()).hexdigest() if pdb_file is not None else None
    current_inputs = (fasta_text, uniprot_id, pdb_digest, msa_digest, use_demo_msa, esm_model_choice)

    if run_btn:
        result = score_submission(
            fasta_text=fasta_text,
            uniprot_id=uniprot_id,
            pdb_file=pdb_file,
            msa_file=msa_file,
            use_demo_msa=use_demo_msa,
            esm_model_choice=esm_model_choice,
        )
        st.session_state["completed_submission"] = (current_inputs, result)

    if "completed_submission" not in st.session_state:
        st.info("Provide a protein sequence and UniProt ID (or custom `.pdb`), then click **Score mutations**.")
        return

    submitted_inputs, result = st.session_state["completed_submission"]
    if current_inputs != submitted_inputs:
        st.info("Inputs have changed. Showing the last completed submission until you click **Score mutations**.")

    st.caption(f"Submitted result · {result['label']} · {len(result['seq'])} residues")
    render_result(**result, exclude_disordered=exclude_disordered, max_per_pos=max_per_pos)


if __name__ == "__main__":
    main()
