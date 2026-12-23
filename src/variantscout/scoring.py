"""Pure mutation-scoring engine: FASTA validation, JSON linear models, ranking, and combinatorics."""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from Bio.Align import substitution_matrices

from .cache_io import atomic_output
from .data import WEIGHTS_PATH
from .esm import esm_mutation_scores
from .msa import AA, evo_scores, site_entropy

B62 = substitution_matrices.load("BLOSUM62")

FEATURES_FULL: list[str] = ["evo", "entropy", "blosum", "rsa", "esm"]
FEATURES_FALLBACK: list[str] = ["blosum", "rsa", "esm"]

FEATURE_LABELS: dict[str, str] = {
    "rsa": "RSA (Surface Exposure)",
    "evo": "Evolutionary Log-Odds",
    "blosum": "BLOSUM62 Prior",
    "esm": "ESM-2 Masked Marginal",
    "entropy": "Site Variability (Entropy)",
}


@dataclass(frozen=True)
class LinearRankModel:
    """Portable, dependency-free linear rank-regression model loaded from JSON."""

    name: str
    features: tuple[str, ...]
    coef: tuple[float, ...]
    intercept: float

    def predict(self, rank_df: pd.DataFrame) -> np.ndarray:
        """Predict fitness rank scores from a DataFrame of within-protein feature percentiles."""
        missing = [f for f in self.features if f not in rank_df.columns]
        if missing:
            raise ValueError(f"Model '{self.name}' missing required features: {missing}")
        matrix = rank_df.loc[:, list(self.features)].to_numpy(dtype=np.float64)
        weights = np.asarray(self.coef, dtype=np.float64)
        return matrix @ weights + float(self.intercept)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "features": list(self.features),
            "coef": [float(c) for c in self.coef],
            "intercept": float(self.intercept),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> LinearRankModel:
        return cls(
            name=str(payload["name"]),
            features=tuple(payload["features"]),
            coef=tuple(float(c) for c in payload["coef"]),
            intercept=float(payload["intercept"]),
        )


def load_model_bundle(path: Path = WEIGHTS_PATH) -> dict[str, Any]:
    """Load portable JSON Ridge weights and training cohort metadata."""
    weight_file = Path(path)
    if not weight_file.is_file():
        raise FileNotFoundError(
            f"Model weights not found at {weight_file}. Run `python -m variantscout.pipeline --publish`."
        )
    raw = json.loads(weight_file.read_text(encoding="utf-8"))
    models = {key: LinearRankModel.from_dict(cfg) for key, cfg in raw["models"].items()}
    return {
        "schema_version": raw.get("schema_version", 1),
        "models": models,
        "training_cohort": raw.get("training_cohort", {}),
        "metadata": raw.get("metadata", {}),
    }


def save_model_bundle(bundle: dict[str, Any], path: Path = WEIGHTS_PATH) -> None:
    """Atomically write portable JSON Ridge weights and provenance metadata."""
    serializable = {
        "schema_version": bundle.get("schema_version", 1),
        "models": {
            key: model.to_dict() if isinstance(model, LinearRankModel) else model
            for key, model in bundle["models"].items()
        },
        "training_cohort": bundle.get("training_cohort", {}),
        "metadata": bundle.get("metadata", {}),
    }
    with atomic_output(Path(path)) as pending:
        pending.write_text(json.dumps(serializable, indent=2) + "\n", encoding="utf-8")


def parse_fasta(text: str) -> str:
    """Parse a single FASTA record or raw sequence; reject multi-record submissions."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if any(line.startswith(">") for line in lines[1:]):
        raise ValueError("Submit exactly one FASTA record.")
    seq_lines = [line for line in lines if not line.startswith(">")]
    return "".join(seq_lines).upper().replace(" ", "").replace("\t", "").replace("\r", "")


def validate_sequence(seq: str) -> tuple[bool, str]:
    """Validate standard 20-amino-acid alphabet and ESM-2 length bounds (10..1022)."""
    if not seq:
        return False, "Please provide a protein sequence."
    invalid = sorted(set(seq) - set(AA))
    if invalid:
        return (
            False,
            f"Invalid character(s) detected: {', '.join(invalid)}. "
            "Only the 20 standard amino acids (ACDEFGHIKLMNPQRSTVWY) are accepted.",
        )
    if len(seq) < 10:
        return False, f"Sequence length ({len(seq)}) is too short; minimum length is 10 residues."
    if len(seq) > 1022:
        return False, f"Sequence length ({len(seq)}) exceeds ESM-2 limit of 1022 residues."
    return True, ""


def is_valid_feature_cache(
    parquet_path: Path, seq: str, *, with_alignment: bool = False
) -> bool:
    """Verify a cached full-landscape Parquet file covers all L*19 mutations cleanly."""
    if not parquet_path.is_file() or not seq:
        return False
    try:
        table = pd.read_parquet(parquet_path)
        features = FEATURES_FULL if with_alignment else FEATURES_FALLBACK
        required = {"pos", "wt", "mt", "mutant", "plddt", *features}
        if not required.issubset(table.columns):
            return False
        if not np.isfinite(table[features].to_numpy(dtype=np.float64)).all():
            return False
        if len(table) != len(seq) * (len(AA) - 1):
            return False
        if not pd.api.types.is_integer_dtype(table["pos"]) or not table["pos"].between(1, len(seq)).all():
            return False
        if table.duplicated(["pos", "mt"]).any():
            return False
        expected_wt = table["pos"].map(dict(enumerate(seq, start=1)))
        valid_rows = (
            table["wt"].eq(expected_wt)
            & table["mt"].isin(list(AA))
            & table["mt"].ne(table["wt"])
            & table["mutant"].eq(table["wt"] + table["pos"].astype(str) + table["mt"])
        )
        return bool(valid_rows.all())
    except (OSError, ValueError, TypeError):
        return False


def score_all_mutations(
    seq: str,
    freq: np.ndarray | None,
    rsa_dict: dict[int, float],
    plddt_dict: dict[int, float],
    logprobs: np.ndarray,
    tok: Any,
) -> pd.DataFrame:
    """Build the full L*19 single-substitution feature table for a protein sequence."""
    rows = [
        {
            "mutant": f"{wt}{pos1}{mt}",
            "pos": pos1,
            "wt": wt,
            "mt": mt,
            "blosum": float(B62[wt, mt]),
            "rsa": rsa_dict.get(pos1, np.nan),
            "plddt": plddt_dict.get(pos1, np.nan),
        }
        for pos1, wt in enumerate(seq, start=1)
        if wt in AA
        for mt in AA
        if mt != wt
    ]
    if not rows:
        return pd.DataFrame(columns=["mutant", "pos", "wt", "mt", "blosum", "rsa", "plddt", "esm"])

    df = pd.DataFrame(rows)
    if freq is not None:
        cols = df["pos"].to_numpy() - 1
        df["evo"] = evo_scores(freq, cols, df["wt"], df["mt"])
        df["entropy"] = site_entropy(freq)[cols]

    df["esm"] = esm_mutation_scores(logprobs, tok, df["pos"].to_numpy(), df["wt"], df["mt"])
    return df


def assign_rank_tiers(scores: pd.Series) -> tuple[list[str], pd.Series]:
    """Assign within-protein relative percentile tiers to predicted scores."""
    pct = scores.rank(pct=True)
    tiers = [
        "🟢 Tier 1 (≥99th percentile)"
        if p >= 0.99
        else "🟡 Tier 2 (95th–99th percentile)"
        if p >= 0.95
        else "⚪ Tier 3 (85th–95th percentile)"
        if p >= 0.85
        else "Low (< 85%)"
        for p in pct
    ]
    return tiers, pct


def rank_score_mutations(
    df: pd.DataFrame,
    model_bundle: dict[str, Any],
    *,
    model_tag: str = "35M",
    has_msa: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, LinearRankModel, LinearRankModel]:
    """Score mutations using within-protein rank normalization for fallback and (optionally) full models."""
    out = df.copy()
    models = model_bundle["models"]
    suffix = "650m" if model_tag == "650M" and "full_650m" in models else "35m"
    ridge_full: LinearRankModel = models[f"full_{suffix}"]
    ridge_fallback: LinearRankModel = models[f"fallback_{suffix}"]

    feat_fallback = out[FEATURES_FALLBACK].rank(pct=True)
    out["score_fallback"] = ridge_fallback.predict(feat_fallback)
    out["tier_fallback"], out["pct_fallback"] = assign_rank_tiers(out["score_fallback"])
    out["rank_fallback"] = out["score_fallback"].rank(ascending=False, method="min").astype(int)

    feat_full: pd.DataFrame | None = None
    if has_msa:
        feat_full = out[FEATURES_FULL].rank(pct=True)
        out["score_full"] = ridge_full.predict(feat_full)
        out["tier_full"], out["pct_full"] = assign_rank_tiers(out["score_full"])
        out["rank_full"] = out["score_full"].rank(ascending=False, method="min").astype(int)
        out["rank_shift"] = out["rank_fallback"] - out["rank_full"]
        out["score"] = out["score_full"]
    else:
        out["score"] = out["score_fallback"]

    return out, feat_fallback, feat_full, ridge_full, ridge_fallback


def apply_diversity_cap(
    df_sorted: pd.DataFrame, max_per_pos: int = 2, top_n: int = 20
) -> pd.DataFrame:
    """Cap top-N picks to at most max_per_pos substitutions at any single residue position."""
    pos_counts: dict[int, int] = {}
    picked: list[Any] = []
    for idx, row in df_sorted.iterrows():
        pos = int(row["pos"])
        if pos_counts.get(pos, 0) < max_per_pos:
            picked.append(idx)
            pos_counts[pos] = pos_counts.get(pos, 0) + 1
            if len(picked) >= top_n:
                break
    return df_sorted.loc[picked].copy()


def format_candidates_table(
    candidate_df: pd.DataFrame,
    score_col: str,
    tier_col: str,
    feat_cols: list[str],
    max_per_pos: int = 2,
    top_n: int = 20,
) -> pd.DataFrame:
    """Sort, diversity-cap, and format top candidate substitutions for presentation."""
    picked = apply_diversity_cap(
        candidate_df.sort_values(by=score_col, ascending=False),
        max_per_pos=max_per_pos,
        top_n=top_n,
    )
    display_cols = ["mutant", "pos", "wt", "mt", score_col, *feat_cols]
    for extra in ("plddt", "low_plddt"):
        if extra in picked.columns:
            display_cols.append(extra)
    out = picked[display_cols].copy()
    out.insert(0, "Tier", picked[tier_col])
    out = out.rename(columns={score_col: "score"})
    float_cols = [c for c in out.columns if pd.api.types.is_float_dtype(out[c])]
    out[float_cols] = out[float_cols].round(3)
    return out


def compute_feature_attributions(
    model: LinearRankModel, rank_row: dict[str, float]
) -> pd.DataFrame:
    """Compute centered per-signal contributions: weight * (percentile - 0.5).

    Centering around the median (0.50) shows whether each signal pushes a mutation above (+)
    or below (-) an average substitution, rather than showing all-positive raw products.
    """
    rows = []
    for feat_name, coef in zip(model.features, model.coef):
        pct = float(rank_row.get(feat_name, 0.5))
        centered = coef * (pct - 0.5)
        rows.append(
            {
                "Signal": FEATURE_LABELS.get(feat_name, feat_name),
                "Contribution": round(centered, 4),
                "Direction": "Favorable (+)" if centered >= 0 else "Unfavorable (−)",
                "Weight": round(coef, 4),
                "Percentile": f"{pct * 100:.1f}%",
            }
        )
    return pd.DataFrame(rows)


def generate_combinatorial_mutants(
    single_df: pd.DataFrame,
    score_col: str,
    tier_col: str | None = None,
    ca_coords: dict[int, np.ndarray] | None = None,
    pool_size: int = 12,
    min_dist_filter: float = 5.0,
    only_tolerant: bool = True,
) -> pd.DataFrame:
    """Pair top single mutants under an additive heuristic with 3D C-alpha distance checks.

    Explicitly filters using `tier_col` when `only_tolerant=True` and evaluates contact risk
    against the user-selected `min_dist_filter` threshold.
    """
    df_pool = single_df.sort_values(by=score_col, ascending=False)
    resolved_tier_col = tier_col if tier_col and tier_col in df_pool.columns else (
        "Tier" if "Tier" in df_pool.columns else None
    )
    if only_tolerant and resolved_tier_col is not None:
        df_pool = df_pool[
            df_pool[resolved_tier_col].astype(str).str.contains("Tier 1|Tier 2", regex=True)
        ]

    singles = df_pool.head(pool_size).to_dict(orient="records")
    ca_coords = ca_coords or {}
    pairs: list[dict[str, Any]] = []

    contact_label = f"⚠️ Contact (< {min_dist_filter:.1f}Å)"
    distant_label = f"✅ Distant (≥ {min_dist_filter:.1f}Å)"
    unknown_label = "❓ Unknown (No PDB)"

    for m1, m2 in itertools.combinations(singles, 2):
        if m1["pos"] == m2["pos"]:
            continue
        if m1["pos"] > m2["pos"]:
            m1, m2 = m2, m1

        p1, p2 = int(m1["pos"]), int(m2["pos"])
        dist = (
            float(np.linalg.norm(ca_coords[p1] - ca_coords[p2]))
            if p1 in ca_coords and p2 in ca_coords
            else None
        )
        is_contact = bool(dist < min_dist_filter) if dist is not None else False
        status = contact_label if is_contact else (distant_label if dist is not None else unknown_label)

        has_esm = pd.notna(m1.get("esm")) and pd.notna(m2.get("esm"))
        has_evo = pd.notna(m1.get("evo")) and pd.notna(m2.get("evo"))
        pairs.append(
            {
                "pair": f"{m1['mutant']} + {m2['mutant']}",
                "pos1": p1,
                "mut1": m1["mutant"],
                "score1": round(float(m1[score_col]), 3),
                "pos2": p2,
                "mut2": m2["mutant"],
                "score2": round(float(m2[score_col]), 3),
                "score_double": round(float(m1[score_col]) + float(m2[score_col]), 3),
                "ca_dist": round(dist, 1) if dist is not None else None,
                "contact_risk": is_contact,
                "status": status,
                "esm_sum": round(float(m1["esm"]) + float(m2["esm"]), 3) if has_esm else None,
                "evo_sum": round(float(m1["evo"]) + float(m2["evo"]), 3) if has_evo else None,
            }
        )

    out_df = pd.DataFrame(pairs)
    if out_df.empty:
        return out_df

    out_df = out_df.sort_values(by="score_double", ascending=False).reset_index(drop=True)
    pct = out_df["score_double"].rank(pct=True)
    tiers = [
        "🟢 Tier 1 (≥90th percentile)"
        if p >= 0.90
        else "🟡 Tier 2 (70th–90th percentile)"
        if p >= 0.70
        else "⚪ Tier 3 (<70th percentile)"
        for p in pct
    ]
    out_df.insert(0, "Tier", tiers)
    return out_df
