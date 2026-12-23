"""Unified reproducible benchmark, scaling analysis, GFP shortlist check, and model export."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any, Callable
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import ndcg_score
from sklearn.model_selection import LeaveOneGroupOut

from .cache_io import (
    atomic_output,
    benchmark_run,
    canonical_json_sha256,
    file_sha256,
    installed_package_versions,
)
from .data import (
    ASSAY_CACHE_DIR,
    BENCHMARK_COHORT,
    COHORT_UNIPROT_ACCESSIONS,
    DMS_DIR,
    MSA_DIR,
    RAW_DIR,
    RESULTS_DIR,
    ROOT,
    STRUCT_DIR,
    WEIGHTS_PATH,
    ZERO_SHOT_DIR,
    check_numbering,
    load_assay,
    load_reference,
)
from .esm import DEFAULT_MODEL, _load_model, esm_mutation_scores, score_sequence
from .figures import (
    plot_esm_scaling_vs_depth,
    plot_fitness_heatmap,
    plot_model_benchmark_comparison,
    plot_signal_vs_msa_depth,
)
from .msa import evo_scores, frequencies, load_msa, site_entropy
from .scoring import (
    B62,
    FEATURES_FALLBACK,
    FEATURES_FULL,
    LinearRankModel,
    apply_diversity_cap,
    save_model_bundle,
)
from .structure import compute_rsa_plddt, validate_structure_mapping

PROTEINGYM_BASELINES: tuple[tuple[str, str], ...] = (
    ("ESM2_8M", "ESM2_8M"),
    ("ESM2_35M (ProteinGym ref)", "ESM2_35M"),
    ("ESM2_150M", "ESM2_150M"),
    ("ESM2_650M", "ESM2_650M"),
    ("ESM2_3B", "ESM2_3B"),
    ("Site-Independent MSA", "Site_Independent"),
    ("MSA Transformer", "MSA_Transformer_single"),
    ("Tranception L", "Tranception_L"),
    ("GEMME", "GEMME"),
    ("EVE", "EVE_single"),
)

GFP_TRAINING_ASSAYS: tuple[str, str] = ("CALM1_HUMAN_Weile_2017", "TPMT_HUMAN_Matreyek_2018")
GFP_REPORTER_ASSAY: str = "GFP_AEQVI_Sarkisyan_2016"


# ---------------------------------------------------------------------------
# Feature extraction per assay (keyed by dms_id to avoid UniProt collisions)
# ---------------------------------------------------------------------------


def score_assay(
    dms_id: str,
    ref: pd.DataFrame,
    *,
    cache_dir: Path | None = None,
    force_recompute: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute or load validated per-mutation features for a single ProteinGym assay."""
    row = ref.loc[dms_id]
    df = load_assay(dms_id, ref)
    target_cache = Path(cache_dir) if cache_dir is not None else ASSAY_CACHE_DIR
    target_cache.mkdir(parents=True, exist_ok=True)
    # Keyed strictly by dms_id (never UniProt_ID) so multi-assay proteins cannot collide
    parquet_path = target_cache / f"{dms_id}.parquet"

    if not force_recompute and parquet_path.is_file():
        cached = pd.read_parquet(parquet_path)
        feat_cols = [
            c
            for c in ("evo", "entropy", "blosum", "rsa", "plddt", "esm", "esm_650m")
            if c in cached.columns
        ]
        if "mutant" not in cached.columns or set(cached["mutant"]) != set(df["mutant"]):
            raise ValueError(f"{dms_id}: cached mutation coverage differs from assay")
        df = df.merge(cached[["mutant", *feat_cols]], on="mutant", validate="one_to_one")
    else:
        query, msa = load_msa(MSA_DIR / row.MSA_filename)
        check_numbering(row, df, query)

        freq = frequencies(msa)
        cols = df["pos"].to_numpy() - int(row.MSA_start)
        df["evo"] = evo_scores(freq, cols, df["wt"], df["mt"])
        df["entropy"] = site_entropy(freq)[cols]
        df["blosum"] = [float(B62[w, m]) for w, m in zip(df["wt"], df["mt"])]

        pdb_text = (STRUCT_DIR / row.pdb_file).read_text(encoding="utf-8")
        validate_structure_mapping(pdb_text, str(row.target_seq))
        rsa, plddt = compute_rsa_plddt(pdb_text)
        df["rsa"] = df["pos"].map(rsa)
        df["plddt"] = df["pos"].map(plddt)

        tok, _, _ = _load_model(DEFAULT_MODEL)
        logprobs = score_sequence(
            str(row.target_seq),
            model_name=DEFAULT_MODEL,
            force_recompute=force_recompute,
        )
        df["esm"] = esm_mutation_scores(logprobs, tok, df["pos"].to_numpy(), df["wt"], df["mt"])

        # Attach reference ESM2_650M zero-shot score when available locally for scaling study
        zs_path = ZERO_SHOT_DIR / f"{dms_id}.csv"
        if zs_path.is_file():
            zs = pd.read_csv(zs_path, usecols=["mutant", "ESM2_650M"])
            zs = zs.loc[~zs["mutant"].str.contains(":", regex=False)]
            df = df.merge(zs, on="mutant", how="left", validate="one_to_one").rename(
                columns={"ESM2_650M": "esm_650m"}
            )

        with atomic_output(parquet_path) as pending:
            df.to_parquet(pending, index=False)

    has_evo = "evo" in df.columns and df["evo"].notna().any()
    top10 = df.dropna(subset=["evo"]).nlargest(10, "evo") if has_evo else df.iloc[:0]

    def _rho(col: str) -> float:
        if col not in df.columns or df[col].isna().all():
            return float("nan")
        valid = df[[col, "DMS_score"]].dropna()
        if len(valid) < 2 or valid[col].nunique() < 2 or valid["DMS_score"].nunique() < 2:
            return float("nan")
        return float(spearmanr(valid[col], valid["DMS_score"]).statistic)

    summary: dict[str, Any] = {
        "assay": dms_id,
        "uniprot": str(row.UniProt_ID),
        "type": str(row.coarse_selection_type),
        "mutants": len(df),
        "neff_L": float(row.MSA_Neff_L),
        "rho_evo": _rho("evo"),
        "rho_entropy": _rho("entropy"),
        "rho_blosum": _rho("blosum"),
        "rho_rsa": _rho("rsa"),
        "rho_esm_35m": _rho("esm"),
        "rho_esm_650m": _rho("esm_650m"),
        "top10_evo_fn": float(top10["DMS_score_bin"].mean()) if len(top10) else float("nan"),
        "top10_reason": "" if has_evo else "Evolutionary ranking unavailable",
        "random_fn": float(df["DMS_score_bin"].mean()),
    }
    return df, summary


def build_dataset(
    ref: pd.DataFrame,
    cohort: tuple[str, ...] = BENCHMARK_COHORT,
    *,
    force_recompute: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Score every assay in the cohort and assemble the combined training/evaluation table."""
    frames: list[pd.DataFrame] = []
    summaries: list[dict[str, Any]] = []
    per_assay: dict[str, pd.DataFrame] = {}

    for idx, dms_id in enumerate(cohort, start=1):
        print(f"[{idx:02d}/{len(cohort)}] scoring {dms_id} ...")
        df, summary = score_assay(dms_id, ref, force_recompute=force_recompute)
        missing = sorted(set(FEATURES_FULL) - set(df.columns))
        if missing:
            raise ValueError(f"{dms_id}: missing evaluation features {missing}")
        if df[FEATURES_FULL].isna().any().any():
            raise ValueError(f"{dms_id}: NaN values present in required features")

        summaries.append(summary)
        per_assay[dms_id] = df

        keep_cols = ["assay", "uniprot", "DMS_score", "DMS_score_bin", *FEATURES_FULL]
        df_copy = df.copy()
        df_copy["assay"] = dms_id
        df_copy["uniprot"] = str(ref.loc[dms_id].UniProt_ID)
        if "esm_650m" in df_copy.columns:
            keep_cols.append("esm_650m")
        frames.append(df_copy[keep_cols])

    return pd.concat(frames, ignore_index=True), pd.DataFrame(summaries), per_assay


# ---------------------------------------------------------------------------
# Normalization, LOO cross-validation, bootstrap intervals, and ablation
# ---------------------------------------------------------------------------


def rank_normalise(series: pd.Series) -> pd.Series:
    """Map values to within-assay [0, 1] percentile ranks."""
    return series.rank(pct=True)


def normalise_within_assay(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Rank-normalise target and specified features independently within each assay."""
    out = df.copy()
    out["y"] = out.groupby("assay")["DMS_score"].transform(rank_normalise)
    for col in feature_cols:
        out[col] = out.groupby("assay")[col].transform(rank_normalise)
    return out


def precision_at_k(sub: pd.DataFrame, pred_col: str, k: int = 10) -> tuple[float, float]:
    """Return (functional binary P@k, true top-decile P@k) on measured rows."""
    top = sub.nlargest(k, pred_col)
    p_bin = float(top["DMS_score_bin"].mean())
    thr = float(sub["DMS_score"].quantile(0.9))
    p_top = float((top["DMS_score"] >= thr).mean())
    return p_bin, p_top


def random_precision(sub: pd.DataFrame) -> tuple[float, float]:
    """Exact expected precision@k for a uniform random ranker (= assay base rates)."""
    p_bin = float(sub["DMS_score_bin"].mean())
    thr = float(sub["DMS_score"].quantile(0.9))
    p_top = float((sub["DMS_score"] >= thr).mean())
    return p_bin, p_top


def bootstrap_ci(
    values: pd.Series | np.ndarray | list[float],
    n: int = 1000,
    alpha: float = 0.05,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap 95% CI for the mean of per-protein metric values."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    generator = rng if rng is not None else np.random.default_rng(42)
    samples = generator.choice(arr, size=(n, arr.size), replace=True).mean(axis=1)
    lo = float(np.percentile(samples, 100.0 * alpha / 2.0))
    hi = float(np.percentile(samples, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


def make_ridge() -> Ridge:
    return Ridge(alpha=1.0)


def make_lgbm() -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=15,
        random_state=42,
        verbose=-1,
    )


def run_loo(
    df: pd.DataFrame,
    feature_cols: list[str],
    model_fn: Callable[[], Any],
) -> pd.DataFrame:
    """Compute out-of-fold predictions via Leave-One-Protein-Out CV grouped by UniProt ID."""
    out = df.copy()
    out["pred"] = np.nan
    groups = out["uniprot"].to_numpy()
    X = out[feature_cols].to_numpy(dtype=np.float64)
    y = out["y"].to_numpy(dtype=np.float64)

    for tr_idx, te_idx in LeaveOneGroupOut().split(X, groups=groups):
        model = model_fn()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X[tr_idx], y[tr_idx])
        out.iloc[te_idx, out.columns.get_loc("pred")] = model.predict(X[te_idx])
    return out


def evaluate_predictions(df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """Compute per-assay ranking metrics from out-of-fold predictions."""
    rows = []
    for assay, sub in df.groupby("assay"):
        valid = sub.dropna(subset=["pred"])
        rho = float(spearmanr(valid["pred"], valid["DMS_score"]).statistic)

        rel = valid["y"].to_numpy(dtype=np.float64).reshape(1, -1)
        scores = valid["pred"].to_numpy(dtype=np.float64).reshape(1, -1)
        ndcg10 = float(ndcg_score(rel, scores, k=min(10, len(valid)))) if len(valid) >= 2 else float("nan")
        ndcg50 = float(ndcg_score(rel, scores, k=min(50, len(valid)))) if len(valid) >= 2 else float("nan")

        p_bin, p_top = precision_at_k(valid, "pred", k=10)
        rp_bin, rp_top = random_precision(valid)
        rows.append(
            {
                "model": model_name,
                "assay": assay,
                "uniprot": str(valid["uniprot"].iat[0]),
                "measured": len(valid),
                "picked": min(10, len(valid)),
                "spearman": rho,
                "ndcg10": ndcg10,
                "ndcg50": ndcg50,
                "p10_bin": p_bin,
                "p10_top": p_top,
                "rand_bin": rp_bin,
                "rand_top": rp_top,
            }
        )
    return pd.DataFrame(rows)


def protein_intervals(metrics: pd.DataFrame) -> pd.DataFrame:
    """Average assays within each protein before computing 95% bootstrap CIs and paired gains."""
    paired = metrics.assign(
        binary_gain=metrics["p10_bin"] - metrics["rand_bin"],
        top_decile_gain=metrics["p10_top"] - metrics["rand_top"],
    )
    cols = [
        "spearman",
        "ndcg10",
        "p10_bin",
        "p10_top",
        "rand_bin",
        "rand_top",
        "binary_gain",
        "top_decile_gain",
    ]
    rows = []
    for model, group in paired.groupby("model", sort=False):
        proteins = group.groupby("uniprot")[cols].mean()
        for col in cols:
            vals = proteins[col].dropna()
            if vals.empty:
                continue
            lo, hi = bootstrap_ci(vals)
            rows.append(
                {
                    "model": model,
                    "metric": col,
                    "proteins": len(vals),
                    "mean": float(vals.mean()),
                    "ci_lower": lo,
                    "ci_upper": hi,
                }
            )
    return pd.DataFrame(rows)


def run_ablation(
    df_norm: pd.DataFrame,
    feature_cols: list[str],
    model_fn: Callable[[], Any],
    model_label: str,
) -> pd.DataFrame:
    """Leave-one-feature-out Ridge ablation measured by protein-averaged Spearman change."""
    full_pred = run_loo(df_norm, feature_cols, model_fn)
    full_mean = float(
        evaluate_predictions(full_pred, model_label).groupby("uniprot")["spearman"].mean().mean()
    )
    rows = [
        {
            "model": model_label,
            "dropped": "none (full model)",
            "mean_spearman": full_mean,
            "delta": 0.0,
        }
    ]
    for feat in feature_cols:
        remaining = [f for f in feature_cols if f != feat]
        pred_df = run_loo(df_norm, remaining, model_fn)
        mean_rho = float(
            evaluate_predictions(pred_df, model_label).groupby("uniprot")["spearman"].mean().mean()
        )
        rows.append(
            {
                "model": model_label,
                "dropped": feat,
                "mean_spearman": mean_rho,
                "delta": mean_rho - full_mean,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# ProteinGym scaling & leaderboard comparison
# ---------------------------------------------------------------------------


def build_scaling_comparison(
    ref: pd.DataFrame,
    loo_metrics: pd.DataFrame,
    cohort: tuple[str, ...] = BENCHMARK_COHORT,
) -> pd.DataFrame:
    """Compare VariantScout LOO models against ProteinGym zero-shot baselines on the exact cohort."""
    rows = []

    # 1. ProteinGym zero-shot reference baselines
    per_baseline: dict[str, list[float]] = {label: [] for label, _ in PROTEINGYM_BASELINES}
    for dms_id in cohort:
        zs_path = ZERO_SHOT_DIR / f"{dms_id}.csv"
        if not zs_path.is_file():
            continue
        assay_df = load_assay(dms_id, ref)
        zs = pd.read_csv(zs_path)
        zs = zs.loc[~zs["mutant"].str.contains(":", regex=False)]
        wanted = [col for _, col in PROTEINGYM_BASELINES if col in zs.columns]
        merged = assay_df[["mutant", "DMS_score"]].merge(zs[["mutant", *wanted]], on="mutant")
        for label, col in PROTEINGYM_BASELINES:
            if col in merged.columns:
                sub = merged[["DMS_score", col]].dropna()
                if len(sub) > 10:
                    per_baseline[label].append(float(spearmanr(sub[col], sub["DMS_score"]).statistic))

    for label, vals in per_baseline.items():
        if not vals:
            continue
        lo, hi = bootstrap_ci(vals)
        rows.append(
            {
                "model": label,
                "category": "ProteinGym Zero-Shot",
                "proteins": len(vals),
                "mean_spearman": float(np.mean(vals)),
                "median_spearman": float(np.median(vals)),
                "ci_lower": lo,
                "ci_upper": hi,
            }
        )

    # 2. VariantScout LOO CV models
    for model_name, group in loo_metrics.groupby("model", sort=False):
        prot_scores = group.groupby("uniprot")["spearman"].mean().to_numpy()
        lo, hi = bootstrap_ci(prot_scores)
        rows.append(
            {
                "model": model_name,
                "category": "VariantScout (LOO CV)",
                "proteins": len(prot_scores),
                "mean_spearman": float(np.mean(prot_scores)),
                "median_spearman": float(np.median(prot_scores)),
                "ci_lower": lo,
                "ci_upper": hi,
            }
        )

    return pd.DataFrame(rows).sort_values("mean_spearman", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Held-out measured GFP shortlist check (with SHA-256 provenance)
# ---------------------------------------------------------------------------


def run_gfp_shortlist_check(ref: pd.DataFrame, out_path: Path) -> dict[str, Any]:
    """Evaluate the exact app filter (pLDDT >= 70, max 2/pos, top 20) on held-out measured GFP."""
    if ref.loc[GFP_REPORTER_ASSAY, "UniProt_ID"] in set(
        ref.loc[list(GFP_TRAINING_ASSAYS), "UniProt_ID"]
    ):
        raise ValueError("Reporter protein overlaps GFP training proteins.")

    def _measured_table(assay: str) -> pd.DataFrame:
        row = ref.loc[assay]
        df = load_assay(assay, ref)
        query, alignment = load_msa(MSA_DIR / row.MSA_filename)
        check_numbering(row, df, query)
        freq = frequencies(alignment)
        idx = df["pos"].to_numpy() - int(row.MSA_start)
        df["evo"] = evo_scores(freq, idx, df["wt"], df["mt"])
        df["entropy"] = site_entropy(freq)[idx]
        df["blosum"] = [float(B62[w, m]) for w, m in zip(df["wt"], df["mt"])]
        pdb_text = (STRUCT_DIR / row.pdb_file).read_text(encoding="utf-8")
        validate_structure_mapping(pdb_text, str(row.target_seq))
        rsa, confidence = compute_rsa_plddt(pdb_text)
        df["rsa"] = df["pos"].map(rsa)
        df["plddt"] = df["pos"].map(confidence)
        zs = pd.read_csv(ZERO_SHOT_DIR / f"{assay}.csv", usecols=["mutant", "ESM2_35M"])
        zs = zs.loc[~zs["mutant"].str.contains(":", regex=False)]
        df = df.merge(zs, on="mutant", how="left", validate="one_to_one").rename(
            columns={"ESM2_35M": "esm"}
        )
        if not np.isfinite(df[[*FEATURES_FULL, "plddt", "DMS_score", "DMS_score_bin"]]).all().all():
            raise ValueError(f"{assay}: missing finite measured values for GFP check.")
        return df

    input_files: list[Path] = [RAW_DIR / "DMS_substitutions.csv"]
    for assay in (*GFP_TRAINING_ASSAYS, GFP_REPORTER_ASSAY):
        row = ref.loc[assay]
        input_files.extend(
            [
                DMS_DIR / row.DMS_filename,
                MSA_DIR / row.MSA_filename,
                STRUCT_DIR / row.pdb_file,
                ZERO_SHOT_DIR / f"{assay}.csv",
            ]
        )
    input_files.extend(sorted(Path(__file__).parent.glob("*.py")))

    manifest = {
        "schema": 2,
        "training": list(GFP_TRAINING_ASSAYS),
        "held_out": GFP_REPORTER_ASSAY,
        "reference_column": "ESM2_35M",
        "features": FEATURES_FULL,
        "packages": installed_package_versions(("numpy", "pandas", "scipy", "scikit-learn", "biopython")),
        "inputs": {p.relative_to(ROOT).as_posix(): file_sha256(p) for p in input_files},
    }

    x_train, y_train = [], []
    for assay in GFP_TRAINING_ASSAYS:
        tbl = _measured_table(assay)
        x_train.append(tbl[FEATURES_FULL].rank(pct=True))
        y_train.append(tbl["DMS_score"].rank(pct=True))

    model = Ridge(alpha=1.0).fit(pd.concat(x_train).to_numpy(), pd.concat(y_train).to_numpy())
    reporter = _measured_table(GFP_REPORTER_ASSAY)
    reporter["prediction"] = model.predict(reporter[FEATURES_FULL].rank(pct=True).to_numpy())
    reporter["top_decile"] = reporter["DMS_score"].ge(reporter["DMS_score"].quantile(0.9))

    eligible = reporter.loc[reporter["plddt"].ge(70)].reset_index(drop=True)
    picks = apply_diversity_cap(eligible.sort_values("prediction", ascending=False), max_per_pos=2, top_n=20)
    if picks.empty:
        raise ValueError("No eligible measured GFP substitutions.")

    labels = ["DMS_score_bin", "top_decile"]
    rng = np.random.default_rng(42)
    random_rates = []
    for _ in range(2000):
        shuffled = eligible.iloc[rng.permutation(len(eligible))]
        first_two = shuffled.groupby("pos", sort=False).cumcount().lt(2)
        sample = shuffled.loc[first_two].head(20)
        random_rates.append(sample[labels].mean().to_numpy())

    result = {
        "measured": int(len(reporter)),
        "eligible": int(len(eligible)),
        "picks": int(len(picks)),
        "functional_hits": int(picks["DMS_score_bin"].sum()),
        "top_decile_hits": int(picks["top_decile"].sum()),
        "precision": {k: float(picks[k].mean()) for k in labels},
        "random_draws": len(random_rates),
        "random_precision": {k: float(v) for k, v in zip(labels, np.mean(random_rates, axis=0))},
        "random_monte_carlo_se": {
            k: float(v)
            for k, v in zip(labels, np.std(random_rates, axis=0, ddof=1) / np.sqrt(len(random_rates)))
        },
    }
    record = {
        "manifest": manifest,
        "result": result,
        "result_sha256": canonical_json_sha256(result),
    }
    with atomic_output(out_path) as pending:
        pending.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def verify_gfp_report(path: Path, expected_manifest: dict[str, Any]) -> dict[str, Any] | None:
    """Verify integrity and provenance of a saved GFP shortlist report."""
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        result = record["result"]
        if (
            record["manifest"] != expected_manifest
            or record["result_sha256"] != canonical_json_sha256(result)
        ):
            return None
        return result
    except (KeyError, TypeError, ValueError, OSError):
        return None


# ---------------------------------------------------------------------------
# Fit portable JSON Ridge weights for deployment
# ---------------------------------------------------------------------------


def fit_deploy_model_bundle(raw_df: pd.DataFrame) -> dict[str, Any]:
    """Fit portable JSON Ridge weights (full & fallback, 35M & 650M) across all 20 cohort assays."""
    def _fit_linear(norm_df: pd.DataFrame, feat_cols: list[str], name: str, export_names: list[str]) -> LinearRankModel:
        m = Ridge(alpha=1.0).fit(norm_df[feat_cols].to_numpy(dtype=np.float64), norm_df["y"].to_numpy(dtype=np.float64))
        return LinearRankModel(
            name=name,
            features=tuple(export_names),
            coef=tuple(float(c) for c in m.coef_),
            intercept=float(m.intercept_),
        )

    df_35 = normalise_within_assay(raw_df, FEATURES_FULL)
    models: dict[str, LinearRankModel] = {
        "full_35m": _fit_linear(df_35, FEATURES_FULL, "Ridge Full (ESM-2 35M)", FEATURES_FULL),
        "fallback_35m": _fit_linear(df_35, FEATURES_FALLBACK, "Ridge Fallback (ESM-2 35M)", FEATURES_FALLBACK),
    }

    if "esm_650m" in raw_df.columns and raw_df["esm_650m"].notna().all():
        cols_650_full = ["evo", "entropy", "blosum", "rsa", "esm_650m"]
        cols_650_fb = ["blosum", "rsa", "esm_650m"]
        df_650 = normalise_within_assay(raw_df, cols_650_full)
        models["full_650m"] = _fit_linear(df_650, cols_650_full, "Ridge Full (ESM-2 650M)", FEATURES_FULL)
        models["fallback_650m"] = _fit_linear(df_650, cols_650_fb, "Ridge Fallback (ESM-2 650M)", FEATURES_FALLBACK)

    return {
        "schema_version": 1,
        "models": models,
        "training_cohort": {
            "assays": list(BENCHMARK_COHORT),
            "uniprot_accessions": dict(COHORT_UNIPROT_ACCESSIONS),
        },
        "metadata": {
            "trained_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "alpha": 1.0,
            "normalization": "within_assay_percentile_rank",
            "packages": installed_package_versions(("numpy", "pandas", "scikit-learn")),
        },
    }


# ---------------------------------------------------------------------------
# Full pipeline orchestration
# ---------------------------------------------------------------------------


def run_pipeline(*, publish: bool = False, force_recompute: bool = False) -> Path:
    """Execute the full benchmark pipeline in an isolated run folder, optionally publishing outputs."""
    ref = load_reference()
    with benchmark_run("pipeline", ref, BENCHMARK_COHORT) as run_dir:
        print(f"Isolated run directory: {run_dir}")
        raw_df, signals_df, per_assay = build_dataset(ref, BENCHMARK_COHORT, force_recompute=force_recompute)

        # 1. Per-protein signal table
        signals_out = signals_df.round(4)
        signals_out.to_csv(run_dir / "tables" / "per_protein_signals.csv", index=False)

        # 2. LOO CV across 4 models
        df_35 = normalise_within_assay(raw_df, FEATURES_FULL)
        print("Running Leave-One-Protein-Out CV (Ridge Full 35M, Ridge Fallback 35M, LightGBM Full 35M) ...")
        loo_frames = [
            evaluate_predictions(run_loo(df_35, FEATURES_FULL, make_ridge), "Ridge Full (35M)"),
            evaluate_predictions(run_loo(df_35, FEATURES_FALLBACK, make_ridge), "Ridge Fallback (35M)"),
            evaluate_predictions(run_loo(df_35, FEATURES_FULL, make_lgbm), "LightGBM Full (35M)"),
        ]
        if "esm_650m" in raw_df.columns and raw_df["esm_650m"].notna().all():
            print("Running Leave-One-Protein-Out CV (Ridge Full 650M, Ridge Fallback 650M) ...")
            cols_650_full = ["evo", "entropy", "blosum", "rsa", "esm_650m"]
            cols_650_fb = ["blosum", "rsa", "esm_650m"]
            df_650 = normalise_within_assay(raw_df, cols_650_full)
            loo_frames.append(
                evaluate_predictions(run_loo(df_650, cols_650_full, make_ridge), "Ridge Full (650M)")
            )
            loo_frames.append(
                evaluate_predictions(run_loo(df_650, cols_650_fb, make_ridge), "Ridge Fallback (650M)")
            )

        loo_metrics = pd.concat(loo_frames, ignore_index=True)
        intervals_df = protein_intervals(loo_metrics)
        loo_metrics.round(4).to_csv(run_dir / "tables" / "loo_cv_results.csv", index=False)
        intervals_df.round(4).to_csv(run_dir / "tables" / "summary_intervals.csv", index=False)

        # 3. Feature ablation (Ridge 35M + Ridge 650M)
        print("Running leave-one-feature-out Ridge ablation ...")
        abl_frames = [run_ablation(df_35, FEATURES_FULL, make_ridge, "Ridge Full (35M)")]
        if "esm_650m" in raw_df.columns and raw_df["esm_650m"].notna().all():
            abl_650 = run_ablation(
                df_650, ["evo", "entropy", "blosum", "rsa", "esm_650m"], make_ridge, "Ridge Full (650M)"
            )
            abl_650["dropped"] = abl_650["dropped"].replace({"esm_650m": "esm"})
            abl_frames.append(abl_650)
        ablation_df = pd.concat(abl_frames, ignore_index=True)
        ablation_df.round(4).to_csv(run_dir / "tables" / "feature_ablation.csv", index=False)

        # 4. ProteinGym scaling & leaderboard comparison
        print("Building ProteinGym ESM-2 scaling & baseline comparison ...")
        scaling_df = build_scaling_comparison(ref, loo_metrics, BENCHMARK_COHORT)
        scaling_df.round(4).to_csv(run_dir / "tables" / "esm_scaling_comparison.csv", index=False)

        # 5. Held-out GFP shortlist verification
        if (ZERO_SHOT_DIR / f"{GFP_REPORTER_ASSAY}.csv").is_file():
            print("Running held-out measured GFP shortlist check ...")
            run_gfp_shortlist_check(ref, run_dir / "tables" / "gfp_shortlist_check.json")

        # 6. Publication-grade figures (4 clean, non-redundant plots)
        print("Generating clean publication-grade figures ...")
        plot_signal_vs_msa_depth(signals_df, run_dir / "figures" / "signal_vs_msa_depth.png")
        if "rho_esm_650m" in signals_df.columns and signals_df["rho_esm_650m"].notna().any():
            plot_esm_scaling_vs_depth(signals_df, run_dir / "figures" / "esm_scaling_vs_depth.png")
        plot_model_benchmark_comparison(
            scaling_df, run_dir / "figures" / "model_benchmark_comparison.png"
        )
        if "BLAT_ECOLX_Stiffler_2015" in per_assay:
            plot_fitness_heatmap(
                per_assay["BLAT_ECOLX_Stiffler_2015"],
                "TEM-1 Beta-Lactamase (BLAT_ECOLX) — Measured DMS Fitness Landscape",
                run_dir / "figures" / "tem1_fitness_landscape.png",
            )

        # 7. Fit portable JSON weights
        bundle = fit_deploy_model_bundle(raw_df)
        save_model_bundle(bundle, run_dir / "ridge_weights.json")

        if publish:
            print("Publishing verified tables, figures, and JSON model weights ...")
            pub_tables = RESULTS_DIR / "tables"
            pub_figures = RESULTS_DIR / "figures"
            pub_tables.mkdir(parents=True, exist_ok=True)
            pub_figures.mkdir(parents=True, exist_ok=True)

            for src_file in (run_dir / "tables").iterdir():
                with atomic_output(pub_tables / src_file.name) as pending:
                    shutil.copy2(src_file, pending)
            for src_file in (run_dir / "figures").iterdir():
                with atomic_output(pub_figures / src_file.name) as pending:
                    shutil.copy2(src_file, pending)
            save_model_bundle(bundle, WEIGHTS_PATH)
            print(f"Published results to {RESULTS_DIR} and weights to {WEIGHTS_PATH}")

        print("\n=== SUMMARY INTERVALS ===")
        print(intervals_df.round(4).to_string(index=False))
        print("\n=== SCALING COMPARISON ===")
        print(scaling_df.round(4).to_string(index=False))
        return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the VariantScout benchmark pipeline.")
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Atomically publish tables, figures, and models/ridge_weights.json.",
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Ignore cached assay/ESM features and recompute everything from raw ProteinGym files.",
    )
    args = parser.parse_args()
    run_pipeline(publish=args.publish, force_recompute=args.recompute)


if __name__ == "__main__":
    main()
