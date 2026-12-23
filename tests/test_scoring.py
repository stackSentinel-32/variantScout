"""Unit tests for scoring, validation, JSON weights, centered attribution, and combinatorics."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.components.charts import make_interactive_heatmap
from variantscout.data import (
    COHORT_UNIPROT_ACCESSIONS,
    TEM1_DEMO_SEQUENCE,
    get_training_cohort_identifiers,
)
from variantscout.scoring import (
    FEATURES_FALLBACK,
    FEATURES_FULL,
    LinearRankModel,
    apply_diversity_cap,
    compute_feature_attributions,
    generate_combinatorial_mutants,
    is_valid_feature_cache,
    load_model_bundle,
    parse_fasta,
    save_model_bundle,
    validate_sequence,
)


def test_fasta_and_sequence_validation():
    assert parse_fasta(">one\nAC\nDE") == "ACDE"
    with pytest.raises(ValueError, match="exactly one"):
        parse_fasta(">one\nAC\n>two\nDE")

    assert len(TEM1_DEMO_SEQUENCE) == 286
    assert validate_sequence(TEM1_DEMO_SEQUENCE)[0] is True
    assert validate_sequence("")[0] is False
    assert validate_sequence("MKTAY")[0] is False
    ok, msg = validate_sequence("ACDEFGHIKLB")
    assert not ok and "B" in msg


def test_training_cohort_identifiers_complete_offline():
    ids = get_training_cohort_identifiers()
    assert len(COHORT_UNIPROT_ACCESSIONS) == 20
    for entry, acc in COHORT_UNIPROT_ACCESSIONS.items():
        assert entry in ids
        assert acc in ids


def test_json_model_bundle_roundtrip_and_prediction(tmp_path: Path):
    bundle = {
        "schema_version": 1,
        "models": {
            "full_35m": LinearRankModel("full", tuple(FEATURES_FULL), (0.1, 0.05, 0.1, 0.3, 0.2), 0.15),
            "fallback_35m": LinearRankModel("fb", tuple(FEATURES_FALLBACK), (0.1, 0.3, 0.2), 0.2),
        },
        "training_cohort": {"assays": ["BLAT_ECOLX_Stiffler_2015"]},
        "metadata": {"alpha": 1.0},
    }
    path = tmp_path / "weights.json"
    save_model_bundle(bundle, path)
    loaded = load_model_bundle(path)

    row = pd.DataFrame([{f: 0.5 for f in FEATURES_FULL}])
    pred = loaded["models"]["full_35m"].predict(row)
    assert pred[0] == pytest.approx(0.15 + 0.5 * (0.1 + 0.05 + 0.1 + 0.3 + 0.2))

    # Centered attribution: below-median percentile yields negative contribution
    attr = compute_feature_attributions(loaded["models"]["full_35m"], {"evo": 0.9, "entropy": 0.5, "blosum": 0.1, "rsa": 0.8, "esm": 0.2})
    by_signal = dict(zip(attr["Signal"], attr["Contribution"]))
    assert by_signal["Evolutionary Log-Odds"] > 0.0
    assert by_signal["BLOSUM62 Prior"] < 0.0
    assert by_signal["Site Variability (Entropy)"] == 0.0


def test_feature_cache_validation_prevents_stale_leakage(tmp_path: Path):
    seq = "ACDEFGHIKLMNPQRSTVWY"
    pq = tmp_path / "cache.parquet"
    rows = [
        dict(pos=pos, wt=wt, mt=mt, mutant=f"{wt}{pos}{mt}", blosum=1.0, esm=0.0, rsa=0.5, plddt=90.0)
        for pos, wt in enumerate(seq, start=1)
        for mt in seq
        if mt != wt
    ]
    df_valid = pd.DataFrame(rows)
    for bad in [df_valid.iloc[:-1], df_valid.drop(columns="esm"), pd.concat([df_valid.iloc[1:], df_valid.iloc[[1]]])]:
        bad.to_parquet(pq, index=False)
        assert is_valid_feature_cache(pq, seq) is False

    df_valid.to_parquet(pq, index=False)
    assert is_valid_feature_cache(pq, seq) is True
    assert is_valid_feature_cache(pq, seq, with_alignment=True) is False
    assert is_valid_feature_cache(pq, "ACDEFGHIKLMNPQRSTVWA") is False


def test_combinatorial_respects_tier_col_and_dynamic_distance_filter():
    # Uses real app schema (`tier_full`, NOT `Tier`) to guard against dead-filter regression
    cand = pd.DataFrame(
        [
            {"mutant": "M180T", "pos": 180, "wt": "M", "mt": "T", "score_full": 0.85, "esm": 1.4, "tier_full": "🟢 Tier 1 (≥99th percentile)"},
            {"mutant": "R162H", "pos": 162, "wt": "R", "mt": "H", "score_full": 0.82, "esm": 1.1, "tier_full": "🟡 Tier 2 (95th–99th percentile)"},
            {"mutant": "S68A", "pos": 68, "wt": "S", "mt": "A", "score_full": 0.20, "esm": -3.0, "tier_full": "Low (< 85%)"},
        ]
    )
    coords = {
        180: np.array([0.0, 0.0, 0.0], dtype=np.float32),
        162: np.array([7.0, 0.0, 0.0], dtype=np.float32),  # 7.0 Å apart
        68: np.array([30.0, 0.0, 0.0], dtype=np.float32),
    }

    # With min_dist_filter=10.0, 7.0 Å pair MUST be flagged as Contact (< 10.0Å), and S68A MUST be excluded
    doubles = generate_combinatorial_mutants(
        single_df=cand,
        score_col="score_full",
        tier_col="tier_full",
        ca_coords=coords,
        pool_size=10,
        min_dist_filter=10.0,
        only_tolerant=True,
    )
    assert len(doubles) == 1
    assert doubles.iloc[0]["pair"] == "R162H + M180T"
    assert bool(doubles.iloc[0]["contact_risk"]) is True
    assert "< 10.0Å" in doubles.iloc[0]["status"]


def test_diversity_cap_and_large_altair_heatmap():
    df = pd.DataFrame({"pos": [1, 1, 1, 2, 2], "score": [0.9, 0.8, 0.7, 0.6, 0.5]})
    capped = apply_diversity_cap(df, max_per_pos=2, top_n=10)
    assert (capped["pos"] == 1).sum() == 2
    assert len(capped) == 4

    # TEM-1 (286 * 19 = 5,434 rows) must serialize without Altair MaxRowsError
    rows = [
        {"pos": p, "wt": TEM1_DEMO_SEQUENCE[p - 1], "mt": m, "mutant": f"{TEM1_DEMO_SEQUENCE[p - 1]}{p}{m}", "score_full": 0.5, "esm": 0.0, "rsa": 0.5, "evo": 0.0}
        for p in range(1, 287)
        for m in "ACDEFGHIKLMNPQRSTVWY"
        if m != TEM1_DEMO_SEQUENCE[p - 1]
    ]
    chart = make_interactive_heatmap(pd.DataFrame(rows), TEM1_DEMO_SEQUENCE, "score_full", "TEM-1", has_evo=True)
    spec = chart.to_dict()
    assert "layer" in spec
