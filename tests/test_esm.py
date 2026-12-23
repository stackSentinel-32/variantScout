"""Offline unit tests for ESM-2 model tags, content-addressed cache validation, and scoring."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from variantscout.esm import (
    AVAILABLE_MODELS,
    DEFAULT_MODEL,
    MAX_LEN,
    compare_to_proteingym,
    esm_mutation_scores,
    model_tag_from_name,
    score_sequence,
    sequence_sha256,
)


def test_available_models_and_collision_free_tags():
    assert set(AVAILABLE_MODELS.keys()) == {"8M", "35M", "150M", "650M", "3B"}
    assert AVAILABLE_MODELS["35M"] == DEFAULT_MODEL
    tags = {model_tag_from_name(name) for name in AVAILABLE_MODELS.values()}
    assert tags == {"8M", "35M", "150M", "650M", "3B"}
    assert model_tag_from_name("org/custom_esm_150M") == "custom_esm_150M"


def test_score_sequence_rejects_oversized_and_validates_npz_cache(tmp_path: Path, monkeypatch):
    with pytest.raises(ValueError, match="exceeds ESM-2 maximum"):
        score_sequence("A" * (MAX_LEN + 1), cache_dir=tmp_path)

    seq_a = "ACDEFGHIKL"
    seq_b = "ACDEFGHIKM"  # Same length, different residue at pos 10
    expected = np.full((len(seq_a), 33), -1.5, dtype=np.float32)

    cache_a = tmp_path / f"{sequence_sha256(seq_a)[:16]}_35M.npz"
    np.savez(cache_a, logprobs=expected, seq_sha256=np.asarray(sequence_sha256(seq_a)), model_name=np.asarray(DEFAULT_MODEL))

    # Matching sequence & model hits cache without loading torch/transformers
    loaded = score_sequence(seq_a, model_name=DEFAULT_MODEL, cache_dir=tmp_path)
    np.testing.assert_allclose(loaded, expected)

    # Corrupted/mismatched seq_sha inside the same filename must NOT be returned
    np.savez(cache_a, logprobs=expected, seq_sha256=np.asarray(sequence_sha256(seq_b)), model_name=np.asarray(DEFAULT_MODEL))
    called = []
    monkeypatch.setattr("variantscout.esm._load_model", lambda *a, **k: called.append(True) or (_ for _ in ()).throw(RuntimeError("recompute")))
    with pytest.raises(RuntimeError, match="recompute"):
        score_sequence(seq_a, model_name=DEFAULT_MODEL, cache_dir=tmp_path)
    assert called == [True]


def test_esm_mutation_scores_and_unknown_token_guard():
    tok = SimpleNamespace(
        unk_token_id=3,
        convert_tokens_to_ids=lambda xs: [{"M": 5, "T": 11}.get(x, 3) for x in xs],
    )
    logprobs = np.zeros((3, 33), dtype=np.float32)
    logprobs[0, 5] = -2.5
    logprobs[0, 11] = -0.5

    scores = esm_mutation_scores(logprobs, tok, pos=[1], wt=["M"], mt=["T"])
    assert scores[0] == pytest.approx(2.0)

    with pytest.raises(ValueError, match="unknown amino-acid"):
        esm_mutation_scores(logprobs, tok, pos=[1], wt=["M"], mt=["X"])


def test_compare_to_proteingym_one_to_one_matching(tmp_path: Path):
    ref_csv = tmp_path / "reference.csv"
    local = pd.DataFrame({"mutant": ["A1C", "A1D", "A1E"], "esm": [3.0, 1.0, 0.0], "DMS_score": [1.0, 2.0, 3.0]})
    rows = pd.DataFrame({"mutant": ["A1C", "A1D"], "ESM2_35M": [1.0, 2.0]})
    rows.to_csv(ref_csv, index=False)

    metrics = compare_to_proteingym(local, ref_csv, "ESM2_35M")
    assert metrics["matched"] == 2 and metrics["measured"] == 3
    assert metrics["local_rho"] == pytest.approx(-1.0)
    assert metrics["reference_rho"] == pytest.approx(1.0)

    pd.concat([rows, rows]).to_csv(ref_csv, index=False)
    with pytest.raises(pd.errors.MergeError):
        compare_to_proteingym(local, ref_csv, "ESM2_35M")
