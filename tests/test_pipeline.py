"""Unit tests for LOO protein holdout, bootstrap CIs, atomic I/O, and multi-assay cache isolation."""

import json
from pathlib import Path

import pandas as pd
import pytest

from variantscout import cache_io, pipeline
from variantscout.scoring import FEATURES_FULL


def test_group_holdout_and_protein_bootstrap_intervals():
    rows = pd.DataFrame({"assay": ["a", "b", "c"], "uniprot": ["p", "p", "q"], "y": [0.0, 0.0, 1.0]})
    for col in FEATURES_FULL:
        rows[col] = rows["y"]

    class SplitCheck:
        def fit(self, X, y):
            self.seen = set(y)

        def predict(self, X):
            assert self.seen.isdisjoint(X[:, 0])
            return X[:, 0]

    out = pipeline.run_loo(rows, FEATURES_FULL, SplitCheck)
    assert out["pred"].tolist() == [0.0, 0.0, 1.0]

    stats = rows.assign(
        model="test",
        spearman=rows["y"],
        ndcg10=rows["y"],
        p10_bin=rows["y"],
        rand_bin=0.0,
        p10_top=rows["y"],
        rand_top=0.0,
    )
    intervals = pipeline.protein_intervals(stats)
    assert intervals["proteins"].eq(2).all()
    assert intervals.loc[intervals["metric"] == "spearman", "mean"].iat[0] == pytest.approx(0.5)


def test_tied_cutoff_and_fewer_than_ten_precision():
    data = pd.DataFrame({"pred": [0, 1, 2], "DMS_score": [0.0, 2.0, 2.0], "DMS_score_bin": [0, 1, 0]})
    assert pipeline.precision_at_k(data, "pred") == pytest.approx((1 / 3, 2 / 3))
    assert pipeline.random_precision(data) == pytest.approx((1 / 3, 2 / 3))


def test_atomic_output_preserves_prior_on_crash(tmp_path: Path):
    target = tmp_path / "entry.parquet"
    target.write_bytes(b"original")
    with pytest.raises(RuntimeError):
        with cache_io.atomic_output(target) as pending:
            pending.write_bytes(b"corrupted")
            raise RuntimeError("interrupted")
    assert list(tmp_path.iterdir()) == [target]
    assert target.read_bytes() == b"original"

    with cache_io.atomic_output(target) as pending:
        pending.write_bytes(b"updated")
    assert target.read_bytes() == b"updated"


def test_benchmark_run_isolates_failures_and_incomplete_cohorts(tmp_path: Path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    for attr in ("RAW_DIR", "DMS_DIR", "MSA_DIR", "STRUCT_DIR"):
        monkeypatch.setattr(cache_io, attr, raw)
    for name in ("DMS_substitutions.csv", "alignment", "assay", "structure"):
        (raw / name).write_text("fixture", encoding="utf-8")

    ref = pd.DataFrame(
        {"MSA_filename": ["alignment"], "DMS_filename": ["assay"], "pdb_file": ["structure"]},
        index=["toy"],
    )
    with pytest.raises(RuntimeError):
        with cache_io.benchmark_run("toy", ref, ["toy"], tmp_path / "runs") as run_dir:
            (run_dir / "tables" / "partial.csv").write_text("x", encoding="utf-8")
            raise RuntimeError("boom")

    (raw / "alignment").unlink()
    with pytest.raises(ValueError, match="Incomplete benchmark cohort"):
        with cache_io.benchmark_run("toy", ref, ["toy"], tmp_path / "runs"):
            pytest.fail("Should not enter incomplete cohort run")

    manifests = list((tmp_path / "runs").glob("*/manifest.json"))
    assert len(manifests) == 2
    assert all(json.loads(p.read_text(encoding="utf-8"))["status"] == "incomplete" for p in manifests)


def test_multi_assay_cache_keyed_by_dms_id(tmp_path: Path, monkeypatch):
    # Two different assays sharing the SAME UniProt_ID must cache separately without collision
    ref = pd.DataFrame(
        {
            "UniProt_ID": ["SAME_PROT", "SAME_PROT"],
            "MSA_filename": ["a.a2m", "a.a2m"],
            "MSA_Neff_L": [50.0, 50.0],
            "coarse_selection_type": ["Activity", "Stability"],
        },
        index=["ASSAY_ONE", "ASSAY_TWO"],
    )
    df1 = pd.DataFrame(
        {
            "mutant": ["A1C", "A1D"],
            "DMS_score": [1.0, 2.0],
            "DMS_score_bin": [0, 1],
            "evo": [0.1, 0.2],
            "entropy": [1.0, 1.0],
            "blosum": [0.0, 1.0],
            "rsa": [0.3, 0.5],
            "plddt": [90.0, 90.0],
            "esm": [0.2, 0.4],
        }
    )
    df2 = df1.iloc[[0]].copy()
    df1.to_parquet(tmp_path / "ASSAY_ONE.parquet", index=False)
    df2.to_parquet(tmp_path / "ASSAY_TWO.parquet", index=False)

    monkeypatch.setattr(pipeline, "load_assay", lambda dms_id, r: (df1 if dms_id == "ASSAY_ONE" else df2)[["mutant", "DMS_score", "DMS_score_bin"]].copy())

    out1, _ = pipeline.score_assay("ASSAY_ONE", ref, cache_dir=tmp_path)
    out2, _ = pipeline.score_assay("ASSAY_TWO", ref, cache_dir=tmp_path)
    assert len(out1) == 2 and len(out2) == 1


def test_gfp_report_verification_detects_tampering(tmp_path: Path):
    path = tmp_path / "gfp_report.json"
    manifest = {"schema": 2, "inputs": {"a.csv": "hash1"}}
    result = {"measured": 100, "picks": 20}
    record = {"manifest": manifest, "result": result, "result_sha256": cache_io.canonical_json_sha256(result)}
    path.write_text(json.dumps(record), encoding="utf-8")

    assert pipeline.verify_gfp_report(path, manifest) == result
    assert pipeline.verify_gfp_report(path, {"schema": 3, "inputs": {"a.csv": "hash1"}}) is None
    path.write_text(json.dumps({**record, "result": {"measured": 99}}), encoding="utf-8")
    assert pipeline.verify_gfp_report(path, manifest) is None
