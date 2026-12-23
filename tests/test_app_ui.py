"""Streamlit UI regression tests and 3Dmol rendering verification."""

from unittest.mock import Mock

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app import app
from app.components.viewer_3d import render_3d_structure
from variantscout.data import TEM1_DEMO_SEQUENCE
from variantscout.scoring import FEATURES_FALLBACK, FEATURES_FULL, LinearRankModel

SYNTHETIC_PDB = (
    "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 95.00           C\n"
    "ATOM      2  CA  CYS A   2       4.800   2.000   3.000  1.00 75.00           C\n"
    "ATOM      3  CA  ASP A   3       8.600   2.000   3.000  1.00 55.00           C\n"
    "ATOM      4  CA  GLU A   4      12.400   2.000   3.000  1.00 40.00           C\n"
)


def test_app_entrypoint_from_file_runs_without_import_shadowing():
    """Verify running app/app.py directly (as `streamlit run app/app.py` does) loads cleanly."""
    ui = AppTest.from_file(str(app.ROOT / "app" / "app.py"), default_timeout=30).run()
    assert not ui.exception
    assert any("VariantScout" in t.value for t in ui.title)


def test_3d_viewer_preserves_sidechains_across_color_modes():
    html_plddt = render_3d_structure(
        pdb_text=SYNTHETIC_PDB,
        top_positions=[1],
        catalytic_positions=[3],
        custom_positions=[2],
        color_mode="AlphaFold pLDDT Confidence",
        rep_style="Cartoon + Sidechains",
        plddt_dict={1: 95.0, 2: 75.0, 3: 55.0, 4: 40.0},
    )
    assert "3dmolviewer_" in html_plddt
    assert "#0053D6" in html_plddt and "#FF7D45" in html_plddt
    assert "#EC4899" in html_plddt and "#FACC15" in html_plddt and "#06B6D4" in html_plddt
    # Per-residue style calls in Cartoon + Sidechains mode MUST keep stick style
    set_style_lines = [line for line in html_plddt.splitlines() if "setStyle(" in line and '"resi": 1' in line]
    assert set_style_lines and '"stick"' in set_style_lines[0]


@pytest.mark.parametrize("structure,message", [(None, "Structure unavailable"), (SYNTHETIC_PDB, "covers 4 residues")])
def test_structure_errors_reach_ui(monkeypatch, structure, message):
    monkeypatch.setattr(app, "resolve_uniprot_id", lambda name: (name, name))
    monkeypatch.setattr(app, "fetch_alphafold_pdb", lambda name: structure)
    ui = AppTest.from_string("from app.app import main\nmain()", default_timeout=30).run()
    ui.text_area[0].set_value("ACDEFGHIKL")
    ui.text_input[0].set_value("TOY")
    next(b for b in ui.button if b.label == "Score mutations").click().run()
    assert not ui.exception
    assert any(message in e.value for e in ui.error)


@pytest.mark.parametrize("full", [False, True])
def test_completed_submission_survives_reruns_and_empty_filters(monkeypatch, full):
    def fake_score(**kwargs):
        name = kwargs["uniprot_id"]
        rows = pd.DataFrame(
            {
                "mutant": ["A1C", "A1D"],
                "pos": [1, 1],
                "wt": ["A", "A"],
                "mt": ["C", "D"],
                "plddt": [50.0, 50.0],
                "low_plddt": ["⚠️ < 70", "⚠️ < 70"],
                "rank_shift": [0, 0],
            }
        )
        for col in FEATURES_FULL:
            rows[col] = [0.2, 0.8]
        for mode in ("fallback", "full"):
            rows[f"score_{mode}"] = [0.1, 0.2]
            rows[f"tier_{mode}"] = ["Low (< 85%)", "🟢 Tier 1 (≥99th percentile)"]
            rows[f"rank_{mode}"] = [2, 1]
        return {
            "seq": kwargs["fasta_text"],
            "clean_id": name,
            "entry_name": name,
            "primary_acc": name,
            "label": name,
            "model_tag": "35M",
            "pdb_text": SYNTHETIC_PDB,
            "rsa_dict": {1: 0.2},
            "plddt_dict": {1: 50.0},
            "ca_coords": {},
            "low_plddt_positions": {1},
            "neff_L": 12.5 if full else None,
            "neff_is_exact": True,
            "msa_seq_count": 50 if full else 0,
            "has_full": full,
            "df": rows,
            "ridge_full": LinearRankModel("full", tuple(FEATURES_FULL), (0.1,) * 5, 0.1),
            "ridge_fallback": LinearRankModel("fb", tuple(FEATURES_FALLBACK), (0.1,) * 3, 0.1),
            "feat_full": rows[FEATURES_FULL] if full else None,
            "feat_fallback": rows[FEATURES_FALLBACK],
        }

    scorer = Mock(side_effect=fake_score)
    monkeypatch.setattr(app, "score_submission", scorer)
    ui = AppTest.from_string("from app.app import main\nmain()", default_timeout=30).run()
    ui.text_area[0].set_value("ACDEFGHIKL")
    ui.text_input[0].set_value("FIRST")

    next(b for b in ui.button if b.label == "Score mutations").click().run()
    assert not ui.exception
    assert any("No eligible" in m.value for m in ui.info)

    next(c for c in ui.checkbox if "Exclude disordered" in c.label).uncheck().run()
    assert not ui.exception
    ui.selectbox(key="viewer_color_mode").select("AlphaFold pLDDT Confidence").run()
    assert not ui.exception and scorer.call_count == 1

    ui.text_input(key="uniprot_id_val").set_value("SECOND").run()
    assert any("last completed" in m.value for m in ui.info)
    assert any("FIRST" in c.value for c in ui.caption)

    next(b for b in ui.button if b.label == "Score mutations").click().run()
    assert not ui.exception and scorer.call_count == 2
    assert any("SECOND" in c.value for c in ui.caption)


@pytest.mark.parametrize("button_label,expected_id", [("Clear", ""), ("Load TEM-1 Demo", "P62593")])
def test_sidebar_reset_discards_uploaded_files(button_label, expected_id):
    ui = AppTest.from_string("from app.app import main\nmain()", default_timeout=30).run()
    ui.text_area[0].set_value("ACDEFGHIKL")
    ui.text_input[0].set_value("CUSTOM")
    msa_uploader = next(u for u in ui.file_uploader if "MSA" in u.label)
    msa_uploader.upload("example.fa", b">q\nACDEFGHIKL\n").run()
    assert next(u for u in ui.file_uploader if "MSA" in u.label).value is not None

    next(b for b in ui.button if button_label in b.label).click().run()
    assert not ui.exception
    assert next(u for u in ui.file_uploader if "MSA" in u.label).value is None
    assert ui.text_input[0].value == expected_id
    assert ui.text_area[0].value == (TEM1_DEMO_SEQUENCE if expected_id else "")
