"""Integration tests requiring local ProteinGym datasets and pretrained ESM-2 weights."""

import numpy as np
import pytest

from variantscout.data import STRUCT_DIR, TEM1_DEMO_MSA, load_assay, load_reference
from variantscout.esm import DEFAULT_MODEL, _MODEL_CACHE, _load_model, esm_mutation_scores
from variantscout.msa import evo_scores, frequencies, load_msa
from variantscout.structure import compute_ca_distance, compute_rsa_plddt, extract_ca_coords


@pytest.mark.integration
def test_tem1_msa_and_biological_sanity():
    if not TEM1_DEMO_MSA.is_file():
        pytest.skip("TEM-1 reference MSA not present locally")

    query, msa = load_msa(TEM1_DEMO_MSA)
    assert len(query) == 286 and msa.shape[1] == 286
    freq = frequencies(msa)
    assert freq.shape == (286, 20)
    assert np.allclose(freq.sum(axis=1), 1.0)

    # Stabilizer M180T (Ambler M182T) must far outscore catalytic knockout S68A (Ambler S70A)
    m180t = float(evo_scores(freq, [179], ["M"], ["T"])[0])
    s68a = float(evo_scores(freq, [67], ["S"], ["A"])[0])
    assert m180t > 2.0 and s68a < -2.0 and m180t > s68a

    ref = load_reference()
    df = load_assay("BLAT_ECOLX_Stiffler_2015", ref)
    s68a_score = df.loc[df["mutant"] == "S68A", "DMS_score"].iat[0]
    assert (df["DMS_score"] <= s68a_score).mean() <= 0.05


@pytest.mark.integration
def test_tem1_structure_rsa_plddt_and_geometry():
    pdb_path = STRUCT_DIR / "BLAT_ECOLX.pdb"
    if not pdb_path.is_file():
        pytest.skip("BLAT_ECOLX AlphaFold PDB not present locally")

    rsa, plddt = compute_rsa_plddt(pdb_path)
    assert len(rsa) == 286 and len(plddt) == 286
    assert plddt[68] >= 80.0 and plddt[15] < plddt[68]

    coords = extract_ca_coords(pdb_path)
    assert len(coords) == 286
    assert 3.5 <= compute_ca_distance(coords[68], coords[69]) <= 4.2
    assert compute_ca_distance(coords[68], coords[180]) > 10.0


@pytest.mark.integration
def test_esm2_35m_model_loading_and_scoring():
    tok, model, device = _load_model(DEFAULT_MODEL)
    assert tok is not None and model is not None and device in {"cpu", "cuda", "mps"}
    assert DEFAULT_MODEL in _MODEL_CACHE

    logprobs = np.zeros((5, tok.vocab_size), dtype=np.float32)
    m_id, t_id = tok.convert_tokens_to_ids(["M", "T"])
    logprobs[0, m_id] = -2.5
    logprobs[0, t_id] = -0.5
    score = esm_mutation_scores(logprobs, tok, pos=[1], wt=["M"], mt=["T"])
    assert score[0] == pytest.approx(2.0, abs=1e-5)
