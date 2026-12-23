"""Unit tests for MSA parsing, frequencies, log-odds, and gap-aware Neff."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from variantscout.msa import compute_neff, estimate_neff, evo_scores, frequencies, parse_msa, site_entropy


def test_parse_msa_multiline_and_thread_safety():
    query, mat = parse_msa(">q\nAC\nDE\n>h1\nA.\nDE\n")
    assert query == "ACDE"
    assert mat.shape == (2, 4)
    assert mat[1, 1] == b"-"

    uploads = [">one\nACDE", ">two\nEDCA"]
    with ThreadPoolExecutor(2) as pool:
        assert [q for q, _ in pool.map(parse_msa, uploads)] == ["ACDE", "EDCA"]


def test_parse_msa_rejects_ragged_and_non_ascii():
    with pytest.raises(ValueError, match="same nonzero width"):
        parse_msa(">one\nAAA\n>two\nA")
    with pytest.raises(ValueError, match="FASTA header"):
        parse_msa("ACDE\n")
    with pytest.raises(ValueError, match="ASCII"):
        parse_msa(">q\nACDÉ\n>h\nACDÉ\n")


def test_frequencies_evo_and_entropy():
    _, msa = parse_msa(">q\nAA\n>h1\nAA\n>h2\nAC\n")
    freq = frequencies(msa)
    assert freq.shape == (2, 20)
    assert np.allclose(freq.sum(axis=1), 1.0)
    # Position 0 is purely A -> A->C should be negative; position 1 has A and C
    scores = evo_scores(freq, [0, 1], ["A", "A"], ["C", "C"])
    assert scores[0] < scores[1]
    ent = site_entropy(freq)
    assert ent[0] < ent[1]


def test_neff_reweighting_gap_awareness_and_large_identical():
    # 2 identical + 1 distinct -> exact Neff = 2.0
    seqs = np.array([list("ACDEF"), list("ACDEF"), list("VWYYY")], dtype="S1")
    neff, exact = estimate_neff(seqs, theta=0.8)
    assert exact is True
    assert np.isclose(neff, 2.0)

    # Gap-gap (- == -) must NOT count as sequence identity
    gapped = np.array([list("A----"), list("C----")], dtype="S1")
    assert np.isclose(compute_neff(gapped, theta=0.8), 2.0)

    # 3,000 identical sequences -> exact Neff = 1.0 (not overestimated!)
    _, identical = parse_msa(">one\nACDE\n" * 3000)
    neff_id, exact_id = estimate_neff(identical, theta=0.8)
    assert exact_id is True
    assert np.isclose(neff_id, 1.0)

    # > max_exact distinct rows returns a valid lower bound with exact=False
    rng = np.random.default_rng(0)
    aa_bytes = np.array(list("ACDEFGHIKLMNPQRSTVWY"), dtype="S1")
    large = aa_bytes[rng.integers(0, 20, size=(200, 12))]
    neff_lb, is_exact = estimate_neff(large, theta=0.8, max_exact=50)
    assert is_exact is False
    assert 1.0 <= neff_lb <= 50.0
