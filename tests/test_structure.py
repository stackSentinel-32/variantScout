"""Unit tests for PDB structure validation, RSA/pLDDT extraction, and C-alpha geometry."""

from pathlib import Path

import pytest

from variantscout.structure import (
    compute_ca_distance,
    compute_rsa_plddt,
    extract_ca_coords,
    validate_structure_mapping,
)

SINGLE_RES_PDB = (
    "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 92.50           N\n"
    "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 92.50           C\n"
    "ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 92.50           C\n"
)

TWO_RES_PDB = SINGLE_RES_PDB + (
    "ATOM      4  N   CYS A   2       3.300   1.600   0.000  1.00 64.00           N\n"
    "ATOM      5  CA  CYS A   2       4.458   4.000   0.000  1.00 64.00           C\n"
)


def test_validate_structure_mapping_strict_checks():
    validate_structure_mapping(SINGLE_RES_PDB, "A")
    with pytest.raises(ValueError, match="covers 1 residues"):
        validate_structure_mapping(SINGLE_RES_PDB, "AC")
    with pytest.raises(ValueError, match="mismatched"):
        validate_structure_mapping(SINGLE_RES_PDB, "C")
    with pytest.raises(ValueError, match="one chain"):
        validate_structure_mapping(SINGLE_RES_PDB + SINGLE_RES_PDB.replace("ALA A", "ALA B"), "A")


def test_missing_path_raises_file_not_found(tmp_path: Path):
    missing = tmp_path / "does_not_exist.pdb"
    with pytest.raises(FileNotFoundError):
        compute_rsa_plddt(missing)
    with pytest.raises(FileNotFoundError):
        extract_ca_coords(missing)
    with pytest.raises(FileNotFoundError):
        compute_rsa_plddt("definitely_nonexistent_protein.pdb")


def test_rsa_plddt_and_ca_distance_on_synthetic_pdb():
    rsa, plddt = compute_rsa_plddt(TWO_RES_PDB)
    assert set(rsa.keys()) == {1, 2}
    assert rsa[1] > 0.0 and rsa[2] > 0.0
    assert plddt[1] == pytest.approx(92.5)
    assert plddt[2] == pytest.approx(64.0)

    coords = extract_ca_coords(TWO_RES_PDB)
    assert set(coords.keys()) == {1, 2}
    dist = compute_ca_distance(coords[1], coords[2])
    assert dist == pytest.approx(5.0, abs=1e-4)
