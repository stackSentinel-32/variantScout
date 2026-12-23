"""AlphaFold/PDB structural validation, Tien (2013) RSA, pLDDT, and C-alpha 3D geometry."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.PDBExceptions import PDBConstructionException
from Bio.PDB.SASA import ShrakeRupley
from Bio.PDB.Structure import Structure
from Bio.SeqUtils import seq1

from .data import STRUCT_DIR

# Theoretical maximum solvent-accessible surface area (Angstrom^2) in Gly-X-Gly tripeptides
# Reference: Tien et al. (2013), PLOS ONE 8(11): e80635
MAXASA: dict[str, float] = {
    "A": 129.0,
    "R": 274.0,
    "N": 195.0,
    "D": 193.0,
    "C": 167.0,
    "Q": 225.0,
    "E": 223.0,
    "G": 104.0,
    "H": 224.0,
    "I": 197.0,
    "L": 201.0,
    "K": 236.0,
    "M": 224.0,
    "F": 240.0,
    "P": 159.0,
    "S": 155.0,
    "T": 172.0,
    "W": 285.0,
    "Y": 263.0,
    "V": 174.0,
}


def _load_pdb_structure(pdb_source: str | Path, *, permissive: bool = True) -> Structure:
    """Parse a PDB from a Path, filename, or raw PDB text, raising FileNotFoundError if absent."""
    parser = PDBParser(QUIET=True, PERMISSIVE=permissive)

    if isinstance(pdb_source, Path):
        if not pdb_source.is_file():
            raise FileNotFoundError(f"PDB file not found: {pdb_source}")
        return parser.get_structure("structure", pdb_source)

    if isinstance(pdb_source, str):
        if "\n" in pdb_source or pdb_source.lstrip().startswith(("ATOM  ", "HEADER", "MODEL ")):
            return parser.get_structure("structure", io.StringIO(pdb_source))
        candidate = Path(pdb_source)
        if not candidate.is_file():
            candidate = STRUCT_DIR / pdb_source
        if not candidate.is_file():
            raise FileNotFoundError(f"PDB file not found: {pdb_source}")
        return parser.get_structure("structure", candidate)

    raise TypeError(f"Unsupported pdb_source type: {type(pdb_source).__name__}")


def validate_structure_mapping(pdb_text: str, sequence: str) -> None:
    """Require an unambiguous single-model, single-chain 1..L sequential mapping to sequence."""
    try:
        struct = _load_pdb_structure(pdb_text, permissive=False)
        models = list(struct)
    except PDBConstructionException as exc:
        raise ValueError(f"Ambiguous or malformed PDB structure: {exc}") from exc

    if len(models) != 1 or len(list(models[0])) != 1:
        raise ValueError("Expected exactly one model and one chain in the PDB structure.")

    chain = next(models[0].get_chains())
    residues = [r for r in chain if r.id[0] == " "]
    if len(residues) != len(sequence):
        raise ValueError(
            f"Structure covers {len(residues)} residues, but submitted sequence has {len(sequence)}."
        )

    for position, (residue, expected_aa) in enumerate(zip(residues, sequence), start=1):
        if (
            residue.id != (" ", position, " ")
            or seq1(residue.resname) != expected_aa
            or residue.is_disordered() == 2
        ):
            raise ValueError(f"Ambiguous or mismatched structure mapping at position {position}.")


def compute_rsa_plddt(pdb_source: str | Path) -> tuple[dict[int, float], dict[int, float]]:
    """Compute per-residue Relative Solvent Accessibility (RSA) and AlphaFold pLDDT.

    Returns ({resid: rsa}, {resid: plddt}) keyed by 1-based residue number.
    """
    struct = _load_pdb_structure(pdb_source, permissive=True)
    model = struct[0]
    ShrakeRupley().compute(model, level="R")

    chain = next(model.get_chains())
    rsa: dict[int, float] = {}
    plddt: dict[int, float] = {}
    for residue in chain:
        if residue.id[0] != " ":
            continue
        aa = seq1(residue.resname)
        if aa not in MAXASA:
            continue
        rsa[residue.id[1]] = float(residue.sasa / MAXASA[aa])
        if "CA" in residue:
            plddt[residue.id[1]] = float(residue["CA"].get_bfactor())
    return rsa, plddt


def extract_ca_coords(pdb_source: str | Path) -> dict[int, np.ndarray]:
    """Extract 3D C-alpha coordinates ({1-based resid: float32[3]}) from a PDB."""
    struct = _load_pdb_structure(pdb_source, permissive=True)
    chain = next(struct[0].get_chains())
    ca_coords: dict[int, np.ndarray] = {}
    for residue in chain:
        if residue.id[0] == " " and "CA" in residue:
            ca_coords[residue.id[1]] = np.asarray(residue["CA"].get_coord(), dtype=np.float32)
    return ca_coords


def compute_ca_distance(coord1: np.ndarray, coord2: np.ndarray) -> float:
    """Euclidean distance between two 3D C-alpha coordinates in Angstroms."""
    return float(np.linalg.norm(coord1 - coord2))
