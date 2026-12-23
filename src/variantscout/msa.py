"""Multiple sequence alignment (MSA) parsing, evolutionary log-odds, entropy, and Neff."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

AA: str = "ACDEFGHIKLMNPQRSTVWY"
_GAP_BYTE: int = ord("-")


def _parse_fasta_lines(lines: Iterable[str]) -> tuple[str, np.ndarray]:
    """Parse individually delimited FASTA/A2M lines into (query, 2D S1 array)."""
    records: list[list[str]] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            records.append([])
        elif not records:
            raise ValueError("Alignment must start with a FASTA header ('>').")
        else:
            records[-1].append(line)

    if not records:
        raise ValueError("Alignment contains no FASTA records.")

    seqs = ["".join(rec).upper().replace(".", "-") for rec in records]
    width = len(seqs[0])
    if width == 0 or any(len(seq) != width for seq in seqs):
        raise ValueError("Each alignment record must have the same nonzero width.")

    joined = "".join(seqs)
    try:
        raw_bytes = joined.encode("ascii")
    except UnicodeEncodeError as exc:
        raise ValueError("Alignment sequences must contain ASCII characters only.") from exc

    msa = np.frombuffer(raw_bytes, dtype="S1").reshape(len(seqs), width)
    return seqs[0], msa


def parse_msa(text: str) -> tuple[str, np.ndarray]:
    """Parse FASTA/A2M alignment text into query string and 2D byte array (N, L)."""
    return _parse_fasta_lines(text.splitlines())


def load_msa(path: str | Path) -> tuple[str, np.ndarray]:
    """Stream an A2M/FASTA MSA file from disk into query string and 2D byte array (N, L)."""
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        return _parse_fasta_lines(handle)


def frequencies(msa: np.ndarray) -> np.ndarray:
    """Compute pseudocount-regularized amino-acid frequencies (L, 20), excluding gaps."""
    counts = np.stack([(msa == a.encode("ascii")).sum(axis=0) for a in AA], axis=1)
    return (counts + 0.5) / (counts.sum(axis=1, keepdims=True) + 10.0)


def evo_scores(
    freq: np.ndarray,
    cols: Sequence[int] | np.ndarray,
    wt: Sequence[str],
    mt: Sequence[str],
) -> np.ndarray:
    """Evolutionary log-odds score: ln P(mutant) - ln P(wild-type)."""
    wt_idx = [AA.index(a) for a in wt]
    mt_idx = [AA.index(a) for a in mt]
    return np.log(freq[cols, mt_idx]) - np.log(freq[cols, wt_idx])


def site_entropy(freq: np.ndarray) -> np.ndarray:
    """Per-column Shannon entropy in nats over the 20 standard amino acids."""
    return -(freq * np.log(freq)).sum(axis=1)


def _pairwise_neff_unique(
    unique_arr: np.ndarray, counts: np.ndarray, theta: float
) -> float:
    """Exact gap-aware sequence-reweighted Neff over deduplicated sequences with multiplicities."""
    u = unique_arr.shape[0]
    non_gap = unique_arr != _GAP_BYTE
    counts_f = counts.astype(np.float64)
    total_weight = 0.0

    for i in range(u):
        row = unique_arr[i]
        row_non_gap = non_gap[i]
        # Exclude double-gap (- == -) columns from identity denominator
        aligned = row_non_gap | non_gap
        denom = aligned.sum(axis=1)
        matches = ((unique_arr == row) & row_non_gap).sum(axis=1)
        # An all-gap row matches only itself; otherwise require matches / denom >= theta
        is_neighbor = np.where(denom > 0, matches >= theta * denom, np.arange(u) == i)
        cluster_size = float(counts_f[is_neighbor].sum())
        total_weight += counts_f[i] / cluster_size

    return float(total_weight)


def estimate_neff(
    msa: np.ndarray,
    theta: float = 0.8,
    max_exact: int = 1500,
    seed: int = 42,
) -> tuple[float, bool]:
    """Compute or lower-bound sequence-reweighted Neff at identity threshold theta.

    Double-gap columns ('-' vs '-') are excluded from pairwise identity so gapped sequences
    cannot artificially cluster together.

    Returns
    -------
    (neff, is_exact)
        When the number of unique sequences is <= max_exact, returns the exact reweighted Neff
        with is_exact=True. For larger MSAs, computes a reproducible lower bound from a sample
        of max_exact rows without naive N/M over-scaling, returning is_exact=False.
    """
    n_seqs, width = msa.shape
    if n_seqs <= 1 or width == 0:
        return float(n_seqs), True

    arr = np.ascontiguousarray(msa.view(np.uint8).reshape(n_seqs, width))
    if np.all(arr == arr[0]):
        return 1.0, True

    unique_arr, counts = np.unique(arr, axis=0, return_counts=True)
    if unique_arr.shape[0] <= max_exact:
        return _pairwise_neff_unique(unique_arr, counts, theta), True

    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(n_seqs, size=max_exact, replace=False)
    sample_unique, sample_counts = np.unique(arr[sample_idx], axis=0, return_counts=True)
    return _pairwise_neff_unique(sample_unique, sample_counts, theta), False


def compute_neff(msa: np.ndarray, theta: float = 0.8, max_exact: int = 1500) -> float:
    """Return sequence-reweighted Neff (exact when unique sequences <= max_exact, else lower bound)."""
    neff, _ = estimate_neff(msa, theta=theta, max_exact=max_exact)
    return neff
