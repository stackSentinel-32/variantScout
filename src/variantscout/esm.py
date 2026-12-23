"""ESM-2 masked-marginal scoring with lazy ML imports, GPU/CPU auto-select, and SHA-256 caching."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .cache_io import atomic_output
from .data import ESM_CACHE_DIR

AVAILABLE_MODELS: dict[str, str] = {
    "8M": "facebook/esm2_t6_8M_UR50D",
    "35M": "facebook/esm2_t12_35M_UR50D",
    "150M": "facebook/esm2_t30_150M_UR50D",
    "650M": "facebook/esm2_t33_650M_UR50D",
    "3B": "facebook/esm2_t36_3B_UR50D",
}
DEFAULT_MODEL: str = AVAILABLE_MODELS["35M"]
MAX_LEN: int = 1022

_MODEL_CACHE: dict[str, tuple[Any, Any, str]] = {}


def model_tag_from_name(model_name: str) -> str:
    """Return a canonical, collision-free short tag for an ESM-2 checkpoint identifier."""
    for tag, full_name in AVAILABLE_MODELS.items():
        if model_name == full_name or model_name.upper() == tag:
            return tag
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name.strip().split("/")[-1])
    if not sanitized:
        raise ValueError(f"Invalid ESM-2 model identifier: {model_name!r}")
    return sanitized


def sequence_sha256(seq: str) -> str:
    """Compute SHA-256 hex digest of a normalized amino-acid sequence."""
    return hashlib.sha256(seq.encode("ascii")).hexdigest()


def _select_device() -> str:
    """Pick the fastest available PyTorch compute device."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load_model(model_name: str = DEFAULT_MODEL) -> tuple[Any, Any, str]:
    """Lazily load and cache (tokenizer, model, device) so offline imports stay instant."""
    if model_name not in _MODEL_CACHE:
        from transformers import AutoTokenizer, EsmForMaskedLM

        device = _select_device()
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = EsmForMaskedLM.from_pretrained(model_name).eval().to(device)
        _MODEL_CACHE[model_name] = (tokenizer, model, device)
    return _MODEL_CACHE[model_name]


def _read_verified_cache(
    cache_path: Path, expected_seq_sha: str, expected_model: str, seq_len: int
) -> np.ndarray | None:
    """Load an .npz cache entry only if sequence hash, model name, and dimensions match."""
    if not cache_path.is_file():
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as payload:
            if (
                str(payload["seq_sha256"].item()) != expected_seq_sha
                or str(payload["model_name"].item()) != expected_model
            ):
                return None
            logprobs = np.asarray(payload["logprobs"], dtype=np.float32)
            if logprobs.ndim != 2 or logprobs.shape[0] != seq_len:
                return None
            return logprobs
    except (OSError, KeyError, ValueError):
        return None


def score_sequence(
    seq: str,
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 32,
    cache_dir: Path | None = None,
    force_recompute: bool = False,
) -> np.ndarray:
    """Compute or load (L, vocab) masked-marginal log-probability matrix for a protein sequence.

    Cache entries are content-addressed by sequence SHA-256 and model tag inside an atomic .npz
    file, preventing stale-cache hits for mutated same-length sequences or different model scales.
    """
    if len(seq) > MAX_LEN:
        raise ValueError(f"Sequence length ({len(seq)}) exceeds ESM-2 maximum of {MAX_LEN}.")

    target_dir = Path(cache_dir) if cache_dir is not None else ESM_CACHE_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    seq_sha = sequence_sha256(seq)
    tag = model_tag_from_name(model_name)
    cache_path = target_dir / f"{seq_sha[:16]}_{tag}.npz"

    if not force_recompute:
        cached = _read_verified_cache(cache_path, seq_sha, model_name, len(seq))
        if cached is not None:
            return cached

    import torch

    tok, model, device = _load_model(model_name)
    ids = tok(seq, return_tensors="pt")["input_ids"].to(device)  # [1, L + 2]
    seq_len = len(seq)
    vocab_size = int(getattr(model.config, "vocab_size", tok.vocab_size))
    logprobs = np.zeros((seq_len, vocab_size), dtype=np.float32)

    effective_batch = min(batch_size, 8) if tag in {"650M", "3B"} and device == "cpu" else batch_size

    for start in range(0, seq_len, effective_batch):
        end = min(start + effective_batch, seq_len)
        batch = ids.repeat(end - start, 1)
        for row_idx, pos in enumerate(range(start, end)):
            batch[row_idx, pos + 1] = tok.mask_token_id  # +1 skips <cls>

        with torch.no_grad():
            logits = model(batch).logits  # [batch, L + 2, vocab]

        for row_idx, pos in enumerate(range(start, end)):
            logprobs[pos] = torch.log_softmax(logits[row_idx, pos + 1], dim=-1).cpu().numpy()

    with atomic_output(cache_path) as pending:
        np.savez(
            pending,
            logprobs=logprobs,
            seq_sha256=np.asarray(seq_sha),
            model_name=np.asarray(model_name),
        )
    return logprobs


def esm_mutation_scores(
    logprobs: np.ndarray,
    tok: Any,
    pos: Sequence[int] | np.ndarray,
    wt: Sequence[str] | np.ndarray,
    mt: Sequence[str] | np.ndarray,
) -> np.ndarray:
    """Compute masked-marginal log-odds ln P(mt) - ln P(wt) for 1-based mutation positions."""
    wt_list = list(wt)
    mt_list = list(mt)
    wt_ids = tok.convert_tokens_to_ids(wt_list)
    mt_ids = tok.convert_tokens_to_ids(mt_list)
    unk_id = getattr(tok, "unk_token_id", None)
    if any(i is None or (unk_id is not None and i == unk_id) for i in (*wt_ids, *mt_ids)):
        raise ValueError("Encountered unknown amino-acid token when indexing ESM-2 logprobs.")

    cols = np.asarray(pos, dtype=int) - 1
    if cols.size and (cols.min() < 0 or cols.max() >= logprobs.shape[0]):
        raise ValueError("Mutation positions fall outside log-probability matrix bounds.")
    return logprobs[cols, mt_ids] - logprobs[cols, wt_ids]


def compare_to_proteingym(
    df: pd.DataFrame, zero_shot_csv: Path, reference_column: str
) -> dict[str, float | int]:
    """Compare local ESM-2 scores against a ProteinGym zero-shot reference on matched singles."""
    from scipy.stats import spearmanr

    ref = pd.read_csv(zero_shot_csv, usecols=["mutant", reference_column]).rename(
        columns={reference_column: "reference_score"}
    )
    singles = df.loc[~df["mutant"].str.contains(":", regex=False), ["mutant", "esm", "DMS_score"]]
    ref = ref.loc[~ref["mutant"].str.contains(":", regex=False)]
    matched = singles.merge(ref, on="mutant", validate="one_to_one")
    matched = matched.replace([np.inf, -np.inf], np.nan).dropna()
    return {
        "measured": len(singles),
        "reference": len(ref),
        "matched": len(matched),
        "local_rho": float(spearmanr(matched["esm"], matched["DMS_score"]).statistic),
        "reference_rho": float(spearmanr(matched["reference_score"], matched["DMS_score"]).statistic),
    }
