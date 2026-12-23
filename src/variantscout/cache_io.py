"""Atomic file publishing, SHA-256 digests, and isolated benchmark run manifests."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Iterator, Sequence
from uuid import uuid4

import pandas as pd

from .data import DMS_DIR, MSA_DIR, RAW_DIR, RESULTS_DIR, STRUCT_DIR

TRACKED_PACKAGES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "lightgbm",
    "biopython",
    "torch",
    "transformers",
)


@contextmanager
def atomic_output(destination: Path) -> Iterator[Path]:
    """Publish a finished file in a single atomic rename, preserving any prior entry on failure."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=destination.parent, suffix=destination.suffix, delete=False
    ) as temp:
        pending = Path(temp.name)
    try:
        yield pending
        pending.replace(destination)
    finally:
        pending.unlink(missing_ok=True)


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using streaming I/O."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical_json_sha256(value: Any) -> str:
    """Compute deterministic SHA-256 hex digest of a JSON-serializable object."""
    payload = json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def installed_package_versions(names: Sequence[str] = TRACKED_PACKAGES) -> dict[str, str]:
    """Return installed versions for provenance logging."""
    versions: dict[str, str] = {}
    for pkg in names:
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


@contextmanager
def benchmark_run(
    name: str,
    ref: pd.DataFrame,
    cohort: Sequence[str],
    output_root: Path | None = None,
) -> Iterator[Path]:
    """Create an isolated benchmark output directory with preflight validation and SHA-256 manifest."""
    root = Path(output_root or (RESULTS_DIR / "runs")) / f"{name}-{uuid4().hex[:12]}"
    (root / "tables").mkdir(parents=True, exist_ok=True)
    (root / "figures").mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "pipeline": name,
        "status": "incomplete",
        "cohort": list(cohort),
        "missing": [],
        "packages": installed_package_versions(),
        "source_sha256": {
            mod.name: file_sha256(mod)
            for mod in sorted(Path(__file__).parent.glob("*.py"))
        },
        "input_sha256": {},
    }
    manifest_path = root / "manifest.json"

    def record() -> None:
        with atomic_output(manifest_path) as pending:
            pending.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    record()
    try:
        files: set[Path] = {RAW_DIR / "DMS_substitutions.csv"}
        for assay in cohort:
            if assay not in ref.index:
                manifest["missing"].append(assay)
                continue
            row = ref.loc[assay]
            files.update(
                [
                    MSA_DIR / row.MSA_filename,
                    DMS_DIR / row.DMS_filename,
                    STRUCT_DIR / row.pdb_file,
                ]
            )
        for source in sorted(files):
            if source.is_file():
                rel = source.relative_to(RAW_DIR).as_posix()
                manifest["input_sha256"][rel] = file_sha256(source)
            else:
                manifest["missing"].append(str(source))
        if manifest["missing"]:
            raise ValueError("Incomplete benchmark cohort: " + ", ".join(manifest["missing"]))
        record()
        yield root
    except BaseException as exc:
        manifest["error"] = str(exc)
        record()
        raise

    manifest["status"] = "complete"
    record()
