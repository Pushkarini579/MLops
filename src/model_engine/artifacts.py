"""Content-addressed snapshots for trusted, locally produced model artifacts.

Hashes detect accidental replacement, not malicious pickle payloads. Only load
artifacts produced by trusted training jobs: joblib deserialization executes code.
"""

import hashlib
import io
import os
from pathlib import Path
import tempfile
from typing import Any, Optional

import joblib


class ArtifactIntegrityError(ValueError):
    """An artifact is missing, changed, or not a usable estimator."""


def read_model_artifact(
    path: str | Path, expected_sha256: Optional[str] = None
) -> tuple[Any, str, bytes]:
    """Hash and deserialize the same byte snapshot, avoiding a hash/load race."""
    path = Path(path)
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise ArtifactIntegrityError(f"Model artifact missing or unreadable at '{path}': {exc}") from exc
    digest = hashlib.sha256(payload).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ArtifactIntegrityError(f"SHA-256 mismatch for model artifact '{path}'.")
    try:
        model = joblib.load(io.BytesIO(payload))
    except Exception as exc:
        raise ArtifactIntegrityError(f"Model artifact deserialization failed at '{path}': {exc}") from exc
    if not callable(getattr(model, "predict", None)):
        raise ArtifactIntegrityError(f"Model artifact '{path}' has no callable predict method.")
    return model, digest, payload


def persist_snapshot(payload: bytes, directory: str | Path) -> tuple[Path, str]:
    """Publish a complete snapshot once; never overwrite an existing hash path.

    A hard link publishes the fsynced temporary file atomically without replacing
    a destination created by another writer. Both files are on the same filesystem.
    """
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(payload).hexdigest()
    destination = directory / f"{digest}.joblib"
    fd, name = tempfile.mkstemp(prefix=".artifact-", suffix=".tmp", dir=directory)
    temp_path = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temp_path, destination)
        except FileExistsError:
            # A matching content address may be shared; a corrupted one is never repaired silently.
            if destination.read_bytes() != payload:
                raise ArtifactIntegrityError(f"Existing content-addressed artifact is corrupted: '{destination}'.")
        return destination, digest
    finally:
        temp_path.unlink(missing_ok=True)
