"""Evaluation evidence stored inside model artifacts and copied into the registry."""

import hashlib
import json
import math

import pandas as pd


def dataframe_fingerprint(df: pd.DataFrame) -> str:
    schema = [(str(name), str(dtype)) for name, dtype in zip(df.columns, df.dtypes)]
    digest = hashlib.sha256(json.dumps(schema, separators=(",", ":")).encode())
    digest.update(pd.util.hash_pandas_object(df, index=False).values.tobytes())
    return digest.hexdigest()


def valid_metric(value):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and 0.0 <= value <= 1.0)


def model_evaluation_metadata(model):
    metadata = getattr(model, "smartretrain_evaluation_", None)
    if not isinstance(metadata, dict):
        return None
    metrics = metadata.get("metrics", {})
    if not all(valid_metric(metrics.get(name)) for name in ("f1", "precision", "recall")):
        return None
    # Metadata originates in the trusted training artifact, not an adjacent mutable sidecar.
    return json.loads(json.dumps(metadata, allow_nan=False))
