"""SmartRetrain Model Engine: Baseline Model Trainer (Iteration 1 - Person A).

Trains, evaluates, and persists the baseline Random Forest stockout classifier:
- Strict chronological data splitting with zero temporal leakage.
- Input validation via src.data_engine.validator.
- Empirical execution profiling (wall-clock time and RSS RAM) via src.cost_engine.profiler.
- Supervised metrics evaluation (F1, Precision, Recall) on held-out chronological split.
- Deterministic model fitting under fixed random_state.
- Joblib serialization for model persistence.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import sklearn
import os
import tempfile
from functools import wraps
from threadpoolctl import threadpool_limits
from pathlib import Path
from typing import Any, Optional, Sequence
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score

from src.model_engine.metadata import dataframe_fingerprint
from src.cost_engine.profiler import ProfileResult, profile_execution
from src.data_engine.validator import (
    DEFAULT_DATE_COLUMN,
    DEFAULT_FEATURE_COLUMNS,
    DEFAULT_TARGET_COLUMN,
    DataQualityError,
    SchemaValidationError,
    validate_dataset,
)

from src.model_engine.limits import (
    TRAINING_LIMITS, TrainingResourceError,
    validate_training_budget, training_slot,
)

DEFAULT_MODEL_PATH: str = "models_store/model_v1.joblib"
DEFAULT_CHAMPION_MODEL_PATH: str = DEFAULT_MODEL_PATH
DEFAULT_CANDIDATE_MODEL_PATH: str = "models_store/model_candidate.joblib"


class ModelEngineError(Exception):
    """Base exception for model engine errors."""
    pass


class DataSplitError(ModelEngineError, ValueError):
    """Raised when data cannot be chronologically split according to contract."""
    pass


class ModelTrainingError(ModelEngineError, RuntimeError):
    """Raised when model training encounters degenerate partitions or invalid classes."""
    pass


class CandidateTrainingError(ModelEngineError, ValueError):
    """Raised when candidate training violates safety constraints or conflicts with champion."""
    pass


@dataclass(frozen=True)
class TrainResult:
    """Immutable result contract containing model artifacts, metrics, and profiling telemetry.

    Attributes:
        model: Fitted estimator instance (e.g. RandomForestClassifier).
        model_path: File system path where the model was serialized.
        metrics: Dictionary containing 'f1', 'precision', and 'recall'.
        profile: ProfileResult capturing runtime duration and peak RAM telemetry.
        feature_names: List of feature column names used for training.
        target_column: Target column name.
        train_dates: Tuple of (min_train_date, max_train_date).
        val_dates: Tuple of (min_val_date, max_val_date).
        train_row_count: Number of rows in training partition.
        val_row_count: Number of rows in validation partition.
        train_class_balance: Distribution of target classes in training set.
        val_class_balance: Distribution of target classes in validation set.
    """
    model: Any
    model_path: str
    metrics: dict[str, float]
    profile: ProfileResult
    feature_names: list[str]
    target_column: str
    train_dates: tuple[str, str]
    val_dates: tuple[str, str]
    train_row_count: int
    val_row_count: int
    train_class_balance: dict[int, int]
    val_class_balance: dict[int, int]
    evaluation_metadata: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        """Return pure JSON-compatible dictionary of metrics, telemetry, and metadata.

        Strictly excludes the in-memory fitted model estimator to guarantee JSON serializability.
        """
        return {
            "model_path": self.model_path,
            "evaluation_metadata": self.evaluation_metadata,
            "metrics": {k: float(v) for k, v in self.metrics.items()},
            "profile": self.profile.to_dict(),
            "feature_names": list(self.feature_names),
            "target_column": self.target_column,
            "train_dates": list(self.train_dates),
            "val_dates": list(self.val_dates),
            "train_row_count": int(self.train_row_count),
            "val_row_count": int(self.val_row_count),
            "train_class_balance": {str(k): int(v) for k, v in self.train_class_balance.items()},
            "val_class_balance": {str(k): int(v) for k, v in self.val_class_balance.items()},
        }


def split_temporal_data(
    df: pd.DataFrame,
    val_ratio: float = 0.33,
    date_col: str = DEFAULT_DATE_COLUMN,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronologically split a DataFrame into training and validation sets.

    Guarantees:
    - Deterministic partitioning by sorted unique dates.
    - Strict chronological boundary: max(train_date) < min(val_date).
    - Both partitions are guaranteed to be non-empty.
    - Zero data leakage from validation window into training window.

    Args:
        df: Input DataFrame containing date_col.
        val_ratio: Fraction of chronological dates reserved for validation (0.0 < val_ratio < 1.0).
        date_col: Column name representing the chronological date (e.g., 'dt').

    Returns:
        Tuple of (train_df, val_df).

    Raises:
        ValueError: If val_ratio is not a numeric float strictly between 0.0 and 1.0.
        DataSplitError: If input is not a DataFrame, is empty, lacks date_col,
            has fewer than 2 distinct dates, or produces an empty partition.
    """
    if not isinstance(val_ratio, (int, float)) or isinstance(val_ratio, bool):
        raise ValueError(
            f"val_ratio must be a numeric float, got {type(val_ratio).__name__}."
        )

    if val_ratio <= 0.0 or val_ratio >= 1.0:
        raise ValueError(
            f"val_ratio must be strictly between 0.0 and 1.0, got {val_ratio}."
        )

    if not isinstance(df, pd.DataFrame):
        raise DataSplitError(
            f"Input must be a pandas DataFrame, got {type(df).__name__}."
        )

    if df.empty:
        raise DataSplitError("Cannot split an empty DataFrame.")

    if date_col not in df.columns:
        raise DataSplitError(
            f"Date column '{date_col}' not found in DataFrame columns."
        )

    unique_dates = sorted(df[date_col].dropna().unique())
    if len(unique_dates) < 2:
        raise DataSplitError(
            f"Chronological splitting requires at least 2 distinct dates, found {len(unique_dates)}."
        )

    # Compute number of dates allocated to training
    train_date_count = int(round(len(unique_dates) * (1.0 - val_ratio)))

    # Ensure neither partition is empty
    if train_date_count < 1 or train_date_count >= len(unique_dates):
        raise DataSplitError(
            f"Splitting with val_ratio={val_ratio} on {len(unique_dates)} unique dates "
            f"produces an empty partition (train_date_count={train_date_count}). "
            f"Both training and validation partitions must contain at least 1 date."
        )

    train_dates = set(unique_dates[:train_date_count])
    val_dates = set(unique_dates[train_date_count:])

    train_df = df[df[date_col].isin(train_dates)].copy().reset_index(drop=True)
    val_df = df[df[date_col].isin(val_dates)].copy().reset_index(drop=True)

    if train_df.empty or val_df.empty:
        raise DataSplitError(
            "Splitting resulted in an empty training or validation partition."
        )

    return train_df, val_df


def evaluate_model(
    model: Any,
    X_val: pd.DataFrame | np.ndarray,
    y_val: pd.Series | np.ndarray,
    pos_label: int = 1,
) -> dict[str, float]:
    """Calculate supervised classification metrics on validation data.

    Computes F1 score, Precision, and Recall for the positive class (stockout).
    Uses zero_division=0.0 to gracefully handle cases with zero predicted positive instances.

    Args:
        model: Trained classifier with a .predict() method.
        X_val: Validation feature matrix.
        y_val: Ground-truth validation target labels.
        pos_label: Positive class label (default 1 for stockout).

    Returns:
        Dictionary with keys: 'f1', 'precision', 'recall' (rounded to 4 decimal places).
    """
    y_pred = model.predict(X_val)
    f1 = float(f1_score(y_val, y_pred, pos_label=pos_label, zero_division=0.0))
    precision = float(precision_score(y_val, y_pred, pos_label=pos_label, zero_division=0.0))
    recall = float(recall_score(y_val, y_pred, pos_label=pos_label, zero_division=0.0))

    return {
        "f1": round(f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
    }


def load_trained_model(model_path: str | Path) -> Any:
    """Load a serialized model artifact from disk via joblib.

    Args:
        model_path: Path to serialized .joblib file.

    Returns:
        Deserialized estimator instance.

    Raises:
        FileNotFoundError: If the model file does not exist.
        ModelEngineError: If the loaded object is not a valid classifier.
    """
    path_obj = Path(model_path)
    if not path_obj.is_file():
        raise FileNotFoundError(f"Model artifact not found at: {path_obj.resolve()}")

    model = joblib.load(str(path_obj))
    if not hasattr(model, "predict"):
        raise ModelEngineError(
            f"Loaded object from {path_obj} is not a valid model (missing 'predict' method)."
        )

    return model


def _bounded_training(method):
    @wraps(method)
    def wrapped(*args, **kwargs):
        try:
            with training_slot():
                return method(*args, **kwargs)
        except TrainingResourceError as exc:
            raise ModelTrainingError(str(exc)) from exc
    return wrapped


def _atomic_dump_model(model, path):
    """Never expose partial baseline or candidate bytes, including failed dumps."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            joblib.dump(model, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@_bounded_training
def _fit_evaluate_and_persist(
    df: pd.DataFrame,
    output_path_obj: Path,
    feature_columns: Optional[Sequence[str]] = None,
    target_column: str = DEFAULT_TARGET_COLUMN,
    date_column: str = DEFAULT_DATE_COLUMN,
    val_ratio: float = 0.33,
    random_state: int = 42,
    n_estimators: int = 100,
    n_jobs: Optional[int] = -1,
    validate_input: bool = True,
) -> TrainResult:
    """Internal orchestration helper for model fitting, profiling, evaluation, and serialization."""
    # Admit bounded data/estimator work before expensive validation or fitting.
    features = list(feature_columns) if feature_columns is not None else list(DEFAULT_FEATURE_COLUMNS)
    if isinstance(df, pd.DataFrame):
        n_jobs = validate_training_budget(df, features, n_estimators, n_jobs)

    # 1. Enforce data contract before proceeding
    if validate_input:
        validate_dataset(df, target_col=target_column)

    # 2. Resolve features and verify existence
    features = list(feature_columns) if feature_columns is not None else list(DEFAULT_FEATURE_COLUMNS)
    missing_features = [col for col in features if col not in df.columns]
    if missing_features:
        raise SchemaValidationError(
            f"Missing required feature columns ({len(missing_features)}): {missing_features}."
        )

    if target_column not in df.columns:
        raise SchemaValidationError(
            f"Target column '{target_column}' not found in DataFrame."
        )

    # 3. Perform strict chronological split
    train_df, val_df = split_temporal_data(
        df,
        val_ratio=val_ratio,
        date_col=date_column,
    )

    # 4. Check for binary class representation in training set
    y_train = train_df[target_column]
    train_classes = np.unique(y_train)
    if len(train_classes) < 2:
        raise ModelTrainingError(
            f"Training partition contains only a single class: {list(train_classes)}. "
            f"Binary classification requires both classes {{0, 1}} in the training set."
        )

    X_train = train_df[features]
    X_val = val_df[features]
    y_val = val_df[target_column]

    # 5. Initialize deterministic estimator
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=n_jobs,
        max_depth=TRAINING_LIMITS.max_depth,
        max_leaf_nodes=TRAINING_LIMITS.max_leaf_nodes,
    )

    # 6. Profile execution runtime and RAM
    with threadpool_limits(limits=n_jobs), profile_execution() as prof:
        model.fit(X_train, y_train)

    # 7. Evaluate on held-out validation split
    metrics = evaluate_model(model, X_val, y_val, pos_label=1)

    # Evidence travels inside the serialized estimator, so its artifact digest binds
    # the measured metrics, dataset identity and exact chronological windows.
    evaluation_metadata = {
        "schema_version": 1, "source": "chronological_holdout",
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "metrics": dict(metrics), "dataset_sha256": dataframe_fingerprint(df),
        "train_dates": [str(train_df[date_column].min()), str(train_df[date_column].max())],
        "validation_dates": [str(val_df[date_column].min()), str(val_df[date_column].max())],
        "train_rows": len(train_df), "validation_rows": len(val_df),
        "features": features, "target": target_column,
        "training_config": {"random_state": random_state, "n_estimators": n_estimators,
                            "class_weight": "balanced", "val_ratio": val_ratio,
                            "n_jobs": n_jobs, "limits": TRAINING_LIMITS.to_dict()},
        "sklearn_version": sklearn.__version__,
    }
    model.smartretrain_evaluation_ = evaluation_metadata

    # 8. Serialize trained model artifact
    if output_path_obj.parent:
        os.makedirs(output_path_obj.parent, exist_ok=True)

    _atomic_dump_model(model, output_path_obj)

    # 9. Assemble structured TrainResult
    train_class_counts = {int(k): int(v) for k, v in y_train.value_counts().items()}
    val_class_counts = {int(k): int(v) for k, v in y_val.value_counts().items()}

    train_dates = (str(train_df[date_column].min()), str(train_df[date_column].max()))
    val_dates = (str(val_df[date_column].min()), str(val_df[date_column].max()))

    return TrainResult(
        model=model,
        model_path=str(output_path_obj),
        metrics=metrics,
        profile=prof.result,
        feature_names=features,
        target_column=target_column,
        train_dates=train_dates,
        val_dates=val_dates,
        train_row_count=len(train_df),
        val_row_count=len(val_df),
        train_class_balance=train_class_counts,
        val_class_balance=val_class_counts,
        evaluation_metadata=evaluation_metadata,
    )


def train_baseline_model(
    df: pd.DataFrame,
    model_output_path: str | Path = DEFAULT_MODEL_PATH,
    feature_columns: Optional[Sequence[str]] = None,
    target_column: str = DEFAULT_TARGET_COLUMN,
    date_column: str = DEFAULT_DATE_COLUMN,
    val_ratio: float = 0.33,
    random_state: int = 42,
    n_estimators: int = 100,
    n_jobs: Optional[int] = -1,
    validate_input: bool = True,
) -> TrainResult:
    """Train, profile, evaluate, and serialize the baseline Random Forest classifier.

    Orchestrates the complete Iteration 1 training workflow:
    1. Validates input schema and domain integrity using validate_dataset().
    2. Chronologically splits data with zero future-data leakage.
    3. Verifies binary class distribution in training partition.
    4. Profiles wall-clock runtime and peak RAM using profile_execution().
    5. Evaluates supervised metrics (F1, Precision, Recall) on held-out validation split.
    6. Serializes model to disk using joblib.
    7. Returns structured TrainResult telemetry.

    Args:
        df: Input DataFrame adhering to FreshRetailNet data contract.
        model_output_path: File system destination for serialized .joblib artifact.
        feature_columns: Feature names to train on (defaults to DEFAULT_FEATURE_COLUMNS).
        target_column: Target column name (defaults to 'is_stockout').
        date_column: Date column name (defaults to 'dt').
        val_ratio: Validation chronological split ratio (defaults to 0.33).
        random_state: Seed for reproducible tree construction (defaults to 42).
        n_estimators: Number of trees in the Random Forest (defaults to 100).
        n_jobs: CPU parallelism for Random Forest (defaults to -1).
        validate_input: Whether to execute validate_dataset() before training (default True).

    Returns:
        TrainResult dataclass with model, metrics, telemetry, and date split ranges.

    Raises:
        SchemaValidationError: If dataset columns or types fail contract validation.
        DataQualityError: If dataset contains nulls, out-of-range values, or duplicate keys.
        DataSplitError: If chronological splitting fails or generates empty partitions.
        ModelTrainingError: If training set has fewer than 2 target classes.
    """
    return _fit_evaluate_and_persist(
        df=df,
        output_path_obj=Path(model_output_path),
        feature_columns=feature_columns,
        target_column=target_column,
        date_column=date_column,
        val_ratio=val_ratio,
        random_state=random_state,
        n_estimators=n_estimators,
        n_jobs=n_jobs,
        validate_input=validate_input,
    )


def train_candidate_model(
    df: pd.DataFrame,
    model_output_path: str | Path = DEFAULT_CANDIDATE_MODEL_PATH,
    champion_path: str | Path = DEFAULT_MODEL_PATH,
    feature_columns: Optional[Sequence[str]] = None,
    target_column: str = DEFAULT_TARGET_COLUMN,
    date_column: str = DEFAULT_DATE_COLUMN,
    val_ratio: float = 0.33,
    random_state: int = 42,
    n_estimators: int = 100,
    n_jobs: Optional[int] = -1,
    validate_input: bool = True,
) -> TrainResult:
    """Train, profile, evaluate, and serialize an isolated candidate model artifact.

    Strictly protects the active production champion model:
    - Never overwrites the champion model artifact (default: models_store/model_v1.joblib).
    - Rejects any candidate output path that resolves to or shares the champion location.
    - Uses atomic serialization to ensure failure never corrupts or replaces existing models.
    - Does NOT automatically promote the candidate model to champion.

    Args:
        df: Input DataFrame containing chronological records (e.g. accumulated batches).
        model_output_path: File system destination for candidate .joblib artifact.
            Defaults to DEFAULT_CANDIDATE_MODEL_PATH ('models_store/model_candidate.joblib').
        champion_path: Active champion model path to protect. Defaults to DEFAULT_MODEL_PATH.
        feature_columns: Feature names to train on (defaults to DEFAULT_FEATURE_COLUMNS).
        target_column: Target column name (defaults to 'is_stockout').
        date_column: Date column name (defaults to 'dt').
        val_ratio: Validation chronological split ratio (defaults to 0.33).
        random_state: Seed for reproducible tree construction (defaults to 42).
        n_estimators: Number of trees in the Random Forest (defaults to 100).
        n_jobs: CPU parallelism for Random Forest (defaults to -1).
        validate_input: Whether to execute validate_dataset() before training (default True).

    Returns:
        TrainResult dataclass containing fitted candidate estimator, metrics, and telemetry.

    Raises:
        CandidateTrainingError: If model_output_path resolves to or conflicts with champion_path.
        SchemaValidationError: If dataset columns or types fail contract validation.
        DataQualityError: If dataset contains nulls, out-of-range values, or duplicate keys.
        DataSplitError: If chronological splitting fails or generates empty partitions.
        ModelTrainingError: If training set has fewer than 2 target classes.
    """
    candidate_path_obj = Path(model_output_path)
    champion_path_obj = Path(champion_path)

    # 1. Enforce strict isolation from the champion artifact
    try:
        resolved_candidate = candidate_path_obj.resolve()
        resolved_champion = champion_path_obj.resolve()
        if resolved_candidate == resolved_champion:
            raise CandidateTrainingError(
                f"Candidate artifact path '{candidate_path_obj}' conflicts with champion path "
                f"'{champion_path_obj}'. Candidate models must be serialized to an isolated path "
                f"and cannot overwrite the active champion artifact."
            )
    except (OSError, RuntimeError) as e:
        if str(candidate_path_obj).replace("\\", "/").rstrip("/") == str(champion_path_obj).replace("\\", "/").rstrip("/"):
            raise CandidateTrainingError(
                f"Candidate artifact path '{candidate_path_obj}' matches champion path. "
                f"Candidate models cannot overwrite the active champion artifact."
            ) from e

    # Also reject if candidate filename is identical to champion filename in the same directory
    if candidate_path_obj.name == champion_path_obj.name and candidate_path_obj.parent == champion_path_obj.parent:
        raise CandidateTrainingError(
            f"Candidate filename '{candidate_path_obj.name}' matches champion artifact in "
            f"'{candidate_path_obj.parent}'. Candidate models must use a distinct filename."
        )

    # 2. Execute training, profiling, evaluation, and atomic serialization
    return _fit_evaluate_and_persist(
        df=df,
        output_path_obj=candidate_path_obj,
        feature_columns=feature_columns,
        target_column=target_column,
        date_column=date_column,
        val_ratio=val_ratio,
        random_state=random_state,
        n_estimators=n_estimators,
        n_jobs=n_jobs,
        validate_input=validate_input,
    )
