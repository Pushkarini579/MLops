"""Automated Tests for Minimal Streamlit MVP Application (app.py).

Verifies:
- Clean initialization without unhandled exceptions.
- Model is NOT trained automatically on initial page render.
- Existing models_store/model_v1.joblib is NOT overwritten on startup.
- Train Baseline button triggers training, captures actual metrics, and saves to configured path.
- Temporary paths (pytest tmp_path) are strictly used to keep models_store/ clean.
- Existing model detection and display.
- UI handles custom upload option gracefully.
"""

import os
from pathlib import Path
import joblib
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from streamlit.testing.v1 import AppTest

SAMPLE_CSV_PATH = Path("data/raw/sample_freshretail_50k.csv")
PRODUCTION_MODEL_PATH = Path("models_store/model_v1.joblib")
APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(autouse=True)
def clean_environment(tmp_path: Path):
    """Ensure tests always use an isolated model artifact path in tmp_path."""
    isolated_path = tmp_path / "isolated_app_model.joblib"
    old_env = os.environ.get("SMARTRETRAIN_MODEL_PATH")
    os.environ["SMARTRETRAIN_MODEL_PATH"] = str(isolated_path)

    prod_mtime = PRODUCTION_MODEL_PATH.stat().st_mtime if PRODUCTION_MODEL_PATH.exists() else None

    yield isolated_path

    # Verify production artifact was never modified or overwritten by tests
    if prod_mtime is not None:
        assert PRODUCTION_MODEL_PATH.stat().st_mtime == prod_mtime
    else:
        assert not PRODUCTION_MODEL_PATH.exists()

    if old_env is not None:
        os.environ["SMARTRETRAIN_MODEL_PATH"] = old_env
    else:
        os.environ.pop("SMARTRETRAIN_MODEL_PATH", None)


def test_app_initial_render_does_not_train(clean_environment: Path):
    """Verify that app.py initializes cleanly and does NOT train on page load."""
    at = AppTest.from_file(APP_PATH).run()

    # Verify no unhandled exceptions
    assert len(at.exception) == 0

    # Verify core UI elements exist
    assert len(at.title) > 0
    assert "SmartRetrain: Cost-Aware Retraining Pipeline" in at.title[0].value
    assert len(at.button) > 0
    assert at.button[0].label == "Train Baseline Model"

    # Verify no model file was created on initial page render
    assert not clean_environment.exists()


def test_app_train_button_execution_and_metrics(clean_environment: Path):
    """Verify that clicking Train Baseline trains the model, renders metrics, and saves to isolated path."""
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip(f"Committed sample CSV not found at {SAMPLE_CSV_PATH}")

    at = AppTest.from_file(APP_PATH).run()
    assert len(at.exception) == 0

    # Click the Train Baseline Model button
    at.button[0].click().run(timeout=30)
    assert len(at.exception) == 0

    # Verify success banner is shown
    assert len(at.success) > 0
    assert "Champion Model trained successfully" in at.success[0].value

    # Verify metrics appear
    metric_labels = [m.label for m in at.metric]
    assert "Validation F1 Score" in metric_labels
    assert "Validation Precision" in metric_labels
    assert "Validation Recall" in metric_labels
    assert "Wall-Clock Duration" in metric_labels
    assert "Peak Observed RAM" in metric_labels

    # Verify metric values are valid numbers (never empty)
    for m in at.metric:
        assert m.value is not None
        assert len(str(m.value)) > 0

    # Verify artifact was created in the isolated tmp_path
    assert clean_environment.is_file()
    assert clean_environment.stat().st_size > 100_000


def test_app_displays_existing_model_status(tmp_path: Path):
    """Verify that app.py detects and displays status for an existing model artifact."""
    existing_model_path = tmp_path / "existing_model.joblib"
    os.environ["SMARTRETRAIN_MODEL_PATH"] = str(existing_model_path)

    # Save a minimal RandomForest model
    rf = RandomForestClassifier(n_estimators=5, random_state=42)
    X = pd.DataFrame({"x1": [1, 2, 3, 4], "x2": [0, 1, 0, 1]})
    y = pd.Series([0, 1, 0, 1])
    rf.fit(X, y)
    joblib.dump(rf, str(existing_model_path))

    at = AppTest.from_file(APP_PATH).run()
    assert len(at.exception) == 0

    # Status section should report active model found
    assert len(at.success) > 0
    assert "Active Model Found" in at.success[0].value


def test_app_custom_upload_option_state():
    """Verify that switching to custom upload disables train button when no file is uploaded."""
    at = AppTest.from_file(APP_PATH).run()
    assert len(at.exception) == 0

    # Switch radio to "Upload Custom CSV"
    at.radio[0].set_value("Upload Custom CSV").run()
    assert len(at.exception) == 0

    # Train button should be disabled because df is None
    assert at.button[0].disabled is True
