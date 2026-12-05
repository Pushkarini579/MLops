"""Fresh-interpreter regression tests for backend imports and API startup.

Keep application imports inside subprocesses: pytest collection and prior tests must
not mask missing runtime names or import-order dependencies through sys.modules.
"""

import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run_in_fresh_interpreter(source: str, tmp_path: Path) -> None:
    env = os.environ.copy()
    # Import only this checkout, with no inherited project-specific PYTHONPATH.
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    env["SMARTRETRAIN_MODEL_PATH"] = str(tmp_path / "missing_model.joblib")
    env["SMARTRETRAIN_CANDIDATE_PATH"] = str(tmp_path / "missing_candidate.joblib")
    env["SMARTRETRAIN_REGISTRY_PATH"] = str(tmp_path / "missing_registry.json")
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(source)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, (
        f"Fresh-interpreter check failed on {sys.version}:\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    assert not (tmp_path / "missing_model.joblib").exists()
    assert not (tmp_path / "missing_candidate.joblib").exists()
    assert not (tmp_path / "missing_registry.json").exists()


@pytest.mark.parametrize(
    "module_name, exported_name",
    [
        ("src.model_engine.evaluator", "score_batch"),
        ("src.model_engine.trainer", "train_baseline_model"),
        ("src.model_engine.quality_gate", "train_and_gate_candidate"),
        ("src.model_engine.registry", "ModelRegistry"),
        ("src.model_engine", "score_batch_stream"),
        ("src.data_engine.batch_generator", "generate_chronological_batches"),
        ("src.data_engine", "BatchSlice"),
    ],
)
def test_backend_module_imports_in_fresh_interpreter(
    module_name: str, exported_name: str, tmp_path: Path
) -> None:
    _run_in_fresh_interpreter(
        f"""
        import importlib
        module = importlib.import_module({module_name!r})
        assert callable(getattr(module, {exported_name!r}))
        """,
        tmp_path,
    )


@pytest.mark.parametrize(
    "module_order",
    [
        ("src.data_engine.batch_generator", "src.model_engine.evaluator"),
        ("src.model_engine.evaluator", "src.data_engine.batch_generator"),
    ],
    ids=["data-engine-first", "model-engine-first"],
)
def test_backend_import_order_is_independent(
    module_order: tuple[str, str], tmp_path: Path
) -> None:
    _run_in_fresh_interpreter(
        f"""
        import importlib
        for module_name in {module_order!r}:
            importlib.import_module(module_name)
        from src.model_engine import score_batch, score_batch_stream
        from src.data_engine import BatchSlice
        assert callable(score_batch)
        assert callable(score_batch_stream)
        assert callable(BatchSlice)
        """,
        tmp_path,
    )


def test_api_starts_without_model_or_dataset_in_fresh_interpreter(
    tmp_path: Path,
) -> None:
    _run_in_fresh_interpreter(
        """
        from fastapi.testclient import TestClient
        from src.api.main import app

        # Exercise lifespan and route/schema initialization without real artifacts
        # or the repository's sample dataset in the current working directory.
        with TestClient(app) as client:
            response = client.get('/api/health')
            assert response.status_code == 200, response.text
            health = response.json()
            assert health['status'] == 'healthy', health
            assert health['service'] == 'SmartRetrain API', health
            response = client.get('/openapi.json')
            assert response.status_code == 200, response.text
            paths = response.json()['paths']
            assert '/api/health' in paths
            assert '/api/batches/{batch_id}/predict' in paths
        """,
        tmp_path,
    )
