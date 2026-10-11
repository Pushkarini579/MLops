"""SmartRetrain: Cost-Aware Retraining Pipeline for Retail Stockout Prediction.

Iteration 1 — Minimal Baseline MVP Streamlit Application.
Orchestrates:
- Data contract validation
- Chronological reference training & validation splitting
- Wall-clock & memory execution profiling
- Baseline Random Forest training and metric reporting
- Model artifact inspection
"""

import os
from pathlib import Path
import pandas as pd
import streamlit as st

from src.data_engine.validator import DataQualityError, SchemaValidationError
from src.model_engine.trainer import (
    DEFAULT_DATE_COLUMN,
    DEFAULT_FEATURE_COLUMNS,
    DEFAULT_MODEL_PATH,
    DEFAULT_TARGET_COLUMN,
    DataSplitError,
    ModelEngineError,
    ModelTrainingError,
    TrainResult,
    load_trained_model,
    train_baseline_model,
)

DEFAULT_SAMPLE_PATH = Path("data/raw/sample_freshretail_50k.csv")


def get_model_artifact_path() -> Path:
    """Resolve the target model artifact path, allowing environment override for isolated testing."""
    return Path(os.environ.get("SMARTRETRAIN_MODEL_PATH", DEFAULT_MODEL_PATH))


def render_header() -> None:
    """Render application header and system description."""
    st.title("SmartRetrain: Cost-Aware Retraining Pipeline")
    st.caption("Retail Stockout Prediction • Iteration 1: Minimal Baseline Champion Model MVP")
    st.markdown(
        """
        **SmartRetrain** is an MLOps pipeline designed to monitor retail stockout forecasting models
        and trigger retraining only when empirical evidence and explicit cost-benefit trade-offs justify it.

        This initial screen validates the dataset contract, executes strict chronological splitting,
        profiles physical training runtime and peak RAM, and establishes the **Baseline Champion Model (v1)**.
        """
    )


def render_artifact_status(model_path: Path) -> None:
    """Display the current status of the production model artifact on disk."""
    st.subheader("Production Artifact Status")
    if model_path.is_file():
        try:
            model = load_trained_model(model_path)
            file_size_kb = model_path.stat().st_size / 1024
            st.success(
                f"**Active Model Found:** `{model_path}` ({file_size_kb:.1f} KB)\n\n"
                f"Architecture: `{type(model).__name__}` • Ready for prediction and monitoring."
            )
        except Exception as e:
            st.warning(f"**Artifact Unreadable:** `{model_path}` exists but failed to load: {e}")
    else:
        st.info(
            f"**No Baseline Artifact Found:** `{model_path}` does not exist yet. "
            "Click **Train Baseline Model** below to train and serialize the initial champion model."
        )


def load_dataset() -> tuple[pd.DataFrame | None, str]:
    """Provide dataset selection and loading options."""
    st.subheader("1. Dataset Selection")

    data_source = st.radio(
        "Choose Data Source:",
        options=["Use Default Development Sample (FreshRetailNet-50K)", "Upload Custom CSV"],
        index=0,
        horizontal=True,
    )

    df: pd.DataFrame | None = None
    source_name = ""

    if data_source == "Use Default Development Sample (FreshRetailNet-50K)":
        if DEFAULT_SAMPLE_PATH.is_file():
            source_name = str(DEFAULT_SAMPLE_PATH)
            try:
                df = pd.read_csv(DEFAULT_SAMPLE_PATH)
                st.caption(f"Loaded committed development sample from `{DEFAULT_SAMPLE_PATH}`")
            except Exception as e:
                st.error(f"Failed to load sample dataset: {e}")
        else:
            st.error(f"Default development sample not found at `{DEFAULT_SAMPLE_PATH}`.")
    else:
        uploaded_file = st.file_uploader(
            "Upload Retail Tabular CSV",
            type=["csv"],
            help="Must satisfy FreshRetailNet schema contract (12 required columns, binary is_stockout target).",
        )
        if uploaded_file is not None:
            source_name = uploaded_file.name
            try:
                df = pd.read_csv(uploaded_file)
                st.caption(f"Uploaded custom file: `{uploaded_file.name}`")
            except Exception as e:
                st.error(f"Failed to parse uploaded CSV: {e}")

    if df is not None:
        with st.expander("Dataset Overview & Sample Preview", expanded=False):
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Rows", f"{len(df):,}")
            col2.metric("Total Columns", f"{len(df.columns)}")
            if DEFAULT_DATE_COLUMN in df.columns:
                date_span = f"{df[DEFAULT_DATE_COLUMN].min()} to {df[DEFAULT_DATE_COLUMN].max()}"
                col3.metric("Date Span", date_span)
            st.dataframe(df.head(5))

    return df, source_name


def render_training_section(df: pd.DataFrame | None, model_path: Path) -> None:
    """Render training trigger, execution logic, and metric cards."""
    st.subheader("2. Baseline Champion Model Training")
    st.markdown(
        r"""
        Training fits a deterministic `RandomForestClassifier` with balanced class weights
        and strict chronological separation ($\max(D_{\text{train}}) < \min(D_{\text{val}})$).
        """
    )

    train_clicked = st.button("Train Baseline Model", type="primary", disabled=(df is None))

    if train_clicked and df is not None:
        try:
            with st.spinner("Validating data contract, performing chronological split, and profiling training..."):
                result: TrainResult = train_baseline_model(
                    df=df,
                    model_output_path=model_path,
                    val_ratio=0.33,
                    random_state=42,
                    n_estimators=100,
                    n_jobs=-1,
                    validate_input=True,
                )

            # Store result in session state to persist after rerun
            st.session_state["training_result"] = result
            st.success(f"Champion Model trained successfully and serialized to `{result.model_path}`!")

        except (SchemaValidationError, DataQualityError) as e:
            st.error(f"**Data Validation Rejected Dataset:** {e}")
        except DataSplitError as e:
            st.error(f"**Chronological Partitioning Failed:** {e}")
        except ModelTrainingError as e:
            st.error(f"**Model Training Failed:** {e}")
        except Exception as e:
            st.error(f"**Unexpected Execution Error:** {e}")

    # Display active results if present in session state
    if "training_result" in st.session_state:
        res: TrainResult = st.session_state["training_result"]
        render_results(res)


def render_results(res: TrainResult) -> None:
    """Render measured metrics, compute cost telemetry, and partition metadata."""
    st.markdown("---")
    st.subheader("3. Evaluation Metrics & Compute Telemetry")

    # Row 1: Supervised Quality Metrics
    st.markdown("#### Validation Classification Performance (Held-Out Window)")
    m_col1, m_col2, m_col3 = st.columns(3)
    m_col1.metric("Validation F1 Score", f"{res.metrics['f1']:.4f}")
    m_col2.metric("Validation Precision", f"{res.metrics['precision']:.4f}")
    m_col3.metric("Validation Recall", f"{res.metrics['recall']:.4f}")

    # Row 2: Physical Compute Cost Profiling
    st.markdown("#### Measured Execution Cost (via Cost Profiler)")
    c_col1, c_col2, c_col3 = st.columns(3)
    c_col1.metric("Wall-Clock Duration", f"{res.profile.duration_seconds:.3f} s")
    c_col2.metric("Peak Observed RAM", f"{res.profile.peak_ram_mb:.1f} MB")
    c_col3.metric("Additional RAM Delta", f"{res.profile.additional_ram_mb:.1f} MB")

    # Row 3: Chronological Split Boundaries & Class Balance
    st.markdown("#### Chronological Partition Boundaries")
    p_col1, p_col2 = st.columns(2)
    with p_col1:
        st.markdown(
            f"**Reference Training Set:**\n"
            f"- Dates: `{res.train_dates[0]}` to `{res.train_dates[1]}`\n"
            f"- Sample Count: `{res.train_row_count:,}` rows\n"
            f"- Target Distribution: In-Stock `{res.train_class_balance.get(0, 0):,}`, "
            f"Stockout `{res.train_class_balance.get(1, 0):,}`"
        )
    with p_col2:
        st.markdown(
            f"**Held-Out Validation Set:**\n"
            f"- Dates: `{res.val_dates[0]}` to `{res.val_dates[1]}`\n"
            f"- Sample Count: `{res.val_row_count:,}` rows\n"
            f"- Target Distribution: In-Stock `{res.val_class_balance.get(0, 0):,}`, "
            f"Stockout `{res.val_class_balance.get(1, 0):,}`"
        )


def main() -> None:
    """Main application orchestrator."""
    st.set_page_config(
        page_title="SmartRetrain: Baseline Model",
        page_icon="🛒",
        layout="wide",
    )

    model_path = get_model_artifact_path()
    render_header()
    render_artifact_status(model_path)
    df, _ = load_dataset()
    render_training_section(df, model_path)


if __name__ == "__main__":
    main()
