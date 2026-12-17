"""Interactive Streamlit academic dashboard for Before-vs-After DistilBERT Fine-Tuning."""

import json
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import (
    DATASET_NAME,
    DEMO_SENTENCES,
    LEARNING_RATE,
    MAX_LENGTH,
    METRICS_PATH,
    MODEL_NAME,
    MODEL_SAVE_DIR,
    NUM_LABELS,
    NUM_TRAIN_EPOCHS,
    SEED,
    TEST_SAMPLE_SIZE,
    TRAIN_SAMPLE_SIZE,
    WEIGHT_DECAY,
)
from src.experiment import load_metrics, run_full_experiment
from src.model import (
    detect_hardware,
    load_saved_model_and_tokenizer,
    predict_sentences,
)

st.set_page_config(
    page_title="Before vs After: Fine-Tuning DistilBERT",
    page_icon="🎓",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def get_cached_saved_model(model_dir_str: str) -> Optional[tuple]:
    """Load the saved fine-tuned model from disk once and cache across refreshes."""
    model_path = Path(model_dir_str)
    if not model_path.exists():
        return None
    return load_saved_model_and_tokenizer(model_path)


def _metrics_to_csv_bytes(metrics: Dict[str, Any]) -> bytes:
    """Convert key before-vs-after experiment metrics into downloadable CSV bytes."""
    before = metrics["before_training"]
    after = metrics["after_training"]
    comp = metrics["comparison"]
    train = metrics["training"]

    rows = [
        {
            "stage": "Before Fine-Tuning (Baseline)",
            "accuracy": before["accuracy"],
            "accuracy_percent": before["accuracy_percent"],
            "correct_predictions": before["correct_predictions"],
            "incorrect_predictions": before["incorrect_predictions"],
            "total_samples": before["total_samples"],
            "eval_elapsed_seconds": before["eval_elapsed_seconds"],
            "train_elapsed_seconds": 0.0,
            "accuracy_improvement_percent": 0.0,
        },
        {
            "stage": "After Fine-Tuning (1 Epoch)",
            "accuracy": after["accuracy"],
            "accuracy_percent": after["accuracy_percent"],
            "correct_predictions": after["correct_predictions"],
            "incorrect_predictions": after["incorrect_predictions"],
            "total_samples": after["total_samples"],
            "eval_elapsed_seconds": after["eval_elapsed_seconds"],
            "train_elapsed_seconds": train["train_elapsed_seconds"],
            "accuracy_improvement_percent": comp["accuracy_improvement_percent"],
        },
    ]
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def _plot_accuracy_comparison(before_acc: float, after_acc: float) -> go.Figure:
    """Create a clean Plotly bar chart comparing baseline and fine-tuned accuracy."""
    df = pd.DataFrame(
        {
            "Stage": ["Before Training (Random Head)", "After Fine-Tuning (1 Epoch)"],
            "Accuracy (%)": [round(before_acc * 100, 2), round(after_acc * 100, 2)],
        }
    )
    fig = px.bar(
        df,
        x="Stage",
        y="Accuracy (%)",
        color="Stage",
        text="Accuracy (%)",
        color_discrete_sequence=["#636EFA", "#00CC96"],
        title="Test Accuracy Before vs After Fine-Tuning (300 Rotten Tomatoes Samples)",
    )
    fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig.update_layout(yaxis_range=[0, 108], showlegend=False, height=380)
    return fig


def _plot_confusion_matrix(cm: list, title: str, colorscale: str) -> go.Figure:
    """Plot a 2x2 confusion matrix heatmap with clear academic labels."""
    labels = ["Negative (0)", "Positive (1)"]
    fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale=colorscale,
        labels={"x": "Predicted Label", "y": "True Label", "color": "Count"},
        title=title,
    )
    fig.update_layout(height=340, coloraxis_showscale=False)
    return fig


def _init_session_state() -> None:
    """Initialize Streamlit session state from persisted artifacts if available."""
    if "experiment_metrics" not in st.session_state:
        st.session_state.experiment_metrics = load_metrics(METRICS_PATH)
    if "experiment_error" not in st.session_state:
        st.session_state.experiment_error = None


def main() -> None:
    _init_session_state()
    hardware_info = detect_hardware()
    metrics: Optional[Dict[str, Any]] = st.session_state.experiment_metrics
    saved_model_exists = MODEL_SAVE_DIR.exists()

    # 1. Project Introduction
    st.title("🎓 Before vs After: Fine-Tuning a Pretrained Model")
    st.markdown(
        """
        This academic Machine Learning dashboard demonstrates **genuine end-to-end fine-tuning**
        of a pretrained **`distilbert-base-uncased`** transformer on the **`rotten_tomatoes`**
        movie review sentiment dataset. Every metric and prediction shown below is computed from
        real PyTorch / Hugging Face `Trainer` execution—never hardcoded or simulated.
        """
    )

    st.info(
        "**Experiment Workflow:** "
        "`Pretrained DistilBERT` → `Add Classification Head` → "
        "`Baseline Evaluation` → `Fine-tuning (1 Epoch)` → `After-training Evaluation`"
    )

    # 2 & 3. What is Pre-training? & What is Fine-tuning?
    st.header("1. Conceptual Foundation: Pre-Training vs. Fine-Tuning")
    col_pre, col_ft = st.columns(2)
    with col_pre:
        st.subheader("What is Pre-training?")
        st.markdown(
            """
            **Analogy:** *A graduate develops general knowledge through education.*

            During pre-training, DistilBERT reads massive amounts of unlabeled English text
            (e.g., Wikipedia and BookCorpus) to learn grammar, vocabulary, context, and semantics.
            However, it has **not** yet learned how to output binary sentiment labels (`negative` / `positive`).
            """
        )
    with col_ft:
        st.subheader("What is Fine-tuning?")
        st.markdown(
            """
            **Analogy:** *The graduate receives job-specific training to become better at a particular role.*

            We attach a **2-label classification head** on top of DistilBERT. Because this new linear
            layer starts with **randomly initialized weights**, its initial predictions are uncalibrated.
            Fine-tuning updates both the classification head and transformer representations using
            labeled movie reviews so the model adapts to sentiment classification.
            """
        )

    # 4, 5, 6. Model & Dataset Info, Hardware Detection, Model Loading Status
    st.header("2. Experiment Setup, Hardware & Model Status")
    col_m, col_h, col_s = st.columns(3)
    with col_m:
        st.subheader("Model & Dataset")
        st.markdown(
            f"""
            - **Model:** `{MODEL_NAME}` (`num_labels={NUM_LABELS}`)
            - **Dataset:** `{DATASET_NAME}`
            - **Training Split:** First **{TRAIN_SAMPLE_SIZE:,}** examples
            - **Test Split:** First **{TEST_SAMPLE_SIZE:,}** examples (fixed before & after)
            - **Labels:** `0 = negative`, `1 = positive`
            - **Max Length:** `{MAX_LENGTH}` | **Epochs:** `{NUM_TRAIN_EPOCHS}`
            - **LR / Weight Decay / Seed:** `{LEARNING_RATE}` / `{WEIGHT_DECAY}` / `{SEED}`
            """
        )
    with col_h:
        st.subheader("Hardware Detection")
        vram_line = (
            f"- **VRAM:** `{hardware_info['vram_gb']} GB`"
            if hardware_info["vram_gb"] is not None
            else "- **VRAM:** `N/A`"
        )
        st.markdown(
            f"""
            - **Active Device:** `{hardware_info['device'].upper()}`
            - **Device Name:** `{hardware_info['device_name']}`
            {vram_line}
            - **Mixed Precision (FP16):** `{'Supported' if hardware_info['fp16_supported'] else 'Disabled'}`
            - **Train Batch Size:** `{hardware_info['train_batch_size']}`
            - **PyTorch:** `{hardware_info['torch_version']}`
            """
        )
    with col_s:
        st.subheader("Model & Artifact Status")
        if saved_model_exists:
            st.success(f"Saved fine-tuned model found at `{MODEL_SAVE_DIR.name}/`.")
        else:
            st.warning("No locally saved fine-tuned model yet.")

        if metrics is not None:
            st.success(f"Persisted metrics loaded from `{METRICS_PATH.name}`.")
            st.caption(
                f"Last run: `{metrics['experiment_metadata']['completed_at_utc']}`"
            )
        else:
            st.info("No saved metrics JSON yet. Click **Start Experiment** below.")

    # 8 & 9. Fine-tuning Controls & Training Progress
    st.header("3. Run or Reload Experiment")
    btn_col1, btn_col2 = st.columns([1, 1])
    with btn_col1:
        start_clicked = st.button(
            "🚀 Start Experiment (Baseline → 1-Epoch Fine-Tuning → Evaluation)",
            type="primary",
            use_container_width=True,
        )
    with btn_col2:
        reload_clicked = st.button(
            "📂 Reload Saved Metrics & Model (No Retraining)",
            use_container_width=True,
        )

    if reload_clicked:
        st.session_state.experiment_error = None
        loaded = load_metrics(METRICS_PATH)
        if loaded is None:
            st.warning("No saved `artifacts/metrics.json` found on disk yet.")
        else:
            st.session_state.experiment_metrics = loaded
            metrics = loaded
            st.success("Reloaded saved experiment metrics without retraining.")

    if start_clicked:
        st.session_state.experiment_error = None
        progress_bar = st.progress(0.0, text="Initializing experiment...")
        status_placeholder = st.empty()

        def _update_progress(message: str, fraction: float) -> None:
            clamped = max(0.0, min(1.0, float(fraction)))
            progress_bar.progress(clamped, text=message)
            status_placeholder.caption(message)

        try:
            get_cached_saved_model.clear()
            new_metrics, _, _ = run_full_experiment(
                progress_callback=_update_progress,
                save_artifacts=True,
            )
            st.session_state.experiment_metrics = new_metrics
            metrics = new_metrics
            status_placeholder.success(
                f"Experiment completed in {new_metrics['training']['train_elapsed_seconds']}s of training!"
            )
        except Exception as exc:
            st.session_state.experiment_error = str(exc)
            status_placeholder.error(f"Experiment failed: {exc}")

    if st.session_state.experiment_error:
        st.error(f"Last error: {st.session_state.experiment_error}")

    if metrics is None:
        st.stop()

    before = metrics["before_training"]
    after = metrics["after_training"]
    comp = metrics["comparison"]
    train_info = metrics["training"]

    # 7, 10, 11. Before-Training Eval, After-Training Eval & Comparison
    st.header("4. Measured Results: Before vs. After Fine-Tuning")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Before-Training Accuracy",
        f"{before['accuracy_percent']:.2f}%",
        help="Baseline accuracy with randomly initialized classification head.",
    )
    m2.metric(
        "After-Training Accuracy",
        f"{after['accuracy_percent']:.2f}%",
        delta=f"{comp['accuracy_improvement_percent']:+.2f}%",
    )
    m3.metric(
        "Correct Predictions",
        f"{after['correct_predictions']} / {after['total_samples']}",
        delta=f"{comp['correct_predictions_delta']:+d} vs baseline",
    )
    m4.metric(
        "1-Epoch Training Time",
        f"{train_info['train_elapsed_seconds']:.2f}s",
        help=f"Final training loss: {train_info['train_loss']}",
    )

    st.subheader("Side-by-Side Comparison Table")
    comparison_df = pd.DataFrame(
        [
            {
                "Metric": "Accuracy (%)",
                "Before Training": f"{before['accuracy_percent']:.2f}%",
                "After Training": f"{after['accuracy_percent']:.2f}%",
                "Change": f"{comp['accuracy_improvement_percent']:+.2f}%",
            },
            {
                "Metric": "Correct Predictions (out of 300)",
                "Before Training": before["correct_predictions"],
                "After Training": after["correct_predictions"],
                "Change": f"{comp['correct_predictions_delta']:+d}",
            },
            {
                "Metric": "Incorrect Predictions (out of 300)",
                "Before Training": before["incorrect_predictions"],
                "After Training": after["incorrect_predictions"],
                "Change": f"{after['incorrect_predictions'] - before['incorrect_predictions']:+d}",
            },
            {
                "Metric": "Evaluation Time (seconds)",
                "Before Training": before["eval_elapsed_seconds"],
                "After Training": after["eval_elapsed_seconds"],
                "Change": f"{after['eval_elapsed_seconds'] - before['eval_elapsed_seconds']:+.3f}s",
            },
        ]
    )
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)

    st.plotly_chart(
        _plot_accuracy_comparison(before["accuracy"], after["accuracy"]),
        use_container_width=True,
    )

    cm_col1, cm_col2 = st.columns(2)
    with cm_col1:
        st.plotly_chart(
            _plot_confusion_matrix(
                before["confusion_matrix"],
                "Confusion Matrix: Before Training",
                "Blues",
            ),
            use_container_width=True,
        )
    with cm_col2:
        st.plotly_chart(
            _plot_confusion_matrix(
                after["confusion_matrix"],
                "Confusion Matrix: After Fine-Tuning (1 Epoch)",
                "Greens",
            ),
            use_container_width=True,
        )

    # Downloadable JSON / CSV metrics
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "⬇️ Download Full Metrics (JSON)",
            data=json.dumps(metrics, indent=2).encode("utf-8"),
            file_name="metrics.json",
            mime="application/json",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            "⬇️ Download Summary Comparison (CSV)",
            data=_metrics_to_csv_bytes(metrics),
            file_name="before_vs_after_summary.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # 12. Three Sentence Demonstrations
    st.header("5. Three Sentence Demonstrations (Softmax Probabilities)")
    demo_rows = []
    for item in metrics["demo_sentences"]:
        demo_rows.append(
            {
                "Sentence": item["sentence"],
                "Before Sentiment": item["before_sentiment"],
                "Before Confidence": f"{item['before_confidence'] * 100:.2f}%",
                "After Sentiment": item["after_sentiment"],
                "After Confidence": f"{item['after_confidence'] * 100:.2f}%",
            }
        )
    st.dataframe(pd.DataFrame(demo_rows), use_container_width=True, hide_index=True)

    # 13. Custom Sentence Prediction
    st.header("6. Interactive Custom Sentence Prediction")
    custom_text = st.text_input(
        "Enter a movie review sentence to classify with the locally saved fine-tuned model:",
        value="A visually stunning masterpiece with unforgettable performances",
    )
    if st.button("Predict Sentiment"):
        if not custom_text.strip():
            st.warning("Please enter a non-empty sentence.")
        elif not MODEL_SAVE_DIR.exists():
            st.error("Saved fine-tuned model not found. Run the experiment first.")
        else:
            try:
                loaded_pair = get_cached_saved_model(str(MODEL_SAVE_DIR))
                if loaded_pair is None:
                    st.error("Could not load saved fine-tuned model.")
                else:
                    ft_model, ft_tokenizer = loaded_pair
                    result = predict_sentences(
                        ft_model,
                        ft_tokenizer,
                        [custom_text.strip()],
                        device=hardware_info["device"],
                    )[0]
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Predicted Sentiment", result["predicted_sentiment"])
                    c2.metric("Confidence", f"{result['confidence'] * 100:.2f}%")
                    c3.metric(
                        "Class Probabilities",
                        f"Neg: {result['probabilities']['negative']:.3f} | Pos: {result['probabilities']['positive']:.3f}",
                    )
            except Exception as exc:
                st.error(f"Inference error: {exc}")

    # 14. Conclusion: Fine-tuning vs Prompting
    st.header("7. Conclusion: Fine-Tuning vs. Prompting")
    st.markdown(
        f"""
        **Measured Outcome:** Fine-tuning the same `distilbert-base-uncased` model instance for
        just **1 epoch** on **1,000** labeled reviews changed test accuracy on the fixed 300-example
        evaluation set from **{before['accuracy_percent']:.2f}%** to **{after['accuracy_percent']:.2f}%**
        (`{comp['accuracy_improvement_percent']:+.2f}%`).

        **Why Performance Improves:** Labelled examples compute cross-entropy loss gradients that
        align the randomly initialized classification head and adapt DistilBERT's contextual embeddings
        specifically to movie-review sentiment cues.

        | Approach | When to Prefer It |
        | --- | --- |
        | **Fine-Tuning** | You have labeled domain data, need low-latency / low-cost inference with a compact encoder (like DistilBERT), and want consistent task-specific decision boundaries. |
        | **Prompting (LLMs)** | You lack labeled training data, need rapid prototyping across many diverse tasks, or require open-ended reasoning/generation rather than fixed classification labels. |
        """
    )


if __name__ == "__main__":
    main()
