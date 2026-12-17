"""Core experiment pipeline: evaluation, 1-epoch fine-tuning, comparison, and JSON persistence."""

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from datasets import Dataset
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
import torch
from transformers import (
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from config import (
    ARTIFACTS_DIR,
    CHECKPOINTS_DIR,
    DEMO_SENTENCES,
    EVAL_BATCH_SIZE,
    LEARNING_RATE,
    MAX_LENGTH,
    METRICS_PATH,
    MODEL_NAME,
    MODEL_SAVE_DIR,
    NUM_TRAIN_EPOCHS,
    SEED,
    TEST_SAMPLE_SIZE,
    TRAIN_SAMPLE_SIZE,
    WEIGHT_DECAY,
)
from src.dataset import load_rotten_tomatoes_subset, tokenize_dataset
from src.model import (
    detect_hardware,
    load_pretrained_model_and_tokenizer,
    predict_sentences,
    set_reproducible_seed,
)

ProgressCallback = Callable[[str, float], None]


class _ProgressTrainerCallback(TrainerCallback):
    """Bridges Hugging Face Trainer step progress to an optional UI callback."""

    def __init__(self, progress_callback: Optional[ProgressCallback] = None) -> None:
        self.progress_callback = progress_callback

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if self.progress_callback and state.max_steps > 0:
            fraction = min(1.0, state.global_step / state.max_steps)
            self.progress_callback(
                f"Fine-tuning step {state.global_step}/{state.max_steps}",
                0.35 + 0.45 * fraction,
            )


def evaluate_model(
    model: Any,
    test_dataset: Dataset,
    tokenizer: Any,
    device: Optional[str] = None,
    batch_size: int = EVAL_BATCH_SIZE,
    max_length: int = MAX_LENGTH,
) -> Dict[str, Any]:
    """Evaluate a classification model on the test dataset using inference mode."""
    if device is None:
        device = str(next(model.parameters()).device)

    model.eval()
    start_time = time.perf_counter()

    texts: List[str] = list(test_dataset["text"])
    true_labels: List[int] = [int(label) for label in test_dataset["label"]]
    predictions: List[int] = []

    with torch.inference_mode():
        for idx in range(0, len(texts), batch_size):
            batch_texts = texts[idx : idx + batch_size]
            encoded = tokenizer(
                batch_texts,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {key: val.to(device) for key, val in encoded.items()}
            logits = model(**encoded).logits
            batch_preds = torch.argmax(logits, dim=-1).detach().cpu().tolist()
            predictions.extend(int(pred) for pred in batch_preds)

    elapsed = time.perf_counter() - start_time
    accuracy = float(accuracy_score(true_labels, predictions))
    cm = confusion_matrix(true_labels, predictions, labels=[0, 1]).tolist()
    correct_count = int(sum(t == p for t, p in zip(true_labels, predictions)))
    total_count = len(true_labels)
    incorrect_count = total_count - correct_count

    return {
        "accuracy": accuracy,
        "accuracy_percent": round(accuracy * 100.0, 2),
        "correct_predictions": correct_count,
        "incorrect_predictions": incorrect_count,
        "total_samples": total_count,
        "confusion_matrix": cm,
        "eval_elapsed_seconds": round(elapsed, 3),
    }


def fine_tune_model(
    model: Any,
    tokenizer: Any,
    train_dataset: Dataset,
    output_dir: Union[str, Path] = CHECKPOINTS_DIR,
    save_dir: Union[str, Path] = MODEL_SAVE_DIR,
    hardware_info: Optional[Dict[str, Any]] = None,
    num_epochs: int = NUM_TRAIN_EPOCHS,
    learning_rate: float = LEARNING_RATE,
    weight_decay: float = WEIGHT_DECAY,
    seed: int = SEED,
    max_length: int = MAX_LENGTH,
    progress_callback: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    """Fine-tune the provided model instance for 1 epoch using Hugging Face Trainer."""
    set_reproducible_seed(seed)
    if hardware_info is None:
        hardware_info = detect_hardware()

    output_path = Path(output_dir)
    save_path = Path(save_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    save_path.mkdir(parents=True, exist_ok=True)

    tokenized_train = tokenize_dataset(train_dataset, tokenizer, max_length=max_length)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir=str(output_path),
        num_train_epochs=num_epochs,
        per_device_train_batch_size=hardware_info["train_batch_size"],
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        seed=seed,
        data_seed=seed,
        fp16=bool(hardware_info["fp16_supported"]),
        use_cpu=(hardware_info["device"] == "cpu"),
        logging_strategy="steps",
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=1,
        report_to="none",
        dataloader_pin_memory=(hardware_info["device"] == "cuda"),
    )

    callbacks = [_ProgressTrainerCallback(progress_callback)] if progress_callback else []

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        data_collator=data_collator,
        callbacks=callbacks,
    )

    start_time = time.perf_counter()
    train_result = trainer.train()
    elapsed = time.perf_counter() - start_time

    trainer.save_model(str(save_path))
    tokenizer.save_pretrained(str(save_path))

    train_metrics = dict(train_result.metrics) if hasattr(train_result, "metrics") else {}

    return {
        "epochs_completed": float(trainer.state.epoch or num_epochs),
        "global_step": int(trainer.state.global_step),
        "train_loss": round(float(train_result.training_loss), 4),
        "train_elapsed_seconds": round(elapsed, 3),
        "train_samples_per_second": round(
            float(train_metrics.get("train_samples_per_second", 0.0)), 2
        ),
        "batch_size": int(hardware_info["train_batch_size"]),
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "fp16_enabled": bool(hardware_info["fp16_supported"]),
        "saved_model_dir": str(save_path),
    }


def save_metrics(
    metrics: Dict[str, Any],
    metrics_path: Union[str, Path] = METRICS_PATH,
) -> Path:
    """Persist experiment metrics and configuration as formatted JSON."""
    path = Path(metrics_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    return path


def load_metrics(metrics_path: Union[str, Path] = METRICS_PATH) -> Optional[Dict[str, Any]]:
    """Load saved experiment metrics JSON if present."""
    path = Path(metrics_path)
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def run_full_experiment(
    progress_callback: Optional[ProgressCallback] = None,
    save_artifacts: bool = True,
    train_size: int = TRAIN_SAMPLE_SIZE,
    test_size: int = TEST_SAMPLE_SIZE,
    seed: int = SEED,
    save_dir: Union[str, Path] = MODEL_SAVE_DIR,
    output_dir: Union[str, Path] = CHECKPOINTS_DIR,
    metrics_path: Union[str, Path] = METRICS_PATH,
) -> Tuple[Dict[str, Any], Any, Any]:
    """Execute the complete reproducible before-vs-after fine-tuning workflow."""

    def _notify(message: str, progress: float) -> None:
        if progress_callback:
            progress_callback(message, progress)

    _notify("Detecting compute hardware...", 0.05)
    hardware_info = detect_hardware()

    _notify("Loading Rotten Tomatoes dataset subsets...", 0.12)
    train_dataset, test_dataset, label_map = load_rotten_tomatoes_subset(
        train_size=train_size,
        test_size=test_size,
        seed=seed,
    )

    _notify("Initializing pretrained DistilBERT with random classification head...", 0.20)
    model, tokenizer, init_record = load_pretrained_model_and_tokenizer(
        model_name=MODEL_NAME,
        seed=seed,
        device=hardware_info["device"],
    )

    _notify("Running baseline (before-training) evaluation on 300 test examples...", 0.25)
    before_eval = evaluate_model(
        model=model,
        test_dataset=test_dataset,
        tokenizer=tokenizer,
        device=hardware_info["device"],
        batch_size=hardware_info["eval_batch_size"],
    )
    before_demos = predict_sentences(
        model=model,
        tokenizer=tokenizer,
        sentences=DEMO_SENTENCES,
        device=hardware_info["device"],
    )

    _notify("Fine-tuning the same model instance for 1 epoch...", 0.35)
    training_summary = fine_tune_model(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        output_dir=output_dir,
        save_dir=save_dir,
        hardware_info=hardware_info,
        seed=seed,
        progress_callback=progress_callback,
    )

    _notify("Running after-training evaluation on the same 300 test examples...", 0.85)
    after_eval = evaluate_model(
        model=model,
        test_dataset=test_dataset,
        tokenizer=tokenizer,
        device=hardware_info["device"],
        batch_size=hardware_info["eval_batch_size"],
    )
    after_demos = predict_sentences(
        model=model,
        tokenizer=tokenizer,
        sentences=DEMO_SENTENCES,
        device=hardware_info["device"],
    )

    accuracy_improvement = float(after_eval["accuracy"] - before_eval["accuracy"])
    sentence_comparisons = []
    for before_pred, after_pred in zip(before_demos, after_demos):
        sentence_comparisons.append(
            {
                "sentence": before_pred["sentence"],
                "before_sentiment": before_pred["predicted_sentiment"],
                "before_confidence": round(before_pred["confidence"], 4),
                "before_probabilities": before_pred["probabilities"],
                "after_sentiment": after_pred["predicted_sentiment"],
                "after_confidence": round(after_pred["confidence"], 4),
                "after_probabilities": after_pred["probabilities"],
            }
        )

    metrics_payload: Dict[str, Any] = {
        "experiment_metadata": {
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "model_name": MODEL_NAME,
            "dataset_name": "rotten_tomatoes",
            "train_samples": len(train_dataset),
            "test_samples": len(test_dataset),
            "max_length": MAX_LENGTH,
            "num_train_epochs": NUM_TRAIN_EPOCHS,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "seed": seed,
            "label_mapping": {str(k): v for k, v in label_map.items()},
            "same_model_instance_fine_tuned": True,
            "same_test_set_used": True,
        },
        "hardware": hardware_info,
        "model_initialization": init_record,
        "before_training": before_eval,
        "training": training_summary,
        "after_training": after_eval,
        "comparison": {
            "before_accuracy": before_eval["accuracy"],
            "after_accuracy": after_eval["accuracy"],
            "accuracy_improvement": round(accuracy_improvement, 6),
            "accuracy_improvement_percent": round(accuracy_improvement * 100.0, 2),
            "correct_predictions_delta": (
                after_eval["correct_predictions"] - before_eval["correct_predictions"]
            ),
        },
        "demo_sentences": sentence_comparisons,
    }

    if save_artifacts:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        save_metrics(metrics_payload, metrics_path=metrics_path)

    _notify("Experiment complete!", 1.0)
    return metrics_payload, model, tokenizer
