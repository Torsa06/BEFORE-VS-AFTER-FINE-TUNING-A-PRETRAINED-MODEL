"""Shared package exports for the DistilBERT before-vs-after fine-tuning project."""

from src.dataset import load_rotten_tomatoes_subset, tokenize_dataset
from src.experiment import (
    evaluate_model,
    fine_tune_model,
    load_metrics,
    run_full_experiment,
    save_metrics,
)
from src.model import (
    detect_hardware,
    load_pretrained_model_and_tokenizer,
    load_saved_model_and_tokenizer,
    predict_sentences,
    set_reproducible_seed,
)

__all__ = [
    "detect_hardware",
    "evaluate_model",
    "fine_tune_model",
    "load_metrics",
    "load_pretrained_model_and_tokenizer",
    "load_rotten_tomatoes_subset",
    "load_saved_model_and_tokenizer",
    "predict_sentences",
    "run_full_experiment",
    "save_metrics",
    "set_reproducible_seed",
    "tokenize_dataset",
]
