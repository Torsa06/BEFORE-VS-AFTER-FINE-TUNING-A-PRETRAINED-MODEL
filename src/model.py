"""Model initialization, hardware detection, seed control, and inference helpers."""

from datetime import datetime, timezone
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    set_seed as hf_set_seed,
)

from config import (
    EVAL_BATCH_SIZE,
    LABEL_DISPLAY_MAP,
    LABEL_MAP,
    LABEL_TO_ID,
    MAX_LENGTH,
    MODEL_NAME,
    MODEL_SAVE_DIR,
    NUM_LABELS,
    SEED,
    TRAIN_BATCH_SIZE_CPU,
    TRAIN_BATCH_SIZE_GPU,
)


def set_reproducible_seed(seed: int = SEED) -> None:
    """Set deterministic seeds across Python, NumPy, PyTorch, and Transformers."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    hf_set_seed(seed)


def detect_hardware() -> Dict[str, Any]:
    """Detect available compute device (CUDA, Apple MPS, or CPU) and precision support."""
    cuda_available = torch.cuda.is_available()
    mps_available = bool(
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    )

    if cuda_available:
        device = "cuda"
        device_name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        vram_gb = round(props.total_memory / (1024**3), 2)
        fp16_supported = True
        train_batch_size = TRAIN_BATCH_SIZE_GPU
    elif mps_available:
        device = "mps"
        device_name = "Apple Silicon (MPS)"
        vram_gb = None
        # Trainer fp16 flag is CUDA-only in Hugging Face Transformers
        fp16_supported = False
        train_batch_size = TRAIN_BATCH_SIZE_GPU
    else:
        device = "cpu"
        device_name = "CPU"
        vram_gb = None
        fp16_supported = False
        train_batch_size = TRAIN_BATCH_SIZE_CPU

    return {
        "device": device,
        "device_name": device_name,
        "vram_gb": vram_gb,
        "cuda_available": cuda_available,
        "mps_available": mps_available,
        "fp16_supported": fp16_supported,
        "train_batch_size": train_batch_size,
        "eval_batch_size": EVAL_BATCH_SIZE,
        "torch_version": torch.__version__,
    }


def load_pretrained_model_and_tokenizer(
    model_name: str = MODEL_NAME,
    num_labels: int = NUM_LABELS,
    seed: int = SEED,
    device: Optional[str] = None,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Load pretrained DistilBERT with a newly randomly initialized classification head."""
    set_reproducible_seed(seed)
    if device is None:
        device = detect_hardware()["device"]

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            id2label=LABEL_MAP,
            label2id=LABEL_TO_ID,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load pretrained model '{model_name}'. "
            "Check network access or Hugging Face local cache."
        ) from exc

    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    init_record = {
        "model_name": model_name,
        "num_labels": num_labels,
        "seed": seed,
        "device": device,
        "classification_head_status": "randomly_initialized",
        "label_mapping": {str(k): v for k, v in LABEL_MAP.items()},
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "initialized_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    return model, tokenizer, init_record


def load_saved_model_and_tokenizer(
    model_dir: Union[str, Path] = MODEL_SAVE_DIR,
    device: Optional[str] = None,
) -> Tuple[Any, Any]:
    """Load a locally saved fine-tuned model and tokenizer without retraining."""
    model_path = Path(model_dir)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model directory not found: {model_path}. Run fine-tuning first."
        )

    if device is None:
        device = detect_hardware()["device"]

    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
    model.to(device)
    model.eval()
    return model, tokenizer


def predict_sentences(
    model: Any,
    tokenizer: Any,
    sentences: List[str],
    device: Optional[str] = None,
    max_length: int = MAX_LENGTH,
) -> List[Dict[str, Any]]:
    """Run inference on a list of sentences using actual softmax probabilities."""
    if not sentences:
        return []

    if device is None:
        device = str(next(model.parameters()).device)

    model.eval()
    inputs = tokenizer(
        sentences,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt",
    )
    inputs = {key: val.to(device) for key, val in inputs.items()}

    with torch.inference_mode():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1).detach().cpu().numpy()

    predictions: List[Dict[str, Any]] = []
    for sentence, prob_row in zip(sentences, probs):
        pred_id = int(np.argmax(prob_row))
        confidence = float(prob_row[pred_id])
        predictions.append(
            {
                "sentence": sentence,
                "predicted_label_id": pred_id,
                "predicted_sentiment": LABEL_DISPLAY_MAP[pred_id],
                "confidence": confidence,
                "probabilities": {
                    "negative": float(prob_row[0]),
                    "positive": float(prob_row[1]),
                },
            }
        )

    return predictions
