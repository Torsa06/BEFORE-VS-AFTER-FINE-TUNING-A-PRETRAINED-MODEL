"""Dataset loading, subsetting, validation, and tokenization utilities."""

from typing import Any, Dict, Optional, Tuple

from datasets import Dataset, load_dataset

from config import (
    DATASET_NAME,
    LABEL_MAP,
    MAX_LENGTH,
    SEED,
    TEST_SAMPLE_SIZE,
    TRAIN_SAMPLE_SIZE,
)


def load_rotten_tomatoes_subset(
    train_size: int = TRAIN_SAMPLE_SIZE,
    test_size: int = TEST_SAMPLE_SIZE,
    seed: int = SEED,
    cache_dir: Optional[str] = None,
) -> Tuple[Dataset, Dataset, Dict[int, str]]:
    """Load Rotten Tomatoes and select exact, balanced, disjoint train/test subsets.

    Note: The raw Hugging Face `rotten_tomatoes` splits store all positive reviews
    before all negative reviews. Each split is shuffled independently with `seed`
    before taking the leading `train_size` / `test_size` examples so both classes
    are represented without ever mixing train and test splits.

    Args:
        train_size: Number of examples to take from the shuffled train split.
        test_size: Number of examples to take from the shuffled test split.
        seed: Deterministic seed used to shuffle each split independently.
        cache_dir: Optional Hugging Face datasets cache directory.

    Returns:
        Tuple of (train_dataset, test_dataset, label_map).
    """
    candidate_ids = [DATASET_NAME]
    if DATASET_NAME == "rotten_tomatoes":
        candidate_ids = ["cornell-movie-review-data/rotten_tomatoes", DATASET_NAME]

    raw_datasets = None
    last_exc: Optional[Exception] = None
    for dataset_id in candidate_ids:
        try:
            raw_datasets = load_dataset(dataset_id, cache_dir=cache_dir)
            break
        except Exception as exc:
            last_exc = exc

    if raw_datasets is None:
        raise RuntimeError(
            f"Failed to load dataset '{DATASET_NAME}'. "
            "Check your internet connection or Hugging Face cache."
        ) from last_exc

    train_split = raw_datasets["train"]
    test_split = raw_datasets["test"]

    if train_size > len(train_split) or test_size > len(test_split):
        raise ValueError(
            f"Requested sizes (train={train_size}, test={test_size}) exceed "
            f"available split sizes (train={len(train_split)}, test={len(test_split)})."
        )

    # Validate label feature mapping if present
    label_feature = train_split.features.get("label")
    if hasattr(label_feature, "names") and label_feature.names is not None:
        names = list(label_feature.names)
        if names != ["neg", "pos"] and names != ["negative", "positive"]:
            raise ValueError(f"Unexpected dataset label names: {names}")

    train_subset = train_split.shuffle(seed=seed).select(range(train_size))
    test_subset = test_split.shuffle(seed=seed).select(range(test_size))

    return train_subset, test_subset, dict(LABEL_MAP)


def tokenize_dataset(
    dataset: Dataset,
    tokenizer: Any,
    max_length: int = MAX_LENGTH,
) -> Dataset:
    """Tokenize a dataset split using the provided DistilBERT tokenizer.

    Args:
        dataset: Hugging Face Dataset containing 'text' and 'label' columns.
        tokenizer: Pretrained Hugging Face tokenizer.
        max_length: Maximum sequence length for truncation.

    Returns:
        Tokenized Dataset formatted with input_ids, attention_mask, and labels.
    """

    def _tokenize_batch(batch: Dict[str, Any]) -> Dict[str, Any]:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
        )

    tokenized = dataset.map(
        _tokenize_batch,
        batched=True,
        remove_columns=["text"],
    )
    tokenized = tokenized.rename_column("label", "labels")
    return tokenized
