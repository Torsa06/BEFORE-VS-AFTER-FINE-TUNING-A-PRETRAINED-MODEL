"""Central configuration for the DistilBERT before-vs-after fine-tuning experiment."""

from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
OUTPUTS_DIR = BASE_DIR / "outputs"
CHECKPOINTS_DIR = OUTPUTS_DIR / "checkpoints"
MODEL_SAVE_DIR = OUTPUTS_DIR / "fine_tuned_distilbert"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
NOTEBOOK_PATH = BASE_DIR / "notebooks" / "fine_tuning_before_after.ipynb"

# Model and dataset identifiers
MODEL_NAME = "distilbert-base-uncased"
DATASET_NAME = "rotten_tomatoes"
NUM_LABELS = 2

# Consistent label mapping
LABEL_MAP = {0: "negative", 1: "positive"}
LABEL_DISPLAY_MAP = {0: "Negative", 1: "Positive"}
LABEL_TO_ID = {"negative": 0, "positive": 1}

# Exact dataset subset sizes
TRAIN_SAMPLE_SIZE = 1000
TEST_SAMPLE_SIZE = 300

# Tokenization and fine-tuning hyperparameters
MAX_LENGTH = 128
NUM_TRAIN_EPOCHS = 1
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
SEED = 42

# Adaptive batch sizes suitable for ordinary laptops / consumer GPUs
TRAIN_BATCH_SIZE_GPU = 16
TRAIN_BATCH_SIZE_CPU = 8
EVAL_BATCH_SIZE = 32

# Three required demonstration sentences
DEMO_SENTENCES = [
    "A heartwarming film with brilliant acting",
    "A dull and lifeless mess",
    "I wanted to love it, but it fell flat",
]
