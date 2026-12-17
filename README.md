# Before vs After: Fine-Tuning a Pretrained DistilBERT Model

An end-to-end academic Machine Learning project demonstrating **genuine before-vs-after fine-tuning** of [`distilbert-base-uncased`](https://huggingface.co/distilbert-base-uncased) on binary sentiment classification using the [`rotten_tomatoes`](https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes) movie review dataset.

Every metric, confusion matrix, and softmax prediction is produced from **real PyTorch and Hugging Face `Trainer` execution**—never fabricated or hardcoded.

---

## Conceptual Overview

**Workflow:**
`Pretrained DistilBERT` → `Add Classification Head` → `Baseline Evaluation` → `Fine-tuning (1 Epoch)` → `After-training Evaluation`

- **Pre-training** (*Analogy: A graduate develops general knowledge through education*): DistilBERT learns English grammar, context, and semantics from large unlabeled text corpora, but has no task-specific sentiment classifier.
- **Fine-tuning** (*Analogy: The graduate receives job-specific training to become better at a particular role*): We attach a randomly initialized 2-label linear classification head (`negative` / `positive`) and train the **same model instance** for 1 epoch on labeled movie reviews.

---

## Measured Experiment Results

Executed with `seed=42`, `max_length=128`, `num_train_epochs=1`, `learning_rate=2e-5`, `weight_decay=0.01` on `NVIDIA GeForce RTX 4060 Laptop GPU` (`fp16=True`, `batch_size=16`):

| Metric | Before Fine-Tuning (Baseline) | After Fine-Tuning (1 Epoch) | Change |
| --- | ---: | ---: | ---: |
| **Test Accuracy (300 samples)** | **43.33%** | **68.00%** | **+24.67%** |
| **Correct Predictions** | 130 / 300 | 204 / 300 | +74 |
| **Incorrect Predictions** | 170 / 300 | 96 / 300 | -74 |
| **Confusion Matrix `[[TN, FP], [FN, TP]]`** | `[[117, 34], [136, 13]]` | `[[138, 13], [83, 66]]` | — |

> **Note on Rotten Tomatoes Split Ordering:** Raw Hugging Face `rotten_tomatoes` splits store all positive examples (`label=1`) before all negative examples (`label=0`). To ensure both classes are balanced while never mixing splits, each split is deterministically shuffled with `seed=42` before selecting the 1,000 training examples (`512` negative, `488` positive) and 300 test examples (`151` negative, `149` positive). The exact same 300 test examples are evaluated before and after training.

### Three Sentence Demonstrations (Softmax Probabilities)

| Sentence | Before Sentiment (Conf.) | After Sentiment (Conf.) |
| --- | --- | --- |
| `"A heartwarming film with brilliant acting"` | Negative (51.92%) | **Positive (59.78%)** |
| `"A dull and lifeless mess"` | Negative (51.22%) | **Negative (57.05%)** |
| `"I wanted to love it, but it fell flat"` | Negative (50.07%) | **Negative (54.62%)** |

Full raw metrics are persisted in [`artifacts/metrics.json`](artifacts/metrics.json).

---

## Project Structure

```text
distilbert-fine-tuning/
├── app.py                              # Interactive Streamlit academic dashboard
├── config.py                           # Central hyperparameters, paths, and constants
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── .gitignore                          # Excludes venv, caches, checkpoints, saved weights
├── src/
│   ├── __init__.py
│   ├── dataset.py                      # Rotten Tomatoes loading, deterministic subsetting, tokenization
│   ├── model.py                        # Hardware detection, seed control, model loading, softmax inference
│   └── experiment.py                   # Evaluation, 1-epoch Trainer fine-tuning, JSON persistence
├── notebooks/
│   └── fine_tuning_before_after.ipynb  # Standalone executable experiment notebook
├── artifacts/
│   └── metrics.json                    # Saved before-vs-after experiment metrics
├── outputs/                            # Local checkpoints & saved fine-tuned model (gitignored)
└── tests/
    └── test_app.py                     # Automated pytest suite
```

---

## Setup & Installation

### 1. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

*(Optional for NVIDIA CUDA GPUs: install the matching CUDA PyTorch wheel from [pytorch.org](https://pytorch.org/get-started/locally/) before `pip install -r requirements.txt`.)*

---

## Running the Project

### Interactive Streamlit Dashboard
```bash
streamlit run app.py
```
- Displays conceptual explanations, hardware detection (`CUDA` / `MPS` / `CPU`), persisted metrics, interactive comparison charts, confusion matrices, the 3 demo sentences, custom sentence prediction, and downloadable JSON/CSV reports.
- Persists state and loads the saved fine-tuned model from `outputs/fine_tuned_distilbert` so refreshing the page does not retrain.

### Executable Jupyter Notebook
```bash
jupyter notebook notebooks/fine_tuning_before_after.ipynb
```
Or execute non-interactively:
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/fine_tuning_before_after.ipynb
```

### Run Automated Tests
```bash
pytest -v
```

---

## Optional: Running on Google Colab

If your local laptop CPU is slow:
1. Open [Google Colab](https://colab.research.google.com/) and upload `notebooks/fine_tuning_before_after.ipynb` (or clone this repository inside Colab).
2. Switch runtime to **Runtime → Change runtime type → T4 GPU**.
3. Install dependencies (`!pip install -q transformers datasets accelerate scikit-learn matplotlib plotly`) and run all cells.
