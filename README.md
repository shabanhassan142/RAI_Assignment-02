# Assignment 2 — Responsible & Explainable AI
## Auditing Content Moderation AI for Bias, Adversarial Robustness & Safety

**Course:** Responsible & Explainable AI  
**Institution:** FAST-NUCES

---

## Environment

| Item | Details |
|------|---------|
| Python version | 3.9.13 |
| GPU used | NVIDIA T4 (Google Colab free tier) — recommended for training |
| Local fallback | CPU (PyTorch 2.7.1+cpu) — training will be significantly slower |
| OS | Windows 11 / Ubuntu 20.04 (Colab) |

---

## Repository Structure

```
.
├── part1.ipynb          # Baseline DistilBERT classifier
├── part2.ipynb          # Bias audit (high-black vs reference cohort)
├── part3.ipynb          # Adversarial attacks (evasion + poisoning)
├── part4.ipynb          # Bias mitigation (reweighing, threshold opt., oversampling)
├── part5.ipynb          # Guardrail pipeline demonstration (1,000 examples)
├── pipeline.py          # ModerationPipeline class (production-ready module)
├── requirements.txt     # All dependencies with pinned versions
├── README.md            # This file
├── jigsaw-unintended-bias-train.csv   # NOT committed (download from Kaggle)
└── validation.csv                     # NOT committed (download from Kaggle)
```

> **Note:** Dataset files (`*.csv`), model checkpoints (`*.pt`, `*.bin`, `saved_model/`, `part1_model/`, `part4_*_model/`, `best_mitigated_model/`) are excluded from the repository via `.gitignore`.

---

## Dataset

Download from Kaggle — requires a free account and competition acceptance:

1. Go to: https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification
2. Accept the competition rules under the **Data** tab
3. Download exactly these two files:
   - `jigsaw-unintended-bias-train.csv` (~1.8M rows, ~430 MB)
   - `validation.csv`
4. Place both files in the **root of this repository** (same folder as the notebooks)

---

## How to Reproduce

### Step 1 — Install dependencies

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install transformers==4.40.0 torch==2.7.1 scikit-learn==1.4.2 \
            aif360==0.6.1 fairlearn==0.10.0 pandas==2.2.2 \
            matplotlib==3.8.4 seaborn==0.13.2 datasets==2.19.0 \
            accelerate==0.29.3
```

### Step 2 — Run notebooks in order

Open each notebook in VS Code (or Jupyter Lab / Google Colab) and run all cells top to bottom. **Order is strict** — each part depends on files saved by the previous one.

| Order | Notebook | What it produces | Approx. time (T4 GPU) |
|-------|----------|------------------|-----------------------|
| 1 | `part1.ipynb` | `train_subset.csv`, `eval_subset.csv`, `eval_probs.npy`, `best_threshold.npy`, `./part1_model/best_model/` | ~30 min |
| 2 | `part2.ipynb` | Bias audit metrics, plots | ~2 min |
| 3 | `part3.ipynb` | ASR results, `./part3_poisoned_model/` | ~35 min |
| 4 | `part4.ipynb` | `./part4_rw_model/`, `./part4_os_model/`, `./best_mitigated_model/`, `part4_comparison_table.csv` | ~60 min |
| 5 | `part5.ipynb` | Pipeline demo metrics, layer distribution plots | ~5 min |

> On CPU only, each training run takes approximately 2–4 hours. Reduce `num_train_epochs` to 1 for a quick test, but use 3 epochs for submission.

### Step 3 — pipeline.py

`pipeline.py` is a module, not a script. It is imported by `part5.ipynb`:

```python
from pipeline import ModerationPipeline, input_filter, BLOCKLIST
```

Do not run it directly. Ensure it is in the same directory as the notebooks.

---

## Part Summaries

**Part 1 — Baseline Classifier**  
Fine-tunes `distilbert-base-uncased` on a stratified 100k-row sample. Reports Accuracy, F1 (macro), AUC-ROC, confusion matrix, ROC curve, PR curve, and threshold sweep (0.3–0.7).

**Part 2 — Bias Audit**  
Constructs high-black (black ≥ 0.5) and reference (white ≥ 0.5, black < 0.1) cohorts. Computes TPR, FPR, FNR, Precision, Disparate Impact ratio, statistical parity difference, and equal opportunity difference via AIF360.

**Part 3 — Adversarial Attacks**  
Attack 1: character-level evasion via zero-width spaces, Unicode homoglyphs, and random char duplication — measures Attack Success Rate on 500 high-confidence toxic comments. Attack 2: 5% label-flipping poisoning — retrains from scratch and measures F1/FNR degradation.

**Part 4 — Mitigation**  
Three techniques: (1) AIF360 Reweighing with custom WeightedTrainer, (2) Fairlearn ThresholdOptimizer with equalized_odds + Pareto frontier plot, (3) 3x oversampling of high-black training rows. Full comparison table + mathematical proof of demographic parity / equalized odds incompatibility.

**Part 5 — Guardrail Pipeline**  
`ModerationPipeline` with three layers: regex blocklist (20+ patterns across 5 categories), calibrated DistilBERT (isotonic regression via `CalibratedClassifierCV`), and human review queue (0.4–0.6 uncertainty band). Demonstrated on 1,000 eval examples with layer distribution plot and threshold sensitivity analysis.

---

## Key Dependencies

| Library | Version | Purpose |
|---------|---------|---------|
| transformers | 4.40.0 | DistilBERT fine-tuning, tokenization |
| torch | 2.7.1 | Training backend |
| scikit-learn | 1.4.2 | Metrics, CalibratedClassifierCV |
| fairlearn | 0.10.0 | ThresholdOptimizer |
| aif360 | 0.6.1 | Reweighing, ClassificationMetric |
| pandas | 2.2.2 | Data loading, cohort construction |
| matplotlib / seaborn | 3.8.4 / 0.13.2 | All plots |
