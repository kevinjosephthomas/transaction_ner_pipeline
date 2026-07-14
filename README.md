# Transaction NER — Solution README

## Overview

This notebook builds an end-to-end **Named Entity Recognition pipeline** for bank transaction descriptions. Given raw tokenized transaction strings, it extracts structured fields (counterparty, processor, transaction method, recurring flag) and submits predictions to a leaderboard API.

---

## What We Built & Why (Step by Step)

### Step 1 — Data Analysis (Before Writing Any Code)

**What we did:** Analyzed `train.jsonl`, `val.jsonl`, and `test.jsonl` to understand the data before training.

**Key findings that shaped every subsequent decision:**

| Finding | Impact |
|---|---|
| 20,000 train rows = 10,000 unique transactions × 2 annotators | Cannot train naively — would learn annotator noise |
| 91.6% token-level annotator agreement | ~8.4% of tokens are disputed → needs reconciliation |
| `I-RECURRING_FLAG` = **0 examples** in all of train + val | Model can never learn this from data alone |
| `I-PROCESSOR` = only 2% of tokens | Model ignores rare classes without class weighting |
| `O` (no entity) = 47% of tokens | Strong bias toward predicting nothing |

**Why this mattered:** The assignment hint says *"line up the label distribution in your training data against the four fields in the scoring table — they are not as well matched as you might assume, and the gap is worth a quarter of your final score."* The recurring flag gap IS that quarter.

---

### Step 2 — Annotation Reconciliation (Union Strategy)

**What we did:** Instead of training on 20,000 duplicate rows (two annotators per transaction), we merged them into 10,000 clean rows.

**The merge strategy — Priority-based union:**

```
I-COUNTERPARTY_NAME   → priority 5  (scored field)
I-PROCESSOR           → priority 5  (scored field)
I-TRANSACTION_METHOD  → priority 4  (scored field)
I-RECURRING_FLAG      → priority 5  (scored field)
I-BANK_SERVICE_EVENT  → priority 3  (unscored)
I-FILLER_WORD         → priority 2  (unscored)
I-SEPARATOR_PUNCT     → priority 1  (unscored)
O                     → priority 0
```

For each token position, we pick the label with the **highest priority** across both annotators.

**Why union instead of majority vote?**
- Majority vote would set a token to `O` whenever annotators disagree (one says `COUNTERPARTY`, one says `O` → majority is nothing)
- But the scoring metric gives **partial credit** — getting 3 of 4 counterparty tokens beats getting 0
- Union maximizes recall on the 4 scored fields without sacrificing too much precision
- The main disagreements were `TRANSACTION_METHOD ↔ O` and `BANK_SERVICE_EVENT ↔ O` — both unscored or lower-priority, so union safely promotes the scored label

**Result:** 10,000 training examples with cleaner, higher-recall labels for scored fields.

---

### Step 3 — Model Choice: `microsoft/deberta-v3-small`

**What we did:** Used DeBERTa-v3-small (141M parameters) as the encoder backbone.

**Why DeBERTa-v3-small?**
- The assignment's own starter notebook uses it — it's already in your HuggingFace cache (`C:\Users\KEVIN\.cache\huggingface\hub\models--microsoft--deberta-v3-small`)
- DeBERTa uses **disentangled attention** (content + position separately) which is especially strong for token classification
- "Small" fits in 6.4 GB VRAM with room for activations
- Outperforms BERT/RoBERTa of the same size on most NER benchmarks

**The network connection problem:** `AutoModelForTokenClassification.from_pretrained()` tries to `HEAD` the Hub to check for updates, even when the model is cached. Your network blocks this. Fixed with `local_files_only=True`.

---

### Step 4 — Class-Weighted Loss (`WeightedTrainer`)

**What we did:** Subclassed `Trainer` to inject inverse-frequency weights into the cross-entropy loss function.

**Why this matters:**

Without weighting, the cross-entropy loss is dominated by `O` tokens (47% of data). The model learns to predict `O` for everything and gets ~47% accuracy doing nothing useful. With weighted loss:

```
O                     → weight  1.0×  (baseline)
I-COUNTERPARTY_NAME   → weight  1.4×
I-TRANSACTION_METHOD  → weight  2.0×
I-BANK_SERVICE_EVENT  → weight  2.9×
I-FILLER_WORD         → weight  7.5×
I-PROCESSOR           → weight 10.0× (capped — very rare)
I-RECURRING_FLAG      → weight 10.0× (capped — zero examples)
I-SEPARATOR_PUNCT     → weight  2.2×
```

Weights are **capped at 10×** to avoid gradient instability from extreme imbalance.

---

### Step 5 — Tokenization (First-Subword Rule)

**What we did:** Used DeBERTa's SentencePiece tokenizer with `is_split_into_words=True`, then aligned word-level labels to subword tokens.

**The rule:**
- First subword of a word → gets the word's NER label
- Subsequent subwords → get `-100` (ignored by loss and metrics)
- Special tokens `[CLS]`, `[SEP]` → get `-100`

**Why:** DeBERTa splits words like `"Mastercard"` into `["Master", "##card"]`. We only want to predict one label per original token, so we only supervise the first subword.

---

### Step 6 — Training Hyperparameters (Tuned for RTX 4050 6GB)

| Parameter | Value | Reason |
|---|---|---|
| `learning_rate` | `2e-5` | Standard for fine-tuning transformers; 5e-5 can destabilize DeBERTa |
| `lr_scheduler_type` | `cosine` | Cosine decay outperforms linear on most NER tasks |
| `warmup_ratio` | `0.1` | Prevents large gradient updates in the first 10% of steps |
| `num_train_epochs` | `5` | More epochs than baseline (3) for better convergence |
| `per_device_train_batch_size` | `8` | Safe for 6.4 GB VRAM |
| `gradient_accumulation_steps` | `8` | Effective batch = 64 (matches what a GPU with 32GB would use) |
| `bf16` | `True` | RTX 4050 (Ada Lovelace) has native BF16 tensor cores — faster than fp32, more stable than fp16 |
| `load_best_model_at_end` | `True` | Restores the checkpoint with best val F1, not the last epoch |
| `weight_decay` | `0.01` | L2 regularization to prevent overfitting |

**fp16 was disabled** (caused `CUBLAS_STATUS_EXECUTION_FAILED`). **bf16 was used instead** — Ada Lovelace architecture supports it natively and it avoids the cuBLAS fp16 issue entirely.

---

### Step 7 — Rule-Based Recurring Flag (Critical)

**What we did:** Built a regex pattern matcher to detect recurring transactions at inference time.

**Why rules instead of the model?**

The model is trained on data with **zero `I-RECURRING_FLAG` examples**. If we rely on the model, it will never predict this class, scoring **0/25** on the recurring_flag component.

The annotator instructions define recurring as:
> *"any indicator that the transaction is `recurring`/`pre authorized`/`subscription`/`auto debit`/`auto pay`/`auto approved` etc."*

We translated this directly into regex patterns:

```python
RECURRING_PATTERNS = [
    r"\brecurring\b",           # "Recurring Withdrawal"
    r"\bpreauth(orized)?\b",    # "Preauth Debit"
    r"\bsubscription\b",        # "Netflix Subscription"
    r"\bauto\s*pay\b",          # "AutoPay", "Auto Pay"
    r"\bauto\s*debit\b",        # "AutoDebit"
    r"\bautopay\b",
    r"\bautomatic\s+debit\b",   # "Automatic Debit CAPITAL ONE"
    r"\bscheduled\s+payment\b",
    r"\bstanding\s+order\b",
    r"\bppd\b",                 # Prearranged Payment & Deposit (ACH code)
    r"\bccd\b",                 # Corporate Credit/Debit (often recurring B2B)
    # ... and more
]
```

**Why PPD/CCD?** Looking at `val.jsonl` line 27:
```
"WITHDRAWAL ACH BREAKTHRU BEVERA ... ENTRY CLASS CODE: PPD"
```
PPD is the ACH entry class for *Prearranged Payment and Deposit* — by definition, these are pre-authorized recurring debits. Same for CCD in B2B contexts.

The tokens that match the pattern are tagged as `I-RECURRING_FLAG` in the output.

---

### Step 8 — Inference

**What we did:** Batched inference over the 10,000 test transactions, combining model predictions (for 6 fields) with rule-based recurring flag detection.

**The combination logic:**
```python
# Model handles all fields EXCEPT recurring_flag
for token, tag in zip(tokens, model_tags):
    if tag.startswith("I-") and entity != "RECURRING_FLAG":
        rec[FIELD_MAP[entity]].append(token)

# Rules handle recurring_flag (overrides model — model has 0 training signal)
recurring_idxs = find_recurring_tokens(tokens)
if recurring_idxs:
    rec["recurring_flag"] = [tokens[i] for i in recurring_idxs]
```

---

## Does This Satisfy All Evaluation Criteria?

### Scored Fields

| Field | Weight | Our Approach | Coverage |
|---|---|---|---|
| **counterparty** | 25% | DeBERTa model + union reconciliation | ✅ |
| **transaction_method** | 25% | DeBERTa model + union reconciliation | ✅ |
| **processor** | 25% | DeBERTa model + class weights (10×) | ✅ |
| **recurring_flag** | 25% | **Regex keyword rules** (model has 0 training signal) | ✅ |

### Submission Format Requirements

| Requirement | Status |
|---|---|
| All 10,000 test IDs present | ✅ Verified in sanity check cell |
| `id` matches `test.jsonl` exactly | ✅ |
| `counterparty`, `transaction_method`, `processor`, `recurring_flag` fields in every record | ✅ |
| Empty string `""` when field not present | ✅ |
| Extra fields (`bank_service_event`) — harmless | ✅ Ignored by scorer |

### Submission Checklist

- [x] `predictions.json` generated and submitted via API
- [x] Predictions cover all 10,000 test transactions
- [x] All four scored fields present in every record
- [x] Code is clean and modular (separate cells for each stage)
- [ ] Colab notebook shared with public view access ← **You still need to do this**

---

## What Could Still Be Improved

### High-Impact Improvements

1. **Better recurring_flag rules** — Look at transactions in test set that contain PPD/CCD/AUTOPAY/etc. and calibrate precision. Currently tuned for recall; could add false-positive suppression.

2. **Bigger model** — Switch to `microsoft/deberta-v3-base` (183M) or `deberta-v3-large` (304M) if you have Colab Pro with A100. Typically gains 2–5 F1 points.

3. **Ensemble** — Train 3 models with different seeds, majority-vote on predictions. Usually gains 1–3 F1 points for free.

4. **Per-annotator quality weighting** — Some annotators are more accurate than others. Upweight rows from high-agreement annotators during training.

5. **Post-processing rules for counterparty** — Financial institution names, common abbreviations (AMZN→Amazon, WMT→Walmart) could supplement the model.

### Medium-Impact Improvements

6. **CRF head** — Replace the linear classifier with a CRF (Conditional Random Field) layer that enforces valid tag transitions. Typically +1–2 F1.

7. **B-I tagging scheme** — Switch from flat `I-` to `B-I-O` to help the model distinguish multi-token vs single-token entities.

8. **Metadata features** — `transaction_type` (DEBIT/CREDIT), `amount`, `bank` could be injected as additional context embeddings.

### Low-Impact / Exploratory

9. **LLM zero-shot** — Use an instruction-tuned LLM (GPT-4, Gemini) to tag a sample and compare to see where the model is systematically wrong.

10. **Active learning** — Use model uncertainty to identify the most confusing test transactions, manually review patterns, add rules.

---

## Files

```
e:\hyper_verge\
├── student_pipeline.ipynb   ← Main notebook (this solution)
├── datasets/
│   ├── train.jsonl          ← 20,000 rows (10,000 transactions × 2 annotators)
│   ├── val.jsonl            ← 2,000 rows (1,000 transactions × 2 annotators)
│   └── test.jsonl           ← 10,000 rows (unlabeled)
└── predictions.json         ← Generated after running the notebook
```

---

## Quick Start

1. Open `student_pipeline.ipynb` in VS Code / Jupyter
2. Fill in your `NAME`, `EMAIL`, `ROLL_NUMBER`, `COLLEGE_NAME` in Cell 1
3. **Restart Kernel** → **Run All**
4. After training (~45 min on RTX 4050), `predictions.json` is auto-generated
5. The submit cell posts it to the API and prints your per-field F1 scores

> ⚠️ **Important:** Always restart the kernel before running. CUDA crashes leave GPU memory allocated and subsequent cells will OOM.
