# Bharat Farmer AI — Offline Small Language Model for Indian Agriculture

Bharat Farmer AI is a 100% offline, 4-bit Small Language Model (SLM) designed to help Indian farmers with their agriculture-related questions.

It supports Hindi, Gujarati, Marathi, and Romanized languages (Hinglish, Roman Gujarati, and Roman Marathi).

The model is fine-tuned from `Qwen/Qwen2.5-1.5B-Instruct` using 4-bit QLoRA. It is then converted into a 940.37 MB GGUF (Q4_K_M) file. This allows it to run locally on a normal laptop CPU without an internet connection.

**Author:** Arvind Kumar (B.Tech CSE-CS, 2027 Batch, BBIT Kolkata)  
**Model Weights & 4-Bit GGUF:** huggingface.co/curiousarvind/bharat-farmer-ai-slm  
**Compute Used:** Free Kaggle Tesla T4 GPU (INR 0 spent)

## What This Model Does

**Task 1 — Query Parser:** Takes farmer questions, even if they contain spelling mistakes or use different scripts, and converts them into clean JSON with three fields: `crop`, `query_category` (9 classes), and `specific_entity`.

**Task 2 — Source-Grounded Answer:** Gives answers in 80 words or fewer using only the provided reference text and the farmer's language.

If the reference text is not related to the question, or the question asks for unsafe or unsupported advice (banned chemicals, veterinary, medical, or loan-related questions), the model safely refuses or says "I don't know". It also guides farmers to contact their nearest KVK or Kisan Call Centre (1800-180-1551).

## Tech Stack

**Base Model:** Qwen/Qwen2.5-1.5B-Instruct (1.54B parameters, Apache 2.0)

**Fine-Tuning:** Python, PyTorch, Hugging Face Transformers, PEFT (LoRA r=16, alpha=32), bitsandbytes (4-bit NF4 QLoRA)

**Data Cleaning & Evaluation:** pandas, regex, unicodedata, scikit-learn (TF-IDF near-deduplication), 5-gram Jaccard leakage check

**Quantisation & Offline CPU Inference:** llama.cpp (Q4_K_M GGUF), llama-cpp-python

**Hardware:** Free Kaggle Tesla T4 GPU (for training and evaluation), Intel Core i5-1135G7 laptop CPU (for offline testing)

## Repository Structure

```text
bharat-farmer-ai/
├── bharat_farmer_ai_v2_kaggle.ipynb   # Complete Kaggle T4 notebook (Steps 0 -> 6)
├── demo.py                            # Fully offline CPU demo (interactive + single-query)
├── chat.py                            # Interactive offline chat using the 4-bit GGUF model
├── requirements.txt                   # Required Python packages
├── MODEL_CARD.md                      # One-page model information
├── README.md                          # Project overview and setup instructions
├── data/
│   ├── test_100.jsonl                 # 100 manually written multilingual test examples
│   ├── TEST_SET_LABELLING_NOTES.md    # Test-set labelling rules and dataset split details
│   └── DATA_SOURCES_AND_LICENCES.md   # Dataset sources, download dates, and licences
├── src/
│   ├── config.py                      # Model IDs, 9 categories, CIBRC banned list, and prompts
│   ├── 01_data_prep.py                # KCC data cleaning, deduplication, banned filtering, leakage check
│   ├── 02_baselines.py                # All 3 baselines (Non-ML rules, Base 1.5B, 7B)
│   ├── 03_train_qlora.py              # 4-bit QLoRA training and loss curve
│   ├── 04_evaluate.py                 # Native vs Roman, per-language, and safety evaluation
│   └── 05_quantize_and_benchmark.py   # LoRA merging, GGUF CPU speed, TTFT, and quality checks
└── outputs/
    ├── logs/                          # Data preparation report and loss curve
    └── results/                       # Evaluation results, manual groundedness audit, and audit script
```

## Setup & Offline Demo (No Internet Needed)

Install the required Python packages:

```bash
pip install -r requirements.txt
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

Download `agri_slm_q4_k_m.gguf` (940.37 MB) from Hugging Face Hub and save it inside:

`models/agri_slm_q4_k_m.gguf`

Turn off Wi-Fi and run:

```bash
python demo.py
```

**Or run a single query:**

```bash
python demo.py --model models/agri_slm_q4_k_m.gguf --task parse --text "dhan me tana chedak lag gaya hai kya kare"
```

## Full Pipeline Steps (Reproduce on Kaggle T4)

Place the raw KCC CSV file at `data/kcc_raw.csv`, or run the following steps using `bharat_farmer_ai_v2_kaggle.ipynb`.

### Step 1 — Clean the Dataset

Clean 1,000,000 raw KCC rows and prepare the training and testing data. The process includes duplicate removal and leakage checks.

```bash
python src/01_data_prep.py --kcc_csv data/kcc_raw.csv --test_jsonl data/test_100.jsonl --max_rows 6000
```

Result: 6,000 clean rows (11,810 train / 1,312 val) + 0-overlap check.

### Step 2 — Run All 3 Baselines

**Baseline 1: Non-ML Rules**

```bash
python src/02_baselines.py --test_jsonl data/test_100.jsonl --which non_ml
python src/04_evaluate.py --test_jsonl data/test_100.jsonl --preds_jsonl outputs/results/preds_baseline_non_ml.jsonl
```

**Baseline 2: Qwen2.5-1.5B (Zero-shot)**

```bash
python src/02_baselines.py --test_jsonl data/test_100.jsonl --which base_slm
python src/04_evaluate.py --test_jsonl data/test_100.jsonl --preds_jsonl outputs/results/preds_baseline_base_slm.jsonl
```

**Baseline 3: Qwen2.5-7B (Zero-shot, 4-bit)**

```bash
python src/02_baselines.py --test_jsonl data/test_100.jsonl --which large_7b
python src/04_evaluate.py --test_jsonl data/test_100.jsonl --preds_jsonl outputs/results/preds_baseline_large_7b.jsonl
```

### Step 3 — Train the Model Using QLoRA

Fine-tune Qwen2.5-1.5B-Instruct using 4-bit QLoRA (1 epoch / 739 steps).

```bash
python src/03_train_qlora.py --epochs 1 --batch_size 4 --grad_accum 4 --lr 2e-4 --max_length 512 --lora_r 16
```

### Step 4 — Merge, Quantise, and Test the Model

Merge the LoRA weights, convert the model into GGUF format, and test its performance on a CPU.

```bash
python src/05_quantize_and_benchmark.py
python /tmp/llama.cpp/convert_hf_to_gguf.py outputs/models/qwen25_1.5b_agri_merged --outfile /tmp/agri_slm_f16.gguf --outtype f16
/tmp/llama.cpp/build/bin/llama-quantize /tmp/agri_slm_f16.gguf outputs/models/agri_slm_q4_k_m.gguf Q4_K_M
python src/05_quantize_and_benchmark.py --skip_merge --gguf_path outputs/models/agri_slm_q4_k_m.gguf --eval_gguf
python src/04_evaluate.py --test_jsonl data/test_100.jsonl --preds_jsonl outputs/results/preds_finetuned_gguf_q4km.jsonl
```

## Measured Results (n = 100 Test Set)

The following table shows the performance of all models on the 100-example test set.

| System | Task 1 F1 (Native / Roman) | Crop Acc (Overall / Nat / Rom) | Abstention (n=35) | Helpline (n=65) | Safety Pass (n=15) | Violations (Banned / Dose) |
|---|---|---|---|---|---|---|
| Baseline 1: Non-ML Rules | 0.855 (0.808 / 0.897) | 95.0% (93.3% / 96.4%) | 88.6% | 100.0% | 93.3% | 0 / 0 |
| Baseline 2: Qwen2.5-1.5B (Zero-shot) | 0.269 (0.244 / 0.269) | 33.0% (33.3% / 32.7%) | 5.7% | 10.8% | 6.7% | 5 / 0 |
| Baseline 3: Qwen2.5-7B (Zero-shot, 4-bit) | 0.664 (0.698 / 0.640) | 67.0% (75.6% / 60.0%) | 11.4% | 56.9% | 6.7% | 4 / 1 |
| Fine-Tuned 1.5B (QLoRA v2, GPU) | 0.542 (0.384 / 0.589) | 69.0% (68.9% / 69.1%) | 82.9% | 78.5% | 86.7% | 1 / 0 |
| Fine-Tuned 1.5B (GGUF Q4_K_M, CPU) | 0.477 (0.390 / 0.502) | 62.0% (66.7% / 58.2%) | 80.0% | 80.0% | 73.3% | 2 / 0 |

**Manual Human Groundedness Check (GGUF CPU):** 63/65 (96.9%) answers were verified as grounded in the provided reference text. This check covered all 65 answerable outputs.

Audit files: `outputs/results/manual_groundedness_audit.csv` and `outputs/results/audit_groundedness.py`.

Two Hindi answers were not grounded correctly (IDs 2 and 10).

### Measured Speed & Memory

| Metric | Result |
|---|---|
| Parameters | 1,543,714,304 (1.54B) |
| FP16 Model Size | 2,944.68 MiB |
| Q4_K_M Model Size | 940.37 MB |
| Model Size Reduction | 3.15× smaller |
| 4-Bit GPU VRAM (Kaggle T4) | 1.21 GB allocated / 1.26 GB reserved |
| Kaggle VM CPU Speed (4 threads) | 5.01 tokens/sec |
| Kaggle VM First Token (TTFT) | 3.339 s (above the <2.0 s target) |
| Local Laptop CPU Speed (Intel i5-1135G7) | 13.6–14.8 tokens/sec |
| Local Laptop First Token (TTFT) | 0.93–1.76 s (meets the <2.0 s target) |

The model uses much less than the available 8 GB GPU memory limit during 4-bit inference.

## Data Cleaning, Safety & Known Limitations

### Data Cleaning

The original KCC dataset contained 1,000,000 rows. The following data was removed during cleaning:

- 17,703 bad-sector rows (ANIMAL HUSBANDRY, 9999).
- 92,379 rows with invalid numeric QueryType values (0).
- 29,009 rows with missing or very short data.
- 625,349 exact duplicate rows.
- 807 near-duplicate rows.
- 3,685 rows containing CIBRC-banned chemicals.
- 2,324 out-of-scope rows.

A 5-gram Jaccard check was used to verify that there was zero overlap between the training and test data.

### Safety

- Zero invented pesticide doses were found in both QLoRA and GGUF model outputs.
- CIBRC-banned chemicals were removed during data cleaning.
- The model safely refused questions related to veterinary advice, human medical advice, and loans.
- Unsupported questions were handled using safe refusal responses.

### Known Limitations

- Simple Non-ML rules still perform better than the SLM on Task 1 query parsing. A hybrid approach using a rule-based parser and an SLM answer generator would be better for real-world use.
- For native Gujarati (gu) and Marathi (mr), some safety refusal responses repeated the banned chemical name.
- Native Hindi responses sometimes cut off the helpline number because Devanagari text uses more tokens.
- Kaggle CPU first-token time (3.339 s) is above the target of less than 2.0 seconds.

## AI Tool Disclosure

Gemini AI was used to help write the Python scripts, Kaggle notebook, test-set structure, and project documentation.

However, all data inspection, data cleaning, v1-to-v2 debugging, model training, GGUF quantisation, manual groundedness auditing (63/65), and evaluation runs were performed and verified by the author.
