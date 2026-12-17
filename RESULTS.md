# Multi-Vector Concurrent Attack Detection — Experimental Results

**Project:** Detecting and Mitigating Concurrent Cyber Attacks in a Virtualized Cloud Testbed  
**Target Labels:** `[DDoS, BruteForce, Web]` (8 binary combinations: `000` Benign through `111` DDoS+BruteForce+Web)  
**Pipelines Executed:**
1. Original `multivector.py` 10-second window Random Forest baseline (`output/`)
2. `train_ft_transformer.py` 272-feature flow-overlay pipeline (`results_ft_transformer/`)
3. `train_window_models.py` unified 10-second window multi-model benchmark (`results_window_pipeline/`)

---

## 1. Environment & Experimental Setup

| Component | Configuration |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5070 Ti (CUDA enabled) |
| Python / Libraries | Python 3.11.9 (`.venv`), PyTorch `2.10.0+cu128`, NumPy `2.4.6`, pandas `3.0.1`, scikit-learn `1.8.0`, PyArrow `23.0.1`, Matplotlib `3.11.2` |
| Random Seed | `42` (original `multivector.py` uses its built-in seeds `0/1/2/3`) |
| Preprocessing (Pipelines 2 & 3) | Fit on train split only: median imputation → signed `log1p` → `StandardScaler` → clip `[-10, 10]` |
| Threshold Tuning | Per-label F1 maximization on validation set over `[0.05, 0.95]` in steps of `0.01` (also evaluated at default `0.50`) |
| Leakage Control | Strict source-flow union-find splitting (Pipeline 2) and source-window 70/15/15 splitting before overlaying (Pipeline 3) — **0 shared source flows or windows across splits** |

---

## 2. Datasets & Preprocessing Summary

### 2.1 Raw Datasets Downloaded

| Dataset | Source | Size | Files | Mapped Valid Flows / Windows |
| --- | --- | --- | --- | --- |
| **CSE-CIC-IDS2018** | AWS S3 (`s3://cse-cic-ids2018/Processed Traffic Data for ML Algorithms/`) | 6.89 GB | 10 CSVs | 15,130,518 valid flows; 3,690 retained 10s windows (`Benign: 1,429`, `DDoS: 709`, `BruteForce: 1,130`, `Web: 422`) |
| **CIC-IDS2017** | Hugging Face (`c01dsnap/CIC-IDS2017`) | 884.6 MB | 8 CSVs | 11,933 retained 50-flow pseudo-windows (`Benign: 5,054`, `DDoS: 2,581`, `BruteForce: 3,562`, `Web: 736`) |

### 2.2 CSE-CIC-IDS2018 Label Mapping Breakdown

| Raw Label | Mapped Class | Flow Count |
| --- | --- | ---: |
| `Benign` | Benign | 13,484,708 |
| `DDOS attack-HOIC` | DDoS | 686,012 |
| `DDoS attacks-LOIC-HTTP` | DDoS | 576,191 |
| `DDOS attack-LOIC-UDP` | DDoS | 1,730 |
| `FTP-BruteForce` | BruteForce | 193,360 |
| `SSH-Bruteforce` | BruteForce | 187,589 |
| `Brute Force -Web` | Web | 611 |
| `Brute Force -XSS` | Web | 230 |
| `SQL Injection` | Web | 87 |
| **Total Mapped** | **Benign / DDoS / BruteForce / Web** | **13,484,708 / 1,263,933 / 380,949 / 928** |

*(DoS, Bot, Infilteration, PortScan, and Heartbleed flows are dropped per project specification.)*

### 2.3 Built Parquet Datasets for Pipeline 2 (`build_ft_parquets.py`)

- **Base features kept:** 68 numeric CICFlowMeter features (dropped 8 all-zero columns: `Bwd PSH Flags`, `Bwd URG Flags`, `Fwd Byts/b Avg`, `Fwd Pkts/b Avg`, `Fwd Blk Rate Avg`, `Bwd Byts/b Avg`, `Bwd Pkts/b Avg`, `Bwd Blk Rate Avg`).
- **Engineered features:** `68 × 4 = 272` (`mean`, `min`, `max`, `absdiff`).
- `datasets/Single_Attacks_and_Benign.parquet`: `(150,928, 69)` — 50,000 Benign, 50,000 DDoS, 50,000 BruteForce, all 928 Web.
- `paired_datasets/all_paired_attacks.parquet`: `(1,350, 277)` — 450 rows per attack pair (`DDoS+BruteForce`, `DDoS+Web`, `BruteForce+Web`).
- `paired_datasets/BruteForce_DDoS_Web_triple.parquet`: `(450, 278)` — 450 triple rows (`DDoS+BruteForce+Web`).

---

## 3. Pipeline 1 — Original `multivector.py` Baseline (`output/`)

Ran `python allfiles/multivector.py --data data/cse-cic-ids2018 --test-data data/cic-ids2017 --out output` (Random Forest, 100 trees, 63 window features, 70/30 source-window split; runtime `1m 46s`).

| Evaluation Setting | DDoS F1 | BruteForce F1 | Web F1 | Exact-Match |
| --- | ---: | ---: | ---: | ---: |
| Trained on all combinations (CSE-CIC-IDS2018) | 0.999 | 0.999 | 0.714 | 0.747 |
| Trained single, tested combined (CSE-CIC-IDS2018) | 0.961 | 0.533 | 0.001 | 0.000 |
| External test (CIC-IDS2017) | 0.001 | 0.000 | 0.593 | 0.140 |

---

## 4. Pipeline 2 — FT-Transformer 272-Feature Flow-Overlay Pipeline (`results_ft_transformer/`)

Ran `python train_ft_transformer.py` (runtime `1m 08s`; FT-Transformer GPU training time `51.7s`).  
- **Alignment check:** Passed on 50 pair rows.
- **Leakage check:** Passed — 0 source flows shared across splits.
- **FT-Transformer architecture & training:** 135,619 parameters (`d_token=64`, `n_heads=4`, `n_layers=3`, `dropout=0.1`, `AdamW lr=3e-4`, `ReduceLROnPlateau`), trained 95 epochs with early stopping, best validation BCE loss **`0.0093`** at epoch **80** (train BCE `0.0060`).

### 4.1 Split Distribution (3,600 Total Rows: 2,520 Train / 542 Val / 538 Test)

| Combination | Train | Val | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| Benign (`000`) | 315 | 68 | 67 | 450 |
| Web (`001`) | 315 | 68 | 67 | 450 |
| BruteForce (`010`) | 315 | 68 | 67 | 450 |
| BruteForce+Web (`011`) | 309 | 73 | 68 | 450 |
| DDoS (`100`) | 315 | 68 | 67 | 450 |
| DDoS+Web (`101`) | 320 | 61 | 69 | 450 |
| DDoS+BruteForce (`110`) | 324 | 61 | 65 | 450 |
| DDoS+BruteForce+Web (`111`) | 307 | 75 | 68 | 450 |
| **Total** | **2,520** | **542** | **538** | **3,600** |

### 4.2 Overall Test Set Comparison (`n = 538`)

| Model | Threshold | Macro F1 | Micro F1 | Samples F1* | Exact Match | Hamming Loss | Jaccard* | Macro PR-AUC | Macro ROC-AUC | Combo Macro F1 | Any-Attack F1 | False Alarm Rate | Missed Attack Rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HistGradientBoosting | tuned | 1.0000 | 1.0000 | 0.8755 | 1.0000 | 0.0000 | 0.8755 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 |
| HistGradientBoosting | 0.50 | 1.0000 | 1.0000 | 0.8755 | 1.0000 | 0.0000 | 0.8755 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 |
| FT-Transformer | tuned | 0.9988 | 0.9988 | 0.8755 | 0.9963 | 0.0012 | 0.8755 | 1.0000 | 1.0000 | 0.9963 | 0.9979 | 0.0299 | 0.0000 |
| FT-Transformer | 0.50 | 0.9988 | 0.9988 | 0.8736 | 0.9963 | 0.0012 | 0.8736 | 1.0000 | 1.0000 | 0.9963 | 0.9979 | 0.0149 | 0.0021 |

*\*Note: `samples_f1` and `jaccard_samples` cap at `1 - 67/538 = 0.8755` because scikit-learn assigns `0.0` (with `zero_division=0`) to correctly predicted all-zero Benign `[0, 0, 0]` rows.*

### 4.3 Per-Label Test Metrics (Tuned Validation Thresholds)

| Model | Label | Precision | Recall | F1 | ROC-AUC | PR-AUC | Support | Threshold |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HistGradientBoosting | DDoS | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 269 | 0.50 |
| HistGradientBoosting | BruteForce | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 268 | 0.50 |
| HistGradientBoosting | Web | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 272 | 0.50 |
| FT-Transformer | DDoS | 0.9926 | 1.0000 | 0.9963 | 1.0000 | 1.0000 | 269 | 0.16 |
| FT-Transformer | BruteForce | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 268 | 0.50 |
| FT-Transformer | Web | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 272 | 0.50 |

### 4.4 Per-Combination 8-Way Classification Breakdown (Tuned)

| Combination | Support | HGB Prec / Rec / F1 | FT-Transformer Prec / Rec / F1 |
| --- | ---: | --- | --- |
| Benign | 67 | `1.0000 / 1.0000 / 1.0000` | `1.0000 / 0.9701 / 0.9848` |
| Web | 67 | `1.0000 / 1.0000 / 1.0000` | `1.0000 / 1.0000 / 1.0000` |
| BruteForce | 67 | `1.0000 / 1.0000 / 1.0000` | `1.0000 / 1.0000 / 1.0000` |
| BruteForce+Web | 68 | `1.0000 / 1.0000 / 1.0000` | `1.0000 / 1.0000 / 1.0000` |
| DDoS | 67 | `1.0000 / 1.0000 / 1.0000` | `0.9710 / 1.0000 / 0.9853` |
| DDoS+Web | 69 | `1.0000 / 1.0000 / 1.0000` | `1.0000 / 1.0000 / 1.0000` |
| DDoS+BruteForce | 65 | `1.0000 / 1.0000 / 1.0000` | `1.0000 / 1.0000 / 1.0000` |
| DDoS+BruteForce+Web | 68 | `1.0000 / 1.0000 / 1.0000` | `1.0000 / 1.0000 / 1.0000` |
| **Accuracy / Macro F1** | **538** | **`1.0000 / 1.0000`** | **`0.9963 / 0.9963`** |

*(FT-Transformer misclassified only 2 Benign rows as DDoS at tuned threshold `0.16`.)*

---

## 5. Pipeline 3 — Unified 10-Second Window Multi-Model Comparison (`results_window_pipeline/`)

Ran `python train_window_models.py` (total runtime `2m 50s`, 63 window features).

- **CSE-CIC-IDS2018 source windows (0 shared across splits):**
  - Train (70%): `Benign=1,000`, `DDoS=496`, `BruteForce=791`, `Web=295` → synthesized `16,000` windows (`2,000 × 8 combos`)
  - Val (15%): `Benign=214`, `DDoS=106`, `BruteForce=170`, `Web=63` → synthesized `4,000` windows (`500 × 8 combos`)
  - Test (15%): `Benign=215`, `DDoS=107`, `BruteForce=169`, `Web=64` → synthesized `4,000` windows (`500 × 8 combos`)
- **CIC-IDS2017 external test windows:** `Benign=5,054`, `DDoS=2,581`, `BruteForce=3,562`, `Web=736` → synthesized `4,000` windows (`500 × 8 combos`).
- **Training times (all-combos):** RandomForest (200 trees) `1.1s` · HistGradientBoosting `4.0s` · FT-Transformer (108,867 params, CUDA) `34.9s` (early stop epoch 29, best val BCE `0.1611` at epoch 14). Single-only FT-Transformer: `17.2s`.

---

### 5.1 Benchmark A — In-Distribution CSE-CIC-IDS2018 (All 8 Combinations, `n = 4,000`)

#### Overall Comparison

| Model | Threshold | Macro F1 | Micro F1 | Samples F1 | Exact Match | Hamming Loss | Jaccard | Macro PR-AUC | Macro ROC-AUC | Combo Macro F1 | Any-Attack F1 | False Alarm Rate | Missed Attack Rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RandomForest | tuned | 0.9043 | 0.9113 | 0.7810 | 0.7472 | 0.0854 | 0.7507 | 0.9506 | 0.9353 | 0.7439 | 0.9680 | 0.1540 | 0.0414 |
| RandomForest | 0.50 | 0.9038 | 0.9107 | 0.7802 | 0.7465 | 0.0859 | 0.7499 | 0.9506 | 0.9353 | 0.7431 | 0.9680 | 0.1540 | 0.0414 |
| HistGradientBoosting | tuned | **0.9095** | 0.9117 | **0.7818** | 0.7402 | 0.0872 | 0.7503 | **0.9566** | **0.9435** | 0.7398 | 0.9676 | 0.1760 | **0.0391** |
| HistGradientBoosting | 0.50 | 0.9060 | **0.9136** | 0.7771 | **0.7528** | **0.0828** | 0.7477 | **0.9566** | **0.9435** | **0.7489** | 0.9664 | 0.1160 | 0.0494 |
| FT-Transformer | tuned | 0.9057 | 0.9098 | 0.7707 | 0.7368 | 0.0882 | 0.7385 | 0.9460 | 0.9329 | 0.7336 | 0.9671 | 0.1000 | 0.0503 |
| FT-Transformer | 0.50 | 0.8984 | 0.9091 | 0.7671 | 0.7430 | 0.0862 | 0.7367 | 0.9460 | 0.9329 | 0.7365 | 0.9645 | **0.0800** | 0.0580 |

#### Per-Label Metrics (Tuned Validation Thresholds)

| Model | Label | Precision | Recall | F1 | ROC-AUC | PR-AUC | Support | Threshold |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RandomForest | DDoS | 0.9990 | 0.9910 | 0.9950 | 0.9987 | 0.9989 | 2,000 | 0.35 |
| RandomForest | BruteForce | 0.9950 | 1.0000 | 0.9975 | 1.0000 | 1.0000 | 2,000 | 0.56 |
| RandomForest | Web | 0.8223 | 0.6410 | 0.7204 | 0.8073 | 0.8529 | 2,000 | 0.50 |
| HistGradientBoosting | DDoS | 0.9960 | 0.9920 | 0.9940 | 0.9981 | 0.9986 | 2,000 | 0.50 |
| HistGradientBoosting | BruteForce | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 2,000 | 0.50 |
| HistGradientBoosting | Web | 0.7643 | 0.7070 | 0.7345 | 0.8326 | 0.8711 | 2,000 | 0.37 |
| FT-Transformer | DDoS | 0.9935 | 0.9920 | 0.9927 | 0.9978 | 0.9985 | 2,000 | 0.33 |
| FT-Transformer | BruteForce | 0.9985 | 1.0000 | 0.9993 | 0.9999 | 0.9999 | 2,000 | 0.50 |
| FT-Transformer | Web | 0.7801 | 0.6775 | 0.7252 | 0.8012 | 0.8396 | 2,000 | 0.36 |

#### Per-Combination 8-Way F1 Comparison (Tuned, `500` support each)

| Combination | RandomForest F1 (P / R) | HistGradientBoosting F1 (P / R) | FT-Transformer F1 (P / R) |
| --- | --- | --- | --- |
| Benign | 0.7921 (`0.7447 / 0.8460`) | 0.7855 (`0.7505 / 0.8240`) | **0.7993** (`0.7188 / 0.9000`) |
| Web | 0.7580 (`0.8157 / 0.7080`) | **0.7613** (`0.8027 / 0.7240`) | 0.7417 (`0.8706 / 0.6460`) |
| BruteForce | **0.7941** (`0.6974 / 0.9220`) | 0.7649 (`0.7245 / 0.8100`) | 0.7882 (`0.6963 / 0.9080`) |
| BruteForce+Web | 0.7222 (`0.8725 / 0.6160`) | **0.7376** (`0.7795 / 0.7000`) | 0.7119 (`0.8588 / 0.6080`) |
| DDoS | **0.7616** (`0.6859 / 0.8560`) | 0.7295 (`0.7032 / 0.7580`) | 0.6609 (`0.7238 / 0.6080`) |
| DDoS+Web | 0.6944 (`0.8242 / 0.6000`) | 0.7034 (`0.7332 / 0.6760`) | **0.7148** (`0.6655 / 0.7720`) |
| DDoS+BruteForce | 0.7371 (`0.6820 / 0.8020`) | 0.7198 (`0.7177 / 0.7220`) | **0.7437** (`0.7009 / 0.7920`) |
| DDoS+BruteForce+Web | 0.6916 (`0.7696 / 0.6280`) | **0.7159** (`0.7239 / 0.7080`) | 0.7082 (`0.7639 / 0.6600`) |
| **8-Way Accuracy / Macro F1** | **`0.7472 / 0.7439`** | **`0.7402 / 0.7398`** | **`0.7368 / 0.7336`** |

---

### 5.2 Benchmark B — Single-to-Combined Generalization (`Train Single+Benign = 8,000`, `Val = 2,000`, `Combined Test = 2,000`)

Directly evaluates the project documentation's core research gap: training **only** on `000, 100, 010, 001` and testing **only** on unseen multi-vector attacks (`110, 101, 011, 111`).

#### Overall Comparison

| Model | Threshold | Macro F1 | Micro F1 | Samples F1 | Exact Match | Hamming Loss | Jaccard | Macro PR-AUC | Macro ROC-AUC | Combo Macro F1 | Any-Attack F1 | Missed Attack Rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RandomForest | tuned | 0.4919 | 0.5900 | 0.5914 | 0.0000 | 0.4362 | 0.4345 | 0.9336 | 0.8282 | 0.0000 | 0.9699 | 0.0585 |
| RandomForest | 0.50 | 0.4894 | 0.5856 | 0.5855 | 0.0000 | 0.4395 | 0.4302 | 0.9336 | 0.8282 | 0.0000 | 0.9645 | 0.0685 |
| HistGradientBoosting | tuned | **0.7271** | **0.8218** | **0.8045** | **0.3225** | **0.2268** | **0.6994** | **0.9751** | **0.9264** | **0.3007** | **0.9997** | **0.0005** |
| HistGradientBoosting | 0.50 | 0.7177 | 0.8183 | 0.8010 | 0.3100 | 0.2307 | 0.6940 | **0.9751** | **0.9264** | 0.2789 | **0.9997** | **0.0005** |
| FT-Transformer | tuned | 0.5078 | 0.6156 | 0.6250 | 0.0010 | 0.4165 | 0.4586 | 0.9491 | 0.8925 | 0.0020 | **0.9997** | **0.0005** |
| FT-Transformer | 0.50 | 0.5115 | 0.6207 | 0.6288 | 0.0070 | 0.4125 | 0.4636 | 0.9491 | 0.8925 | 0.0133 | **0.9997** | **0.0005** |

#### Per-Label Metrics (Single-Val Tuned Thresholds)

| Model | Label | Precision | Recall | F1 | ROC-AUC | PR-AUC | Support | Threshold |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RandomForest | DDoS | 1.0000 | 0.8947 | 0.9444 | 0.9979 | 0.9991 | 1,500 | 0.43 |
| RandomForest | BruteForce | 1.0000 | 0.3593 | 0.5287 | 0.9991 | 0.9997 | 1,500 | 0.50 |
| RandomForest | Web | 1.0000 | 0.0013 | 0.0027 | 0.4876 | 0.8021 | 1,500 | 0.49 |
| HistGradientBoosting | DDoS | 1.0000 | 0.9900 | 0.9950 | 0.9980 | 0.9994 | 1,500 | 0.80 |
| HistGradientBoosting | BruteForce | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1,500 | 0.50 |
| HistGradientBoosting | Web | 1.0000 | 0.1027 | 0.1862 | 0.7812 | 0.9258 | 1,500 | 0.43 |
| FT-Transformer | DDoS | 1.0000 | 0.9633 | 0.9813 | 0.9979 | 0.9994 | 1,500 | 0.71 |
| FT-Transformer | BruteForce | 1.0000 | 0.3693 | 0.5394 | 0.9978 | 0.9993 | 1,500 | 0.59 |
| FT-Transformer | Web | 1.0000 | 0.0013 | 0.0027 | 0.6817 | 0.8487 | 1,500 | 0.60 |

#### Combined-Class Recall & F1 Breakdown (`500` support each)

| Unseen Combination | RandomForest F1 (Rec) | HistGradientBoosting F1 (Rec) | FT-Transformer F1 (Rec) |
| --- | --- | --- | --- |
| BruteForce+Web (`011`) | 0.0000 (`0.0000`) | **0.3355** (`0.2020`, P=`0.9902`) | 0.0000 (`0.0000`) |
| DDoS+Web (`101`) | 0.0000 (`0.0000`) | **0.0806** (`0.0420`, P=`1.0000`) | 0.0000 (`0.0000`) |
| DDoS+BruteForce (`110`) | 0.0000 (`0.0000`) | **0.6772** (`0.9880`, P=`0.5151`) | 0.0080 (`0.0040`, P=`1.0000`) |
| DDoS+BruteForce+Web (`111`) | 0.0000 (`0.0000`) | **0.1096** (`0.0580`, P=`1.0000`) | 0.0000 (`0.0000`) |

---

### 5.3 Benchmark C — External Cross-Dataset Test on CIC-IDS2017 (`n = 4,000`, using 2018 Thresholds)

#### Overall Comparison

| Model | Threshold | Macro F1 | Micro F1 | Samples F1 | Exact Match | Hamming Loss | Jaccard | Macro PR-AUC | Macro ROC-AUC | Combo Macro F1 | Any-Attack F1 | False Alarm Rate | Missed Attack Rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RandomForest | tuned | **0.2124** | **0.3510** | **0.2676** | 0.1455 | 0.4841 | **0.2149** | **0.7466** | 0.7414 | **0.0671** | **0.8446** | 0.4480 | **0.2223** |
| RandomForest | 0.50 | 0.2117 | 0.3507 | 0.2672 | 0.1452 | 0.4842 | 0.2146 | **0.7466** | 0.7414 | 0.0665 | 0.8444 | 0.4480 | 0.2226 |
| HistGradientBoosting | tuned | 0.2065 | 0.3354 | 0.2552 | 0.1405 | 0.4874 | 0.2072 | 0.7363 | **0.7784** | 0.0597 | 0.8055 | 0.5180 | 0.2757 |
| HistGradientBoosting | 0.50 | 0.1738 | 0.2499 | 0.1673 | **0.1472** | 0.4837 | 0.1360 | 0.7363 | **0.7784** | 0.0583 | 0.6155 | 0.2480 | 0.5397 |
| FT-Transformer | tuned | 0.1264 | 0.1370 | 0.0781 | 0.1420 | **0.4810** | 0.0640 | 0.6952 | 0.6720 | 0.0624 | 0.2994 | 0.0780 | 0.8220 |
| FT-Transformer | 0.50 | 0.0754 | 0.0767 | 0.0412 | 0.1332 | 0.4857 | 0.0333 | 0.6952 | 0.6720 | 0.0478 | 0.1525 | **0.0280** | 0.9171 |

#### Per-Label Metrics (Using 2018 Tuned Thresholds)

| Model | Label | Precision | Recall | F1 | ROC-AUC | PR-AUC | Support | Threshold |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RandomForest | DDoS | 0.5000 | 0.0015 | 0.0030 | 0.8968 | 0.8772 | 2,000 | 0.35 |
| RandomForest | BruteForce | 0.0000 | 0.0000 | 0.0000 | 0.7367 | 0.7515 | 2,000 | 0.56 |
| RandomForest | Web | 0.5324 | 0.7840 | 0.6342 | 0.5907 | 0.6112 | 2,000 | 0.50 |
| HistGradientBoosting | DDoS | 0.7500 | 0.0030 | 0.0060 | **0.9488** | 0.8729 | 2,000 | 0.50 |
| HistGradientBoosting | BruteForce | 0.0000 | 0.0000 | 0.0000 | **0.8091** | **0.7556** | 2,000 | 0.50 |
| HistGradientBoosting | Web | 0.5263 | 0.7350 | 0.6134 | 0.5773 | 0.5803 | 2,000 | 0.37 |
| FT-Transformer | DDoS | 0.9524 | 0.0200 | 0.0392 | 0.8125 | 0.8293 | 2,000 | 0.33 |
| FT-Transformer | BruteForce | 0.8721 | 0.0375 | 0.0719 | 0.6618 | 0.7006 | 2,000 | 0.50 |
| FT-Transformer | Web | 0.6125 | 0.1715 | 0.2680 | 0.5417 | 0.5557 | 2,000 | 0.36 |

---

## 6. Key Findings & Paper Notes

1. **Flow-Overlay (272 features) vs. 10-Second Background Windows (63 features):**
   - On 272-feature flow-level overlays without benign background traffic (Pipeline 2), both HistGradientBoosting (`1.0000` exact-match) and FT-Transformer (`0.9963` exact-match, `0.9988` macro F1) cleanly separate all 8 combinations under strict zero-leakage source-flow splits.
   - In realistic 10-second windows mixed with benign background traffic (Pipeline 3), all three models achieve near-perfect **DDoS** (`0.993–0.995` F1) and **BruteForce** (`0.998–1.000` F1), while **Web** (`0.720–0.735` F1) is the primary bottleneck due to low traffic volume and limited source data (928 flows / 422 windows in CSE-CIC-IDS2018).
   - **FT-Transformer** delivered the **lowest false alarm rate** on benign traffic in 10s windows (`8.0%` at `0.50` and `10.0%` tuned vs. `11.6%–17.6%` for tree ensembles).

2. **Why Independent Binary Models Outperform Joint Multi-Output Models on Single-to-Combined Generalization:**
   - When trained strictly on benign + single attacks, **HistGradientBoosting** (`MultiOutputClassifier` fitting 3 independent binary classifiers) retained **`0.9950` DDoS F1**, **`1.0000` BruteForce F1**, **`0.9880` DDoS+BruteForce exact recall**, **`0.3225` exact-match**, and **`0.9751` macro PR-AUC** on unseen combined attacks.
   - By contrast, native multi-output **RandomForest** (`0.0000` exact-match) and shared-encoder **FT-Transformer** (`0.0010` exact-match) collapsed at threshold despite strong ranking (`0.934–0.949` macro PR-AUC) because shared tree splits / `[CLS]` representations implicitly learned negative label correlations ("single attacks are mutually exclusive") from single-only training data.

3. **Cross-Dataset Transfer (CSE-CIC-IDS2018 → CIC-IDS2017):**
   - Models retain strong ranking ability on CIC-IDS2017 (**DDoS ROC-AUC `0.9488`** and **BruteForce ROC-AUC `0.8091`** for HistGradientBoosting; **macro PR-AUC `0.695–0.747`**), but thresholded recall collapses (`exact-match 0.141–0.147`).
   - This directly confirms the limitation documented in `Multi-vector attack detection project documentation.md`: CIC-IDS2017 CSVs lack timestamps and are grouped into 50-flow pseudo-windows rather than 10-second windows, shifting `n_flows` and `sum_*` feature scales well below the 2018 training thresholds.

4. **Methodological Limitations to State Explicitly:**
   - All multi-vector samples are synthetic feature/window overlays of independent flows, not real simultaneous captures.
   - CSE-CIC-IDS2018 contains only 928 Web flows, so Web-involving combinations reuse Web flows within a split (never across splits), making Web metrics higher-variance.

---

## 7. Saved Artifacts & File Index

### Scripts
- `download_datasets.py` — Parallel HTTP-Range downloader for CSE-CIC-IDS2018 (AWS S3) and CIC-IDS2017 (Hugging Face)
- `build_ft_parquets.py` — Builds the 68-feature source, paired, and triple parquet datasets from CSE-CIC-IDS2018
- `train_ft_transformer.py` — Runnable script from `train_ft_transformer.md`
- `train_window_models.py` — Unified 3-model × 3-benchmark 10-second window evaluation pipeline
- `allfiles/multivector.py` — Original Random Forest baseline script

### Generated Outputs
- **`output/`**: `model.joblib`, `synthetic_train.csv`, `synthetic_test.csv`
- **`datasets/` & `paired_datasets/`**: `Single_Attacks_and_Benign.parquet`, `all_paired_attacks.parquet`, `BruteForce_DDoS_Web_triple.parquet`
- **`results_ft_transformer/`**:
  - Models & data: `ft_transformer.pt`, `preprocessing.npz`, `training_dataset_8combos.parquet`
  - Metrics: `model_comparison.csv`, `metrics.json`, `history.json`, `test_per_label_{FT-Transformer,HistGradientBoosting}.csv`, `test_combo_report_{FT-Transformer,HistGradientBoosting}.txt`
  - Plots: `training_curve.png`, `confusion_FT-Transformer.png`, `confusion_HistGradientBoosting.png`
- **`results_window_pipeline/`**:
  - Models: `rf_all.joblib`, `hgb_all.joblib`, `ft_transformer_all.pt`, `ft_transformer_single.pt`, `preprocessing_all.npz`
  - Metrics: `metrics_all.json`, `history_all.json`, `model_comparison_2018.csv`, `model_comparison_single2combined.csv`, `model_comparison_2017.csv`, `{2018,s2c,2017}_per_label_*.csv`, `{2018,s2c,2017}_combo_report_*.txt`
  - Plots: `model_comparison_bar.png`, `training_curve_all.png`, `training_curve_single.png`, `confusion_{2018,s2c,2017}_{RandomForest,HistGradientBoosting,FT-Transformer}.png`
