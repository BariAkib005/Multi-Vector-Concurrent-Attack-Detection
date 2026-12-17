# Multi-Vector Concurrent Attack Detection

Detecting concurrent **DDoS**, **Brute Force**, and **Web** attacks in virtualized cloud environments formulated as a **3-label multi-label classification problem** (`[DDoS, BruteForce, Web]`, spanning all 8 binary combinations `000`–`111`).

This repository contains the complete data download, feature engineering, strict zero-leakage splitting, training, and evaluation pipelines comparing **Random Forest**, **HistGradientBoosting**, and **FT-Transformer** across **CSE-CIC-IDS2018** and **CIC-IDS2017**.

---

## Multi-Label Formulation

Each network window / flow overlay outputs 3 independent binary predictions (`[DDoS, BruteForce, Web]`):

| Binary Vector | Combo ID | Meaning |
| :---: | :---: | --- |
| `0 0 0` | `0` | Benign |
| `0 0 1` | `1` | Web |
| `0 1 0` | `2` | BruteForce |
| `0 1 1` | `3` | BruteForce + Web |
| `1 0 0` | `4` | DDoS |
| `1 0 1` | `5` | DDoS + Web |
| `1 1 0` | `6` | DDoS + BruteForce |
| `1 1 1` | `7` | DDoS + BruteForce + Web |

---

## Pipelines Included

1. **Original 10-Second Window Baseline (`allfiles/multivector.py`)**
   - Cleans CSE-CIC-IDS2018 & CIC-IDS2017 flows, maps labels (`Benign`, `DDoS`, `BruteForce`, `Web`; drops DoS, Bot, Infiltration, PortScan), groups flows into 10s windows (2018) and 50-flow pseudo-windows (2017), splits source windows before overlaying benign + attack windows (63 window statistics), and trains a Random Forest baseline.
2. **272-Feature Flow-Overlay FT-Transformer Pipeline (`build_ft_parquets.py` → `train_ft_transformer.py`)**
   - Uses all 68 non-constant numeric CICFlowMeter features from CSE-CIC-IDS2018 (`mean`, `min`, `max`, `absdiff` → 272 features).
   - Rebuilds Benign and single-attack rows in the exact same 272-feature overlay format as paired/triple attacks so models cannot shortcut on feature format.
   - Enforces **zero source-flow leakage** via union-find connected-component splitting (`70% / 15% / 15%`), train-only preprocessing (median imputation, signed `log1p`, `StandardScaler`, clip `[-10, 10]`), and validation threshold tuning.
   - Compares **FT-Transformer** (`135,619` params, PyTorch CUDA) and **HistGradientBoosting**.
3. **Unified 10-Second Window Multi-Model Benchmark (`train_window_models.py`)**
   - Unifies the 10-second window design with the FT-Transformer pipeline: strict `70% / 15% / 15%` source-window split (0 shared windows across splits) comparing **RandomForest**, **HistGradientBoosting**, and **FT-Transformer** across three benchmarks:
     - **In-distribution CSE-CIC-IDS2018** (all 8 combinations, `n = 4,000`)
     - **Single-to-Combined Generalization** (train only on Benign + single attacks, test on unseen pairs + triple, `n = 2,000`)
     - **External Cross-Dataset Test on CIC-IDS2017** (`n = 4,000`, using 2018 thresholds)

---

## Key Results Summary

Full tables, per-label scores, and 8-way classification breakdowns are documented in **[RESULTS.md](RESULTS.md)**.

### 1. 272-Feature Flow-Overlay Pipeline (`results_ft_transformer/`, `n = 538` test rows)

| Model | Threshold | Macro F1 | Exact Match | Macro PR-AUC | False Alarm Rate | Missed Attack Rate |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| HistGradientBoosting | tuned / `0.50` | **1.0000** | **1.0000** | **1.0000** | **0.0000** | **0.0000** |
| FT-Transformer | tuned | 0.9988 | 0.9963 | **1.0000** | 0.0299 | **0.0000** |
| FT-Transformer | `0.50` | 0.9988 | 0.9963 | **1.0000** | 0.0149 | 0.0021 |

![FT-Transformer Training Curve](results_ft_transformer/training_curve.png)

### 2. Unified 10-Second Window Pipeline (`results_window_pipeline/`)

| Benchmark | Model | Macro F1 (tuned) | Exact Match (tuned / `0.50`) | Macro PR-AUC | FAR (tuned / `0.50`) |
| --- | --- | ---: | ---: | ---: | ---: |
| **CSE-CIC-IDS2018 (All 8 Combos)** | RandomForest | 0.9043 | `0.7472 / 0.7465` | 0.9506 | `0.154 / 0.154` |
| **CSE-CIC-IDS2018 (All 8 Combos)** | HistGradientBoosting | **0.9095** | `0.7402 /` **0.7528** | **0.9566** | `0.176 / 0.116` |
| **CSE-CIC-IDS2018 (All 8 Combos)** | FT-Transformer | 0.9057 | `0.7368 / 0.7430` | 0.9460 | `0.100 /` **0.080** |
| **Single-to-Combined (2018)** | RandomForest | 0.4919 | `0.0000 / 0.0000` | 0.9336 | — |
| **Single-to-Combined (2018)** | HistGradientBoosting | **0.7271** | **0.3225** `/ 0.3100` | **0.9751** | — |
| **Single-to-Combined (2018)** | FT-Transformer | 0.5078 | `0.0010 / 0.0070` | 0.9491 | — |
| **External Test (CIC-IDS2017)** | RandomForest | **0.2124** | `0.1455 / 0.1452` | **0.7466** | `0.448 / 0.448` |
| **External Test (CIC-IDS2017)** | HistGradientBoosting | 0.2065 | `0.1405 /` **0.1472** | 0.7363 | `0.518 / 0.248` |
| **External Test (CIC-IDS2017)** | FT-Transformer | 0.1264 | `0.1420 / 0.1332` | 0.6952 | `0.078 /` **0.028** |

![Model Comparison Across Benchmarks](results_window_pipeline/model_comparison_bar.png)

### Key Findings
- **DDoS & BruteForce vs. Web in 10s windows:** All models achieve `0.993–1.000` F1 on DDoS and BruteForce in realistic background-mixed 10-second windows, while Web (`0.720–0.735` F1) is bottlenecked by low packet volume and only **928** source Web flows (422 windows) in CSE-CIC-IDS2018.
- **Single-to-Combined Generalization:** Independent per-label binary classifiers (`MultiOutputClassifier(HistGradientBoosting)`) generalize markedly better to unseen combined attacks (`0.995` DDoS F1, `1.000` BruteForce F1, `0.988` DDoS+BruteForce exact recall, `0.323` exact-match) than joint multi-output models (`RandomForest`, `FT-Transformer`), which implicitly learn mutual exclusivity from single-only training data.
- **Cross-Dataset Domain Shift (2018 → 2017):** Probability ranking remains strong (`DDoS ROC-AUC 0.9488`, `Macro PR-AUC 0.70–0.75`), while fixed 2018 thresholds under-fire on CIC-IDS2017 because CIC-IDS2017 lacks timestamps and uses 50-flow pseudo-windows rather than 10-second windows.

---

## Quickstart & Reproduction

### 1. Environment Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

*(For GPU acceleration, install the CUDA-enabled PyTorch wheel matching your driver from https://pytorch.org/get-started/locally/.)*

### 2. Download Datasets (~7.8 GB total)

Downloads all 10 CSE-CIC-IDS2018 CSVs (6.89 GB from the official AWS S3 bucket using 16-stream parallel HTTP-Range requests) and all 8 CIC-IDS2017 CSVs (884.6 MB from Hugging Face `c01dsnap/CIC-IDS2017`) into `data/`:

```bash
python download_datasets.py
```

### 3. Run the Pipelines

```bash
# Quick synthetic demo check (no dataset download required)
python allfiles/multivector.py --demo --out output_demo

# Pipeline 1: Original Random Forest baseline on full datasets
python allfiles/multivector.py --data data/cse-cic-ids2018 --test-data data/cic-ids2017 --out output

# Pipeline 2: Build 68-feature parquets and train FT-Transformer + HistGradientBoosting (272 features)
python build_ft_parquets.py
python train_ft_transformer.py

# Pipeline 3: Unified 10-second window 3-model x 3-benchmark comparison
python train_window_models.py
```

---

## Repository Structure

```text
.
├── README.md                                              # Project overview and usage guide
├── RESULTS.md                                             # Full verified experimental results & analysis
├── Multi-vector attack detection project documentation.md # Project background, design, and testbed plan
├── train_ft_transformer.md                                # Original FT-Transformer pipeline specification
├── requirements.txt                                       # Python package dependencies
├── download_datasets.py                                   # Parallel CSE-CIC-IDS2018 (S3) & CIC-IDS2017 (HF) downloader
├── build_ft_parquets.py                                   # Builds 68-feature source, pair, and triple parquets
├── train_ft_transformer.py                                # 272-feature flow-overlay FT-Transformer + HGB pipeline
├── train_window_models.py                                 # Unified 10s-window RF / HGB / FT-Transformer benchmark
├── DEMO_synthetic_train.csv / DEMO_synthetic_test.csv     # Sample synthetic feature format CSVs
├── allfiles/
│   ├── multivector.py                                     # Original 10s-window Random Forest baseline
│   ├── colab_download_and_train.ipynb                     # Google Colab download & training notebook
│   └── DEMO_synthetic_{train,test}.csv                    # Demo synthetic data
├── results_ft_transformer/                                # Pipeline 2 metrics, plots, preprocessing, FT-Transformer weights
└── results_window_pipeline/                               # Pipeline 3 metrics, plots, preprocessing, HGB & FT-Transformer weights
```

*(Note: Raw CSVs in `data/`, intermediate `datasets/` & `paired_datasets/`, `output/`, and the 88.7 MB `results_window_pipeline/rf_all.joblib` binary are excluded via `.gitignore` and can be regenerated with the commands above.)*

---

## Project Team & Context

- **Project:** Detecting and Mitigating Concurrent Cyber Attacks in a Virtualized Cloud Testbed
- **Documentation:** See [Multi-vector attack detection project documentation.md](Multi-vector%20attack%20detection%20project%20documentation.md) for the VirtualBox testbed design (`hping3`, `Hydra`, `sqlmap` + `iptables`, `fail2ban`, `ModSecurity`), threat model, and evaluation plan.
