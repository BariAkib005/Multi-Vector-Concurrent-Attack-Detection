"""Unified 10-second window multi-label attack detection pipeline combining:
  - Multi-vector attack detection project documentation.md / multivector.py
    (CSE-CIC-IDS2018 10s windows + CIC-IDS2017 external test + single-to-combined test)
  - train_ft_transformer.md
    (FT-Transformer + HistGradientBoosting + RandomForest, 70/15/15 source-window split,
     train-only median/log1p/standardize/clip preprocessing, val threshold tuning, full
     per-label + overall + 8-combo metrics & confusion matrices).
"""

import copy
import glob
import itertools
import json
import os
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    hamming_loss,
    jaccard_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ============================================================
# CONFIGURATION
# ============================================================

DATA_2018 = os.path.join("data", "cse-cic-ids2018")
DATA_2017 = os.path.join("data", "cic-ids2017")
OUT_DIR = "results_window_pipeline"
SEED = 42

ATTACKS = ["DDoS", "BruteForce", "Web"]
COMBOS = list(itertools.product([0, 1], repeat=3))
SINGLE_COMBOS = [c for c in COMBOS if sum(c) <= 1]
MULTI_COMBOS = [c for c in COMBOS if sum(c) >= 2]

COMBO_NAMES = {
    0: "Benign", 1: "Web", 2: "BruteForce", 3: "BruteForce+Web",
    4: "DDoS", 5: "DDoS+Web", 6: "DDoS+BruteForce", 7: "DDoS+BruteForce+Web",
}

FEATS = [
    "Flow Duration", "Tot Fwd Pkts", "Tot Bwd Pkts", "TotLen Fwd Pkts", "TotLen Bwd Pkts",
    "Pkt Len Mean", "Flow IAT Mean", "Flow IAT Std", "SYN Flag Cnt", "ACK Flag Cnt",
    "RST Flag Cnt", "PSH Flag Cnt", "Flow Byts/s", "Flow Pkts/s",
]
COLS = FEATS + ["Dst Port", "Timestamp", "Label"]
RENAME_2017 = {
    "Destination Port": "Dst Port",
    "Total Fwd Packets": "Tot Fwd Pkts",
    "Total Backward Packets": "Tot Bwd Pkts",
    "Total Length of Fwd Packets": "TotLen Fwd Pkts",
    "Total Length of Bwd Packets": "TotLen Bwd Pkts",
    "Packet Length Mean": "Pkt Len Mean",
    "SYN Flag Count": "SYN Flag Cnt",
    "ACK Flag Count": "ACK Flag Cnt",
    "RST Flag Count": "RST Flag Cnt",
    "PSH Flag Count": "PSH Flag Cnt",
    "Flow Bytes/s": "Flow Byts/s",
    "Flow Packets/s": "Flow Pkts/s",
}

PER_COMBO_TRAIN = 2000
PER_COMBO_VAL = 500
PER_COMBO_TEST = 500
PER_COMBO_2017 = 500

# FT-Transformer hyperparameters (matching train_ft_transformer.md)
D_TOKEN = 64
N_HEADS = 4
N_LAYERS = 3
DROPOUT = 0.1
BATCH_SIZE = 128
LR = 3e-4
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 100
PATIENCE = 15


# ============================================================
# DATA LOADING & WINDOWING
# ============================================================

def map_label(s):
    s = str(s).strip().lower()
    if s == "benign":
        return "Benign"
    if "ddos" in s:
        return "DDoS"
    if "web" in s or "xss" in s or "sql" in s:
        return "Web"
    if "bruteforce" in s or "patator" in s:
        return "BruteForce"
    return None


def load_windows(folder, flows_per_window=50, benign_keep=20):
    parts = []
    files = sorted(glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True))
    if not files:
        raise FileNotFoundError(f"No CSV files in {folder}")
    for n, path in enumerate(files):
        offset = 0
        for chunk in pd.read_csv(
            path, chunksize=200_000, low_memory=False, encoding="latin-1",
            usecols=lambda c: RENAME_2017.get(c.strip(), c.strip()) in COLS,
        ):
            chunk.columns = [RENAME_2017.get(c.strip(), c.strip()) for c in chunk.columns]
            row = np.arange(offset, offset + len(chunk))
            offset += len(chunk)
            chunk["cls"] = chunk["Label"].map(map_label)
            if "Timestamp" in chunk:
                t = pd.to_datetime(chunk["Timestamp"], dayfirst=True, errors="coerce")
                chunk["win"] = (t - pd.Timestamp("1970-01-01")) // pd.Timedelta("10s")
            else:
                chunk["win"] = row // flows_per_window
            chunk = chunk.dropna(subset=["cls", "win"])
            chunk = chunk[
                (chunk.cls != "Benign") | (chunk.win.astype("int64") % benign_keep == 0)
            ].copy()
            for c in FEATS + ["Dst Port"]:
                chunk[c] = pd.to_numeric(chunk[c], errors="coerce").astype("float32")
            chunk = chunk.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATS + ["Dst Port"])
            chunk["file"] = n
            parts.append(chunk[FEATS + ["Dst Port", "cls", "file", "win"]])
        print(f"  read {os.path.basename(path)}", flush=True)

    df = pd.concat(parts, ignore_index=True)
    pools = {c: [] for c in ["Benign"] + ATTACKS}
    for (c, f_id, w_id), g in df.groupby(["cls", "file", "win"], sort=True):
        pools[c].append(((c, int(f_id), int(w_id)), g[FEATS + ["Dst Port"]]))
    print("  Window counts:", {k: len(v) for k, v in pools.items()}, flush=True)
    return pools


def split_pools_3way(pools, split=(0.70, 0.15, 0.15), seed=SEED):
    """Split source windows into disjoint train / val / test before overlaying."""
    rng = np.random.default_rng(seed)
    tr, va, te = {}, {}, {}
    for c, items in pools.items():
        n = len(items)
        if n < 3:
            raise ValueError(f"Need at least 3 '{c}' windows, found {n}")
        idx = rng.permutation(n)
        k1 = max(1, min(int(round(n * split[0])), n - 2))
        k2 = max(k1 + 1, min(k1 + max(1, int(round(n * split[1]))), n - 1))
        tr[c] = [items[i] for i in idx[:k1]]
        va[c] = [items[i] for i in idx[k1:k2]]
        te[c] = [items[i] for i in idx[k2:]]
    # Verify zero window overlap across splits
    ids_tr = {wid for items in tr.values() for wid, _ in items}
    ids_va = {wid for items in va.values() for wid, _ in items}
    ids_te = {wid for items in te.values() for wid, _ in items}
    assert ids_tr.isdisjoint(ids_va) and ids_tr.isdisjoint(ids_te) and ids_va.isdisjoint(ids_te), \
        "Source window leakage detected!"
    print("Leakage check passed: 0 source windows shared across train/val/test.", flush=True)
    for name, p in [("train", tr), ("val", va), ("test", te)]:
        print(f"  {name:5s} windows:", {k: len(v) for k, v in p.items()}, flush=True)
    return tr, va, te


def extract_features(flows):
    x = flows[FEATS].to_numpy("float64")
    port = flows["Dst Port"].to_numpy()
    shares = [(port == p).mean() for p in (21, 22, 80, 443, 3389)]
    return np.concatenate([
        [len(x), len(np.unique(port))],
        shares,
        x.sum(0), x.mean(0), x.std(0), x.max(0),
    ])


def feature_names():
    return (
        ["n_flows", "n_dst_ports"]
        + [f"share_port_{p}" for p in (21, 22, 80, 443, 3389)]
        + [f"{s}_{f}" for s in ("sum", "mean", "std", "max") for f in FEATS]
    )


def synthesize(pools, combos, per_combo, seed, max_flows=2000):
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for combo in combos:
        for _ in range(per_combo):
            names = ["Benign"] + [a for a, on in zip(ATTACKS, combo) if on]
            picked = []
            for name in names:
                _, w = pools[name][rng.integers(len(pools[name]))]
                if len(w) > max_flows:
                    w = w.sample(max_flows, random_state=int(rng.integers(1e9)))
                picked.append(w)
            X.append(extract_features(pd.concat(picked)))
            Y.append(combo)
    X = np.asarray(X, dtype=np.float32)
    X[~np.isfinite(X)] = np.nan
    return X, np.asarray(Y, dtype=int)


# ============================================================
# PREPROCESSING (fit on train only)
# ============================================================

def fit_preprocess(Xtr):
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isnan(med), 0.0, med)

    def _log(A):
        A = np.where(np.isnan(A), med, A)
        return np.sign(A) * np.log1p(np.abs(A))

    scaler = StandardScaler().fit(_log(Xtr))

    def transform(A):
        Z = scaler.transform(_log(A))
        return np.clip(Z, -10, 10).astype(np.float32)

    params = {"median": med, "mean": scaler.mean_, "scale": scaler.scale_}
    return transform, params


# ============================================================
# METRICS & PLOTTING
# ============================================================

def to_combo(Y):
    Y = np.asarray(Y).astype(int)
    return Y[:, 0] * 4 + Y[:, 1] * 2 + Y[:, 2]


def tune_thresholds(y_val, p_val):
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    thr = []
    for j in range(y_val.shape[1]):
        f = np.array([f1_score(y_val[:, j], p_val[:, j] >= t, zero_division=0) for t in grid])
        best = np.flatnonzero(f >= f.max() - 1e-12)
        thr.append(float(grid[best[np.argmin(np.abs(grid[best] - 0.5))]]))
    return np.array(thr)


def evaluate(y_true, proba, thr):
    thr = np.asarray(thr, dtype=float)
    y_pred = (proba >= thr).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    rows = []
    for j, name in enumerate(ATTACKS):
        yt = y_true[:, j]
        rows.append({
            "label": name,
            "precision": prec[j],
            "recall": rec[j],
            "f1": f1[j],
            "roc_auc": roc_auc_score(yt, proba[:, j]) if 0 < yt.sum() < len(yt) else np.nan,
            "pr_auc": average_precision_score(yt, proba[:, j]) if yt.sum() > 0 else np.nan,
            "support": int(yt.sum()),
            "threshold": float(thr[j]),
        })
    per_label = pd.DataFrame(rows)

    ct, cp = to_combo(y_true), to_combo(y_pred)
    any_t, any_p = y_true.any(axis=1), y_pred.any(axis=1)
    present_true = sorted(set(ct))
    overall = {
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "micro_f1": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "samples_f1": f1_score(y_true, y_pred, average="samples", zero_division=0),
        "exact_match": accuracy_score(y_true, y_pred),
        "hamming_loss": hamming_loss(y_true, y_pred),
        "jaccard_samples": jaccard_score(y_true, y_pred, average="samples", zero_division=0),
        "macro_pr_auc": float(np.nanmean(per_label["pr_auc"])),
        "macro_roc_auc": float(np.nanmean(per_label["roc_auc"])),
        "combo_macro_f1": f1_score(ct, cp, labels=present_true, average="macro", zero_division=0),
        "any_attack_f1": f1_score(any_t, any_p, zero_division=0),
        "false_alarm_rate": float((any_p & ~any_t).sum() / max((~any_t).sum(), 1))
        if (~any_t).any() else np.nan,
        "missed_attack_rate": float((~any_p & any_t).sum() / max(any_t.sum(), 1))
        if any_t.any() else np.nan,
    }
    present = sorted(set(ct) | set(cp))
    combo_report = classification_report(
        ct, cp, labels=present,
        target_names=[COMBO_NAMES[i] for i in present],
        zero_division=0, digits=4,
    )
    return {
        "per_label": per_label,
        "overall": {k: (None if np.isnan(v) else float(v)) for k, v in overall.items()},
        "combo_report": combo_report,
        "ct": ct,
        "cp": cp,
    }


def plot_confusion(ct, cp, title, path):
    cm = confusion_matrix(ct, cp, labels=list(range(8)))
    names = [COMBO_NAMES[i] for i in range(8)]
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(8))
    ax.set_yticks(range(8))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(8):
        for j in range(8):
            ax.text(
                j, i, int(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)


def plot_history(history, title, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history["train_loss"], label="train")
    ax.plot(history["val_loss"], label="val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCE loss")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)


# ============================================================
# MODELS
# ============================================================

def train_rf(Xtr, ytr):
    clf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED)
    clf.fit(Xtr, ytr)

    def predict_proba(X):
        return np.column_stack([p[:, 1] for p in clf.predict_proba(X)])

    return clf, predict_proba


def train_hgb(Xtr, ytr):
    clf = MultiOutputClassifier(
        HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=SEED),
        n_jobs=-1,
    )
    clf.fit(Xtr, ytr)

    def predict_proba(X):
        return np.column_stack([p[:, 1] for p in clf.predict_proba(X)])

    return clf, predict_proba


class FTTransformer(nn.Module):
    def __init__(self, n_features, n_labels=3, d=64, heads=4, layers=3, drop=0.1):
        super().__init__()
        bound = 1 / np.sqrt(d)
        self.w = nn.Parameter(torch.empty(n_features, d).uniform_(-bound, bound))
        self.b = nn.Parameter(torch.empty(n_features, d).uniform_(-bound, bound))
        self.cls = nn.Parameter(torch.empty(1, 1, d).uniform_(-bound, bound))
        layer = nn.TransformerEncoderLayer(
            d, heads, dim_feedforward=2 * d, dropout=drop,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, n_labels))

    def forward(self, x):
        tok = x.unsqueeze(-1) * self.w + self.b
        tok = torch.cat([self.cls.expand(len(x), -1, -1), tok], dim=1)
        return self.head(self.encoder(tok)[:, 0])


def train_ft_transformer(Xtr, ytr, Xva, yva, tag="all"):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nTraining FT-Transformer ({tag}) on {device}...", flush=True)

    model = FTTransformer(Xtr.shape[1], len(ATTACKS), D_TOKEN, N_HEADS, N_LAYERS, DROPOUT).to(device)
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    pos = ytr.sum(axis=0)
    neg = len(ytr) - pos
    pos_weight = torch.tensor(neg / np.maximum(pos, 1), dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32))),
        batch_size=BATCH_SIZE, shuffle=True,
    )
    yva_t = torch.from_numpy(yva.astype(np.float32)).to(device)

    def logits_of(X, bs=512):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), bs):
                xb = torch.from_numpy(X[i:i + bs]).to(device)
                out.append(model(xb))
        return torch.cat(out)

    history = {"train_loss": [], "val_loss": []}
    best_val, best_state, bad = np.inf, None, 0
    t0 = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        running = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += loss.item() * len(xb)
        tr_loss = running / len(Xtr)

        with torch.no_grad():
            va_loss = criterion(logits_of(Xva), yva_t).item()
        sched.step(va_loss)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)

        if va_loss < best_val - 1e-5:
            best_val, bad = va_loss, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"  Epoch {epoch:3d} | train {tr_loss:.4f} | val {va_loss:.4f} "
                f"| lr {opt.param_groups[0]['lr']:.1e}",
                flush=True,
            )
        if bad >= PATIENCE:
            print(f"  Early stopping at epoch {epoch} (best val loss {best_val:.4f}).", flush=True)
            break

    print(f"  Training time: {time.time() - t0:.1f}s", flush=True)
    model.load_state_dict(best_state)

    def predict_proba(X):
        return torch.sigmoid(logits_of(X)).cpu().numpy()

    return model, best_state, history, predict_proba


# ============================================================
# MAIN
# ============================================================

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    print("=== 1. Loading CSE-CIC-IDS2018 (10s windows) ===", flush=True)
    pools_2018 = load_windows(DATA_2018, benign_keep=20)
    tr_pool, va_pool, te_pool = split_pools_3way(pools_2018, split=(0.70, 0.15, 0.15), seed=SEED)

    print("\n=== 2. Synthesizing 8-combo windows (train / val / test) ===", flush=True)
    Xtr_raw, ytr = synthesize(tr_pool, COMBOS, PER_COMBO_TRAIN, seed=1)
    Xva_raw, yva = synthesize(va_pool, COMBOS, PER_COMBO_VAL, seed=2)
    Xte_raw, yte = synthesize(te_pool, COMBOS, PER_COMBO_TEST, seed=3)
    print(f"  2018 Shapes: Train={Xtr_raw.shape} | Val={Xva_raw.shape} | Test={Xte_raw.shape}", flush=True)

    print("\n=== 3. Loading CIC-IDS2017 external test set (50-flow pseudo-windows) ===", flush=True)
    pools_2017 = load_windows(DATA_2017, benign_keep=10)
    X17_raw, y17 = synthesize(pools_2017, COMBOS, PER_COMBO_2017, seed=4)
    print(f"  2017 External Test Shape: {X17_raw.shape}", flush=True)

    # Fit train-only preprocessing for ALL-COMBOS models
    tf_all, params_all = fit_preprocess(Xtr_raw)
    Xtr, Xva, Xte, X17 = tf_all(Xtr_raw), tf_all(Xva_raw), tf_all(Xte_raw), tf_all(X17_raw)
    np.savez(os.path.join(OUT_DIR, "preprocessing_all.npz"), **params_all)

    # ------------------------------------------------------------
    # BENCHMARK A & C: Trained on ALL 8 combos -> Test on 2018 & External 2017
    # ------------------------------------------------------------
    print("\n=== 4. Training ALL-COMBOS models (RandomForest, HistGradientBoosting, FT-Transformer) ===", flush=True)
    models_all = {}

    t0 = time.time()
    rf_clf, rf_pred = train_rf(Xtr, ytr)
    print(f"RandomForest trained in {time.time() - t0:.1f}s", flush=True)
    joblib.dump({"model": rf_clf, "features": feature_names(), "labels": ATTACKS},
                os.path.join(OUT_DIR, "rf_all.joblib"))
    models_all["RandomForest"] = rf_pred

    t0 = time.time()
    hgb_clf, hgb_pred = train_hgb(Xtr, ytr)
    print(f"HistGradientBoosting trained in {time.time() - t0:.1f}s", flush=True)
    joblib.dump({"model": hgb_clf, "features": feature_names(), "labels": ATTACKS},
                os.path.join(OUT_DIR, "hgb_all.joblib"))
    models_all["HistGradientBoosting"] = hgb_pred

    _, ft_state, ft_hist, ft_pred = train_ft_transformer(Xtr, ytr, Xva, yva, tag="all-combos")
    torch.save(ft_state, os.path.join(OUT_DIR, "ft_transformer_all.pt"))
    plot_history(ft_hist, "FT-Transformer (10s windows, all combos)",
                 os.path.join(OUT_DIR, "training_curve_all.png"))
    with open(os.path.join(OUT_DIR, "history_all.json"), "w") as f:
        json.dump(ft_hist, f)
    models_all["FT-Transformer"] = ft_pred

    results = {"in_dist_2018": {}, "external_2017": {}, "single_to_combined_2018": {}}
    rows_2018, rows_2017 = [], []

    for name, pred_fn in models_all.items():
        p_val = pred_fn(Xva)
        p_te = pred_fn(Xte)
        p_17 = pred_fn(X17)
        thr = tune_thresholds(yva, p_val)

        # In-distribution 2018
        res_t = evaluate(yte, p_te, thr)
        res_d = evaluate(yte, p_te, np.array([0.5, 0.5, 0.5]))
        print("\n" + "=" * 76)
        print(f"{name} | CSE-CIC-IDS2018 TEST (8 combos) | tuned thr={dict(zip(ATTACKS, thr))}")
        print("=" * 76)
        print(res_t["per_label"].round(4).to_string(index=False))
        print("Overall:", {k: round(v, 4) for k, v in res_t["overall"].items() if v is not None})
        res_t["per_label"].to_csv(os.path.join(OUT_DIR, f"2018_per_label_{name}.csv"), index=False)
        with open(os.path.join(OUT_DIR, f"2018_combo_report_{name}.txt"), "w") as f:
            f.write(res_t["combo_report"])
        plot_confusion(res_t["ct"], res_t["cp"], f"{name} - CIC-IDS2018 test (8 combos)",
                       os.path.join(OUT_DIR, f"confusion_2018_{name}.png"))
        rows_2018.append({"model": name, "threshold": "tuned", **res_t["overall"]})
        rows_2018.append({"model": name, "threshold": "0.5", **res_d["overall"]})
        results["in_dist_2018"][name] = {
            "thresholds": dict(zip(ATTACKS, thr.tolist())),
            "tuned": res_t["overall"],
            "at_0.5": res_d["overall"],
            "per_label_tuned": res_t["per_label"].to_dict(orient="records"),
        }

        # External CIC-IDS2017
        r17_t = evaluate(y17, p_17, thr)
        r17_d = evaluate(y17, p_17, np.array([0.5, 0.5, 0.5]))
        print("\n" + "-" * 76)
        print(f"{name} | EXTERNAL CIC-IDS2017 TEST (8 combos) | using 2018 val thresholds")
        print("-" * 76)
        print(r17_t["per_label"].round(4).to_string(index=False))
        print("Overall:", {k: round(v, 4) for k, v in r17_t["overall"].items() if v is not None})
        r17_t["per_label"].to_csv(os.path.join(OUT_DIR, f"2017_per_label_{name}.csv"), index=False)
        with open(os.path.join(OUT_DIR, f"2017_combo_report_{name}.txt"), "w") as f:
            f.write(r17_t["combo_report"])
        plot_confusion(r17_t["ct"], r17_t["cp"], f"{name} - External CIC-IDS2017 test",
                       os.path.join(OUT_DIR, f"confusion_2017_{name}.png"))
        rows_2017.append({"model": name, "threshold": "tuned", **r17_t["overall"]})
        rows_2017.append({"model": name, "threshold": "0.5", **r17_d["overall"]})
        results["external_2017"][name] = {
            "thresholds": dict(zip(ATTACKS, thr.tolist())),
            "tuned": r17_t["overall"],
            "at_0.5": r17_d["overall"],
            "per_label_tuned": r17_t["per_label"].to_dict(orient="records"),
        }

    # ------------------------------------------------------------
    # BENCHMARK B: SINGLE-TO-COMBINED GENERALIZATION (Research Gap)
    # ------------------------------------------------------------
    print("\n=== 5. Single-to-Combined Generalization Test (Train on single+benign, Test on combined) ===", flush=True)
    m_tr_s = ytr.sum(axis=1) <= 1
    m_va_s = yva.sum(axis=1) <= 1
    m_te_m = yte.sum(axis=1) >= 2

    tf_s, _ = fit_preprocess(Xtr_raw[m_tr_s])
    Xtr_s, ytr_s = tf_s(Xtr_raw[m_tr_s]), ytr[m_tr_s]
    Xva_s, yva_s = tf_s(Xva_raw[m_va_s]), yva[m_va_s]
    Xte_m, yte_m = tf_s(Xte_raw[m_te_m]), yte[m_te_m]
    print(f"  Single Train={Xtr_s.shape} | Single Val={Xva_s.shape} | Combined Test={Xte_m.shape}", flush=True)

    models_s = {}
    _, models_s["RandomForest"] = train_rf(Xtr_s, ytr_s)
    _, models_s["HistGradientBoosting"] = train_hgb(Xtr_s, ytr_s)
    _, ft_s_state, ft_s_hist, models_s["FT-Transformer"] = train_ft_transformer(
        Xtr_s, ytr_s, Xva_s, yva_s, tag="single-to-combined"
    )
    torch.save(ft_s_state, os.path.join(OUT_DIR, "ft_transformer_single.pt"))
    plot_history(ft_s_hist, "FT-Transformer (trained single-only)",
                 os.path.join(OUT_DIR, "training_curve_single.png"))

    rows_s2c = []
    for name, pred_fn in models_s.items():
        p_va_s = pred_fn(Xva_s)
        p_te_m = pred_fn(Xte_m)
        thr_s = tune_thresholds(yva_s, p_va_s)

        res_t = evaluate(yte_m, p_te_m, thr_s)
        res_d = evaluate(yte_m, p_te_m, np.array([0.5, 0.5, 0.5]))
        print("\n" + "=" * 76)
        print(f"{name} | SINGLE-TO-COMBINED TEST | single-val thr={dict(zip(ATTACKS, thr_s))}")
        print("=" * 76)
        print(res_t["per_label"].round(4).to_string(index=False))
        print("Overall:", {k: round(v, 4) for k, v in res_t["overall"].items() if v is not None})
        res_t["per_label"].to_csv(os.path.join(OUT_DIR, f"s2c_per_label_{name}.csv"), index=False)
        with open(os.path.join(OUT_DIR, f"s2c_combo_report_{name}.txt"), "w") as f:
            f.write(res_t["combo_report"])
        plot_confusion(res_t["ct"], res_t["cp"], f"{name} - Single-to-Combined test",
                       os.path.join(OUT_DIR, f"confusion_s2c_{name}.png"))
        rows_s2c.append({"model": name, "threshold": "tuned", **res_t["overall"]})
        rows_s2c.append({"model": name, "threshold": "0.5", **res_d["overall"]})
        results["single_to_combined_2018"][name] = {
            "thresholds": dict(zip(ATTACKS, thr_s.tolist())),
            "tuned": res_t["overall"],
            "at_0.5": res_d["overall"],
            "per_label_tuned": res_t["per_label"].to_dict(orient="records"),
        }

    df_2018 = pd.DataFrame(rows_2018)
    df_2017 = pd.DataFrame(rows_2017)
    df_s2c = pd.DataFrame(rows_s2c)
    df_2018.to_csv(os.path.join(OUT_DIR, "model_comparison_2018.csv"), index=False)
    df_2017.to_csv(os.path.join(OUT_DIR, "model_comparison_2017.csv"), index=False)
    df_s2c.to_csv(os.path.join(OUT_DIR, "model_comparison_single2combined.csv"), index=False)
    with open(os.path.join(OUT_DIR, "metrics_all.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Summary comparison bar plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    panels = [
        ("CIC-IDS2018 (All 8 Combos)", df_2018[df_2018["threshold"] == "tuned"]),
        ("Single-to-Combined (2018)", df_s2c[df_s2c["threshold"] == "tuned"]),
        ("External Test (CIC-IDS2017)", df_2017[df_2017["threshold"] == "tuned"]),
    ]
    metrics_bar = ["macro_f1", "exact_match", "macro_pr_auc"]
    x = np.arange(len(models_all))
    w = 0.25
    for ax, (title, sub) in zip(axes, panels):
        for k, m in enumerate(metrics_bar):
            vals = sub[m].to_numpy(dtype=float)
            ax.bar(x + (k - 1) * w, vals, width=w, label=m)
        ax.set_xticks(x)
        ax.set_xticklabels(sub["model"], rotation=15, ha="right")
        ax.set_ylim(0, 1.08)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Score")
    axes[2].legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "model_comparison_bar.png"), dpi=200)
    plt.close(fig)

    print("\n" + "=" * 76)
    print("SUMMARY: CIC-IDS2018 (All 8 Combos)")
    print(df_2018[["model", "threshold", "macro_f1", "exact_match", "combo_macro_f1", "macro_pr_auc", "false_alarm_rate"]].round(4).to_string(index=False))
    print("\nSUMMARY: SINGLE-TO-COMBINED (2018)")
    print(df_s2c[["model", "threshold", "macro_f1", "exact_match", "combo_macro_f1", "macro_pr_auc"]].round(4).to_string(index=False))
    print("\nSUMMARY: EXTERNAL CIC-IDS2017")
    print(df_2017[["model", "threshold", "macro_f1", "exact_match", "combo_macro_f1", "macro_pr_auc", "false_alarm_rate"]].round(4).to_string(index=False))
    print(f"\nAll window-pipeline artifacts saved to: {os.path.abspath(OUT_DIR)}", flush=True)


if __name__ == "__main__":
    main()
