"""
Multi-label attack detection on CIC-IDS2018 with an FT-Transformer
(plus a HistGradientBoosting baseline), all in one pipeline.

Detects DDoS / BruteForce / Web in one window-level feature vector:
    0 0 0 = Benign          1 0 0 = DDoS          0 1 0 = BruteForce
    0 0 1 = Web             1 1 0 / 1 0 1 / 0 1 1 = pairs        1 1 1 = triple

INPUT FILES (found automatically in the working dir, Drive, or subfolders)
    Single_Attacks_and_Benign.parquet      raw 68-feature flows (source)
    all_paired_attacks.parquet             synthetic pairs  (SourceRow1/2)
    BruteForce_DDoS_Web_triple.parquet     synthetic triples (SourceRow1/2/3)

WHAT IT DOES
    1. Rebuilds Benign / DDoS / BruteForce / Web rows in the SAME 272-feature
       format as the pairs (mean, min, max, absdiff of two same-class flows),
       so the model cannot tell classes apart by feature format.
    2. Splits by SOURCE FLOW (union-find on shared flow ids), so no source
       flow appears in more than one of train / val / test.
    3. Preprocesses on train statistics only (median impute, signed log1p,
       standardize, clip).
    4. Trains FT-Transformer (3 sigmoid outputs) and a boosting baseline.
    5. Tunes per-label thresholds on validation, reports test metrics,
       saves tables, plots, model, and the built dataset.

Run locally:    python train_ft_transformer.py
"""

import os
import json
import copy
import time
import shutil
import warnings

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ============================================================
# 1. CONFIGURATION
# ============================================================

SOURCE_FILE = "Single_Attacks_and_Benign.parquet"
PAIR_FILE = "all_paired_attacks.parquet"
TRIPLE_FILE = "BruteForce_DDoS_Web_triple.parquet"

# Folders searched (in order) for the three files above.
SEARCH_DIRS = [
    ".", "datasets", "paired_datasets",
    "/content", "/content/datasets", "/content/paired_datasets",
    "/content/drive/MyDrive", "/content/drive/MyDrive/datasets",
    "/content/drive/MyDrive/paired_datasets",
]

OUT_DIR = "results_ft_transformer"
SEED = 42

N_SINGLE_ROWS = 450          # rows built per single class (Benign, DDoS, BruteForce, Web)
SPLIT = (0.70, 0.15, 0.15)   # train / val / test

RUN_TRANSFORMER = True
RUN_BASELINE = True
DOWNLOAD_RESULTS = True      # zips OUT_DIR and downloads it (Colab only)

# FT-Transformer hyperparameters
D_TOKEN = 64
N_HEADS = 4
N_LAYERS = 3
DROPOUT = 0.1
BATCH_SIZE = 128
LR = 3e-4
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 100
PATIENCE = 15

LABELS = ["DDoS", "BruteForce", "Web"]
STATS = ["mean", "min", "max", "absdiff"]
SPLIT_NAMES = ["train", "val", "test"]

# combo id = 4*DDoS + 2*BruteForce + 1*Web
COMBO_NAMES = {
    0: "Benign", 1: "Web", 2: "BruteForce", 3: "BruteForce+Web",
    4: "DDoS", 5: "DDoS+Web", 6: "DDoS+BruteForce", 7: "DDoS+BruteForce+Web",
}


# ============================================================
# 2. HELPERS
# ============================================================

def find_file(name):
    if os.path.isabs(name) and os.path.exists(name):
        return name
    for d in SEARCH_DIRS:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    for root, _, fs in os.walk("."):
        if name in fs:
            return os.path.join(root, name)
    raise FileNotFoundError(
        f"Could not find {name}. Put it in the working directory or "
        f"add its folder to SEARCH_DIRS."
    )


def to_combo(Y):
    Y = np.asarray(Y).astype(int)
    return Y[:, 0] * 4 + Y[:, 1] * 2 + Y[:, 2]


def engineer(a, b):
    """Same 4 window-level statistics used for the paired datasets.
    Column order per feature: mean, min, max, absdiff."""
    mean = (a + b) / 2.0
    mn = np.fmin(a, b)
    mx = np.fmax(a, b)
    ad = np.abs(a - b)
    out = np.stack([mean, mn, mx, ad], axis=2)      # (n, F, 4)
    return out.reshape(len(a), -1).astype(np.float32)


# ============================================================
# 3. LOAD SYNTHETIC ROWS (pairs + triples)
# ============================================================

def load_synthetic():
    frames = []
    for fn in (PAIR_FILE, TRIPLE_FILE):
        path = find_file(fn)
        df = pd.read_parquet(path)
        print(f"Loaded {path}: {df.shape}")
        frames.append(df)
    syn = pd.concat(frames, ignore_index=True, sort=False)

    sep = "__" if any(c.startswith("mean__") for c in syn.columns) else "_"
    prefix = f"mean{sep}"
    feats = [c[len(prefix):] for c in syn.columns if c.startswith(prefix)]
    expected = [f"{s}{sep}{f}" for f in feats for s in STATS]
    missing = [c for c in expected if c not in syn.columns]
    if missing:
        raise ValueError(f"Missing engineered columns, e.g. {missing[:3]}")

    src_cols = [c for c in ("SourceRow1", "SourceRow2", "SourceRow3")
                if c in syn.columns]
    S = syn[src_cols].to_numpy(dtype="float64")
    flows = [tuple(int(v) for v in row if not np.isnan(v)) for row in S]

    X = syn[expected].to_numpy(dtype=np.float32, copy=True)
    X[~np.isfinite(X)] = np.nan
    y = syn[LABELS].to_numpy(dtype=int)

    print("Synthetic rows:", len(syn), "| base features:", len(feats))
    return X, y, flows, feats, expected


# ============================================================
# 4. LOAD SOURCE FLOWS (memory-lean)
# ============================================================

def load_source(feats):
    import pyarrow.parquet as pq

    path = find_file(SOURCE_FILE)
    print("Loading source flows:", path)
    tbl = pq.read_table(path, columns=feats + ["Group"])
    n = tbl.num_rows

    X = np.empty((n, len(feats)), dtype=np.float32)
    for j, f in enumerate(feats):
        X[:, j] = (tbl.column(f).to_pandas()
                   .to_numpy(dtype=np.float32, na_value=np.nan))
    group = (tbl.column("Group").to_pandas().astype(str).str.strip()
             .to_numpy())
    del tbl

    X[~np.isfinite(X)] = np.nan
    print("Source shape:", X.shape)
    print(pd.Series(group).value_counts().to_string())
    return X, group


def verify_alignment(Xsrc, X_syn, flows, rng, n_check=50):
    """Recompute pair features from SourceRow ids and compare with the
    stored values. Fails loudly if the source file's row order differs."""
    rows = [i for i, f in enumerate(flows) if len(f) == 2]
    rows = rng.choice(rows, size=min(n_check, len(rows)), replace=False)
    a = Xsrc[[flows[i][0] for i in rows]]
    b = Xsrc[[flows[i][1] for i in rows]]
    ok = np.allclose(engineer(a, b), X_syn[rows],
                     rtol=1e-3, atol=1e-2, equal_nan=True)
    if not ok:
        raise ValueError(
            "SourceRow ids do not match the source file's row order. "
            "Use the same source parquet that created the pairs."
        )
    print(f"Alignment check passed on {len(rows)} pair rows.")


# ============================================================
# 5. SOURCE-FLOW-AWARE SPLITTING
# ============================================================

def group_components(flows):
    """Rows that share any source flow end up in the same component."""
    parent = list(range(len(flows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner = {}
    for r, fl in enumerate(flows):
        for f in fl:
            if f in owner:
                ra, rb = find(r), find(owner[f])
                if ra != rb:
                    parent[ra] = rb
            else:
                owner[f] = r
    return np.array([find(i) for i in range(len(flows))])


def assign_splits(comp, rng):
    roots, counts = np.unique(comp, return_counts=True)
    order = rng.permutation(len(roots))
    n = len(comp)
    cut1, cut2 = SPLIT[0] * n, (SPLIT[0] + SPLIT[1]) * n
    split_of_root, cum = {}, 0
    for k in order:
        s = 0 if cum < cut1 else (1 if cum < cut2 else 2)
        split_of_root[roots[k]] = s
        cum += counts[k]
    return np.array([split_of_root[c] for c in comp])


# ============================================================
# 6. BUILD THE FULL 8-COMBINATION DATASET
# ============================================================

def build_dataset(rng):
    X_syn, y_syn, flows_syn, feats, feat_cols = load_synthetic()
    Xsrc, group = load_source(feats)
    verify_alignment(Xsrc, X_syn, flows_syn, rng)

    # --- split synthetic rows by source-flow components ---
    comp = group_components(flows_syn)
    split_syn = assign_splits(comp, rng)

    split_of_flow = {}
    for fl, s in zip(flows_syn, split_syn):
        for f in fl:
            split_of_flow[f] = s
    used = np.array(sorted(split_of_flow.keys()), dtype=np.int64)

    # --- rows per split for single-class rows ---
    n_tr = int(round(N_SINGLE_ROWS * SPLIT[0]))
    n_va = int(round(N_SINGLE_ROWS * SPLIT[1]))
    n_split = [n_tr, n_va, N_SINGLE_ROWS - n_tr - n_va]

    specs = {"Benign": (0, 0, 0), "DDoS": (1, 0, 0),
             "BruteForce": (0, 1, 0), "Web": (0, 0, 1)}

    # Web pool per split: flows already placed by the pair/triple split,
    # plus the few Web flows not used anywhere (assigned randomly).
    web_ids = np.flatnonzero(group == "Web")
    pools = [[], [], []]
    free = []
    for i in web_ids:
        if int(i) in split_of_flow:
            pools[split_of_flow[int(i)]].append(int(i))
        else:
            free.append(int(i))
    free = rng.permutation(free)
    c1 = int(round(len(free) * SPLIT[0]))
    c2 = c1 + int(round(len(free) * SPLIT[1]))
    for s, part in enumerate((free[:c1], free[c1:c2], free[c2:])):
        pools[s].extend(int(v) for v in part)
    pools = [np.array(p, dtype=np.int64) for p in pools]

    X_parts, y_parts, s_parts, f_parts, o_parts = [], [], [], [], []
    for cls, lab in specs.items():
        if cls != "Web":
            ids = np.flatnonzero(group == cls)
            cand = ids[~np.isin(ids, used)]
            need = 2 * N_SINGLE_ROWS
            if len(cand) < need:
                raise ValueError(f"Not enough unused {cls} flows.")
            ch = rng.choice(cand, size=need, replace=False)
            a_ids, b_ids = ch[0::2], ch[1::2]
            spl = np.repeat([0, 1, 2], n_split)
        else:
            a_l, b_l, s_l = [], [], []
            for s in range(3):
                pool = pools[s]
                if len(pool) < 2:
                    raise ValueError("Web pool too small for a split.")
                ia = rng.integers(0, len(pool), n_split[s])
                ib = (ia + rng.integers(1, len(pool), n_split[s])) % len(pool)
                a_l.append(pool[ia])
                b_l.append(pool[ib])
                s_l.append(np.full(n_split[s], s))
            a_ids, b_ids = np.concatenate(a_l), np.concatenate(b_l)
            spl = np.concatenate(s_l)

        X_parts.append(engineer(Xsrc[a_ids], Xsrc[b_ids]))
        y_parts.append(np.tile(lab, (len(a_ids), 1)))
        s_parts.append(spl)
        f_parts.extend(zip(a_ids.tolist(), b_ids.tolist()))
        o_parts.extend([f"single:{cls}"] * len(a_ids))

    X_single = np.vstack(X_parts)
    y_single = np.vstack(y_parts)
    split_single = np.concatenate(s_parts)

    X_all = np.vstack([X_syn, X_single])
    X_all[~np.isfinite(X_all)] = np.nan
    y_all = np.vstack([y_syn, y_single]).astype(int)
    split_all = np.concatenate([split_syn, split_single]).astype(int)
    flows_all = list(flows_syn) + f_parts
    origin = np.array(
        ["triple" if len(f) == 3 else "pair" for f in flows_syn] + o_parts)

    # --- leakage check: every source flow lives in exactly one split ---
    seen = {}
    for fl, s in zip(flows_all, split_all):
        for f in fl:
            if seen.setdefault(f, s) != s:
                raise AssertionError(f"Source flow {f} appears in 2 splits.")
    print("Leakage check passed: no source flow is shared across splits.")

    del Xsrc
    return X_all, y_all, split_all, origin, flows_all, feat_cols


# ============================================================
# 7. PREPROCESSING (fit on train only)
# ============================================================

def preprocess(X, split):
    from sklearn.preprocessing import StandardScaler

    tr = split == 0
    med = np.nanmedian(X[tr], axis=0)
    med = np.where(np.isnan(med), 0.0, med)

    def prep(A):
        A = np.where(np.isnan(A), med, A)
        return np.sign(A) * np.log1p(np.abs(A))      # signed log1p

    scaler = StandardScaler().fit(prep(X[tr]))

    def full(A):
        Z = scaler.transform(prep(A))
        return np.clip(Z, -10, 10).astype(np.float32)

    return full(X), {"median": med, "mean": scaler.mean_, "scale": scaler.scale_}


# ============================================================
# 8. METRICS
# ============================================================

def tune_thresholds(y_val, p_val):
    from sklearn.metrics import f1_score
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    thr = []
    for j in range(y_val.shape[1]):
        f = np.array([f1_score(y_val[:, j], p_val[:, j] >= t, zero_division=0)
                      for t in grid])
        best = np.flatnonzero(f >= f.max() - 1e-12)
        thr.append(float(grid[best[np.argmin(np.abs(grid[best] - 0.5))]]))
    return np.array(thr)


def evaluate(y_true, proba, thr):
    from sklearn.metrics import (
        precision_recall_fscore_support, roc_auc_score,
        average_precision_score, f1_score, hamming_loss, accuracy_score,
        jaccard_score, classification_report)

    thr = np.asarray(thr, dtype=float)
    y_pred = (proba >= thr).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0)

    rows = []
    for j, name in enumerate(LABELS):
        yt = y_true[:, j]
        rows.append({
            "label": name,
            "precision": prec[j], "recall": rec[j], "f1": f1[j],
            "roc_auc": roc_auc_score(yt, proba[:, j])
            if 0 < yt.sum() < len(yt) else np.nan,
            "pr_auc": average_precision_score(yt, proba[:, j])
            if yt.sum() > 0 else np.nan,
            "support": int(yt.sum()), "threshold": float(thr[j]),
        })
    per_label = pd.DataFrame(rows)

    ct, cp = to_combo(y_true), to_combo(y_pred)
    any_t, any_p = y_true.any(axis=1), y_pred.any(axis=1)

    overall = {
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "micro_f1": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "samples_f1": f1_score(y_true, y_pred, average="samples", zero_division=0),
        "exact_match": accuracy_score(y_true, y_pred),
        "hamming_loss": hamming_loss(y_true, y_pred),
        "jaccard_samples": jaccard_score(y_true, y_pred, average="samples",
                                         zero_division=0),
        "macro_pr_auc": float(np.nanmean(per_label["pr_auc"])),
        "macro_roc_auc": float(np.nanmean(per_label["roc_auc"])),
        "combo_macro_f1": f1_score(ct, cp, labels=list(range(8)),
                                   average="macro", zero_division=0),
        "any_attack_f1": f1_score(any_t, any_p, zero_division=0),
        "false_alarm_rate": float((any_p & ~any_t).sum() / max((~any_t).sum(), 1)),
        "missed_attack_rate": float((~any_p & any_t).sum() / max(any_t.sum(), 1)),
    }
    present = sorted(set(ct) | set(cp))
    combo_report = classification_report(
        ct, cp, labels=present,
        target_names=[COMBO_NAMES[i] for i in present],
        zero_division=0, digits=4)
    return {"per_label": per_label,
            "overall": {k: float(v) for k, v in overall.items()},
            "combo_report": combo_report, "ct": ct, "cp": cp}


def plot_confusion(ct, cp, title, path):
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(ct, cp, labels=list(range(8)))
    names = [COMBO_NAMES[i] for i in range(8)]
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(8)); ax.set_yticks(range(8))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    for i in range(8):
        for j in range(8):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)


def plot_history(history, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history["train_loss"], label="train")
    ax.plot(history["val_loss"], label="val")
    ax.set_xlabel("Epoch"); ax.set_ylabel("BCE loss")
    ax.set_title("FT-Transformer training curve"); ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)


# ============================================================
# 9. MODELS
# ============================================================

def run_baseline(Xtr, ytr, Xva, Xte):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.multioutput import MultiOutputClassifier

    print("\nTraining baseline: HistGradientBoosting (one model per label)...")
    clf = MultiOutputClassifier(
        HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                       random_state=SEED),
        n_jobs=-1)
    clf.fit(Xtr, ytr)

    def proba(X):
        return np.column_stack([p[:, 1] for p in clf.predict_proba(X)])

    return proba(Xva), proba(Xte)


def run_transformer(Xtr, ytr, Xva, yva, Xte):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nTraining FT-Transformer on {device}...")

    class FTTransformer(nn.Module):
        def __init__(self, n_features, n_labels=3, d=64, heads=4,
                     layers=3, drop=0.1):
            super().__init__()
            bound = 1 / np.sqrt(d)
            self.w = nn.Parameter(torch.empty(n_features, d).uniform_(-bound, bound))
            self.b = nn.Parameter(torch.empty(n_features, d).uniform_(-bound, bound))
            self.cls = nn.Parameter(torch.empty(1, 1, d).uniform_(-bound, bound))
            layer = nn.TransformerEncoderLayer(
                d, heads, dim_feedforward=2 * d, dropout=drop,
                activation="gelu", batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(
                layer, layers, enable_nested_tensor=False)
            self.head = nn.Sequential(
                nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, n_labels))

        def forward(self, x):                           # (B, F)
            tok = x.unsqueeze(-1) * self.w + self.b      # (B, F, d)
            tok = torch.cat([self.cls.expand(len(x), -1, -1), tok], dim=1)
            return self.head(self.encoder(tok)[:, 0])    # (B, n_labels)

    model = FTTransformer(Xtr.shape[1], len(LABELS), D_TOKEN, N_HEADS,
                          N_LAYERS, DROPOUT).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    pos = ytr.sum(axis=0)
    neg = len(ytr) - pos
    pos_weight = torch.tensor(neg / np.maximum(pos, 1), dtype=torch.float32,
                              device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=LR,
                            weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=5)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(Xtr),
                      torch.from_numpy(ytr.astype(np.float32))),
        batch_size=BATCH_SIZE, shuffle=True)
    yva_t = torch.from_numpy(yva.astype(np.float32)).to(device)

    def logits_of(X, bs=256):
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
            print(f"Epoch {epoch:3d} | train {tr_loss:.4f} | val {va_loss:.4f} "
                  f"| lr {opt.param_groups[0]['lr']:.1e}")
        if bad >= PATIENCE:
            print(f"Early stopping at epoch {epoch} "
                  f"(best val loss {best_val:.4f}).")
            break

    print(f"Training time: {time.time() - t0:.1f}s")
    model.load_state_dict(best_state)

    p_val = torch.sigmoid(logits_of(Xva)).cpu().numpy()
    p_test = torch.sigmoid(logits_of(Xte)).cpu().numpy()
    return model, history, p_val, p_test, best_state


# ============================================================
# 10. MAIN
# ============================================================

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    # ---------- data ----------
    X, y, split, origin, flows, feat_cols = build_dataset(rng)
    combo = to_combo(y)

    print("\nRows per split and label combination:")
    table = pd.crosstab(
        pd.Series([COMBO_NAMES[c] for c in combo], name="combo"),
        pd.Series([SPLIT_NAMES[s] for s in split], name="split"))
    print(table[SPLIT_NAMES].to_string())

    Xp, prep_params = preprocess(X, split)
    tr, va, te = split == 0, split == 1, split == 2
    Xtr, Xva, Xte = Xp[tr], Xp[va], Xp[te]
    ytr, yva, yte = y[tr], y[va], y[te]
    print(f"\nTrain {len(Xtr)} | Val {len(Xva)} | Test {len(Xte)} "
          f"| Features {Xtr.shape[1]}")

    # save the built dataset + split for reproducibility
    ds = pd.DataFrame(X, columns=feat_cols)
    for j, name in enumerate(LABELS):
        ds[name] = y[:, j]
    ds["combo"] = [COMBO_NAMES[c] for c in combo]
    ds["split"] = [SPLIT_NAMES[s] for s in split]
    ds["origin"] = origin
    ds["source_flows"] = [",".join(map(str, f)) for f in flows]
    ds.to_parquet(os.path.join(OUT_DIR, "training_dataset_8combos.parquet"),
                  index=False)
    np.savez(os.path.join(OUT_DIR, "preprocessing.npz"), **prep_params)

    # ---------- models ----------
    probas = {}
    history = None
    if RUN_BASELINE:
        probas["HistGradientBoosting"] = run_baseline(Xtr, ytr, Xva, Xte)
    if RUN_TRANSFORMER:
        model, history, pv, pt, best_state = run_transformer(
            Xtr, ytr, Xva, yva, Xte)
        probas["FT-Transformer"] = (pv, pt)
        import torch
        torch.save(best_state, os.path.join(OUT_DIR, "ft_transformer.pt"))
        plot_history(history, os.path.join(OUT_DIR, "training_curve.png"))
        with open(os.path.join(OUT_DIR, "history.json"), "w") as f:
            json.dump(history, f)

    # ---------- evaluation ----------
    summary_rows = []
    all_json = {}
    for name, (p_val, p_test) in probas.items():
        thr = tune_thresholds(yva, p_val)
        res_t = evaluate(yte, p_test, thr)
        res_d = evaluate(yte, p_test, np.array([0.5, 0.5, 0.5]))

        print("\n" + "=" * 72)
        print(f"{name} | TEST SET | thresholds tuned on validation: "
              f"{dict(zip(LABELS, thr))}")
        print("=" * 72)
        print(res_t["per_label"].round(4).to_string(index=False))
        print("\nOverall:")
        for k, v in res_t["overall"].items():
            print(f"  {k:20s} {v:.4f}")
        print("\nPer-combination report (8-way view of the 3 labels):")
        print(res_t["combo_report"])

        res_t["per_label"].to_csv(
            os.path.join(OUT_DIR, f"test_per_label_{name}.csv"), index=False)
        with open(os.path.join(OUT_DIR, f"test_combo_report_{name}.txt"), "w") as f:
            f.write(res_t["combo_report"])
        plot_confusion(res_t["ct"], res_t["cp"],
                       f"{name} - test confusion (label combinations)",
                       os.path.join(OUT_DIR, f"confusion_{name}.png"))

        summary_rows.append({"model": name, "threshold": "tuned", **res_t["overall"]})
        summary_rows.append({"model": name, "threshold": "0.5", **res_d["overall"]})
        all_json[name] = {
            "thresholds": dict(zip(LABELS, thr.tolist())),
            "tuned": res_t["overall"], "at_0.5": res_d["overall"],
            "per_label_tuned": res_t["per_label"].to_dict(orient="records"),
        }

    summary = pd.DataFrame(summary_rows)
    print("\n" + "=" * 72)
    print("MODEL COMPARISON (test set)")
    print("=" * 72)
    print(summary.round(4).to_string(index=False))
    summary.to_csv(os.path.join(OUT_DIR, "model_comparison.csv"), index=False)
    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
        json.dump(all_json, f, indent=2)

    print("\nNotes for the paper:")
    print(" - Rows are feature-level overlays of independent flows, not real "
          "simultaneous attacks.")
    print(" - Web has only 928 source flows, so Web-containing rows reuse "
          "flows within a split; Web results are optimistic and high-variance.")
    print(" - Splits are by source flow; thresholds were tuned on validation only.")

    print("\nSaved to:", os.path.abspath(OUT_DIR))
    for fn in sorted(os.listdir(OUT_DIR)):
        print(" -", fn)

    if DOWNLOAD_RESULTS:
        try:
            from google.colab import files
            shutil.make_archive(OUT_DIR, "zip", OUT_DIR)
            files.download(OUT_DIR + ".zip")
        except ImportError:
            print("\n(Not in Colab: results zip not downloaded.)")


if __name__ == "__main__":
    main()
