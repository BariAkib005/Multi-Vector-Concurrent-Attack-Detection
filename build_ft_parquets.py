"""Build the 3 parquet files expected by train_ft_transformer.py from raw CSE-CIC-IDS2018 CSVs.

Outputs:
  datasets/Single_Attacks_and_Benign.parquet       (balanced raw 68-feature flows + Group)
  paired_datasets/all_paired_attacks.parquet       (3 pairs x 450 rows, 272 features + SourceRow1/2)
  paired_datasets/BruteForce_DDoS_Web_triple.parquet (450 triple rows, 272 features + SourceRow1/2/3)
"""

import glob
import os
import time
import numpy as np
import pandas as pd

DATA_DIR = os.path.join("data", "cse-cic-ids2018")
OUT_SOURCE = os.path.join("datasets", "Single_Attacks_and_Benign.parquet")
OUT_PAIRS = os.path.join("paired_datasets", "all_paired_attacks.parquet")
OUT_TRIPLE = os.path.join("paired_datasets", "BruteForce_DDoS_Web_triple.parquet")

SEED = 42
MAX_PER_NON_WEB = 50_000   # balanced cap per class (Web keeps all ~928 flows)
N_PER_PAIR = 450           # matches N_SINGLE_ROWS = 450 in train_ft_transformer.py
N_TRIPLE = 450

EXCLUDE_COLS = {
    "Label", "Timestamp", "Flow ID", "Src IP", "Src Port", "Dst IP",
    "Dst Port", "Protocol",
}
STATS = ["mean", "min", "max", "absdiff"]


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


def find_common_columns(csv_files):
    common = None
    for p in csv_files:
        cols = [c.strip() for c in pd.read_csv(p, nrows=0, encoding="latin-1").columns]
        common = set(cols) if common is None else (common & set(cols))
    # Preserve canonical column order from the first 80-col file
    ref = [c.strip() for c in pd.read_csv(csv_files[0], nrows=0, encoding="latin-1").columns]
    ordered = [c for c in ref if c in common and c not in EXCLUDE_COLS]
    return ordered


def reservoir_collect(csv_files, feat_cols):
    """Stream all CSVs once, keeping all Web flows and reservoir-sampling up to
    MAX_PER_NON_WEB flows per non-Web class uniformly across the full dataset."""
    rng = np.random.default_rng(SEED)
    use_cols = set(feat_cols) | {"Label"}

    # First pass: count exact totals per class across all files (fast, Label only)
    counts = {"Benign": 0, "DDoS": 0, "BruteForce": 0, "Web": 0}
    raw_label_counts = {}
    for p in csv_files:
        for chunk in pd.read_csv(p, chunksize=300_000, usecols=["Label"],
                                 low_memory=False, encoding="latin-1"):
            vc = chunk["Label"].astype(str).str.strip().value_counts()
            for lbl, cnt in vc.items():
                raw_label_counts[lbl] = raw_label_counts.get(lbl, 0) + int(cnt)
                grp = map_label(lbl)
                if grp is not None:
                    counts[grp] += int(cnt)
    print("Total valid flows per mapped class in CSE-CIC-IDS2018:", counts, flush=True)
    for k, v in sorted(raw_label_counts.items(), key=lambda kv: -kv[1]):
        if map_label(k) is not None:
            print(f"  {k:30s} -> {map_label(k):10s} : {v:,}", flush=True)

    # Compute sampling probabilities to grab slightly above MAX_PER_NON_WEB, then trim exactly
    keep_prob = {
        cls: 1.0 if (cls == "Web" or counts[cls] <= MAX_PER_NON_WEB)
        else min(1.0, (MAX_PER_NON_WEB * 1.15) / counts[cls])
        for cls in counts
    }

    collected = {cls: [] for cls in counts}
    for p in csv_files:
        print(f"Reading {os.path.basename(p)}...", flush=True)
        for chunk in pd.read_csv(p, chunksize=250_000, low_memory=False, encoding="latin-1",
                                 usecols=lambda c: c.strip() in use_cols):
            chunk.columns = [c.strip() for c in chunk.columns]
            grp = chunk["Label"].map(map_label)
            mask_valid = grp.notna()
            if not mask_valid.any():
                continue
            chunk = chunk.loc[mask_valid].copy()
            grp = grp.loc[mask_valid]

            for cls, prob in keep_prob.items():
                m = (grp == cls).to_numpy()
                if not m.any():
                    continue
                sub = chunk.loc[m, feat_cols]
                if prob < 1.0:
                    take = rng.random(len(sub)) < prob
                    if not take.any():
                        continue
                    sub = sub.loc[take]
                sub = sub.apply(pd.to_numeric, errors="coerce").astype(np.float32)
                sub["Group"] = cls
                collected[cls].append(sub)

    parts = []
    for cls in ("Benign", "DDoS", "BruteForce", "Web"):
        df_c = pd.concat(collected[cls], ignore_index=True)
        if cls != "Web" and len(df_c) > MAX_PER_NON_WEB:
            idx = rng.choice(len(df_c), size=MAX_PER_NON_WEB, replace=False)
            df_c = df_c.iloc[idx].reset_index(drop=True)
        print(f"Sampled {cls:10s}: {len(df_c):,} rows", flush=True)
        parts.append(df_c)

    src = pd.concat(parts, ignore_index=True)
    # Shuffle source rows reproducibly so row indices are mixed across classes
    src = src.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    # Drop constant / zero-variance numeric columns so feature count matches clean 68-feature set
    X_tmp = src[feat_cols].to_numpy(dtype=np.float32)
    X_tmp[~np.isfinite(X_tmp)] = np.nan
    stds = np.nanstd(X_tmp, axis=0)
    keep_feats = [f for f, s in zip(feat_cols, stds) if np.isfinite(s) and s > 0.0]
    dropped = [f for f in feat_cols if f not in keep_feats]
    print(f"Numeric features kept: {len(keep_feats)} (dropped {len(dropped)} zero-variance: {dropped})", flush=True)

    # Replace inf with NaN cleanly
    for f in keep_feats:
        col = src[f].to_numpy(dtype=np.float32, copy=True)
        col[~np.isfinite(col)] = np.nan
        src[f] = col

    src = src[keep_feats + ["Group"]]
    return src, keep_feats


def engineer_pair_df(Xsrc, ids_a, ids_b, feats, label_tuple):
    a = Xsrc[ids_a]
    b = Xsrc[ids_b]
    mean = (a + b) / 2.0
    mn = np.fmin(a, b)
    mx = np.fmax(a, b)
    ad = np.abs(a - b)
    arr = np.stack([mean, mn, mx, ad], axis=2).reshape(len(ids_a), -1).astype(np.float32)
    cols = [f"{s}__{f}" for f in feats for s in STATS]
    df = pd.DataFrame(arr, columns=cols)
    df["SourceRow1"] = ids_a.astype(np.int64)
    df["SourceRow2"] = ids_b.astype(np.int64)
    df["DDoS"] = label_tuple[0]
    df["BruteForce"] = label_tuple[1]
    df["Web"] = label_tuple[2]
    return df


def engineer_triple_df(Xsrc, ids_a, ids_b, ids_c, feats):
    a, b, c = Xsrc[ids_a], Xsrc[ids_b], Xsrc[ids_c]
    mean = (a + b + c) / 3.0
    mn = np.fmin(np.fmin(a, b), c)
    mx = np.fmax(np.fmax(a, b), c)
    ad = mx - mn
    arr = np.stack([mean, mn, mx, ad], axis=2).reshape(len(ids_a), -1).astype(np.float32)
    cols = [f"{s}__{f}" for f in feats for s in STATS]
    df = pd.DataFrame(arr, columns=cols)
    df["SourceRow1"] = ids_a.astype(np.int64)
    df["SourceRow2"] = ids_b.astype(np.int64)
    df["SourceRow3"] = ids_c.astype(np.int64)
    df["DDoS"] = 1
    df["BruteForce"] = 1
    df["Web"] = 1
    return df


def main():
    t0 = time.time()
    csv_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"No CSVs found in {DATA_DIR}")

    feat_cols = find_common_columns(csv_files)
    print(f"Found {len(csv_files)} CSVs, {len(feat_cols)} candidate common numeric columns.", flush=True)

    src, feats = reservoir_collect(csv_files, feat_cols)

    os.makedirs(os.path.dirname(OUT_SOURCE), exist_ok=True)
    os.makedirs(os.path.dirname(OUT_PAIRS), exist_ok=True)
    src.to_parquet(OUT_SOURCE, index=False)
    print(f"Saved {OUT_SOURCE}: {src.shape}", flush=True)

    # Extract index arrays per class
    rng = np.random.default_rng(SEED + 1)
    Xsrc = src[feats].to_numpy(dtype=np.float32)
    grp = src["Group"].to_numpy()

    ddos_ids = rng.permutation(np.flatnonzero(grp == "DDoS"))
    bf_ids = rng.permutation(np.flatnonzero(grp == "BruteForce"))
    web_ids = rng.permutation(np.flatnonzero(grp == "Web"))

    # Disjoint DDoS and BruteForce slices across pairs and triple so connected components stay small
    d_ptr = 0
    b_ptr = 0

    # Pair 1: DDoS + BruteForce
    p1_d = ddos_ids[d_ptr:d_ptr + N_PER_PAIR]; d_ptr += N_PER_PAIR
    p1_b = bf_ids[b_ptr:b_ptr + N_PER_PAIR]; b_ptr += N_PER_PAIR
    df_db = engineer_pair_df(Xsrc, p1_d, p1_b, feats, (1, 1, 0))

    # Pair 2: DDoS + Web (first 450 Web flows)
    p2_d = ddos_ids[d_ptr:d_ptr + N_PER_PAIR]; d_ptr += N_PER_PAIR
    p2_w = web_ids[:N_PER_PAIR]
    df_dw = engineer_pair_df(Xsrc, p2_d, p2_w, feats, (1, 0, 1))

    # Pair 3: BruteForce + Web (next 450 disjoint Web flows -> 900 used, ~28 left free)
    p3_b = bf_ids[b_ptr:b_ptr + N_PER_PAIR]; b_ptr += N_PER_PAIR
    p3_w = web_ids[N_PER_PAIR:2 * N_PER_PAIR]
    df_bw = engineer_pair_df(Xsrc, p3_b, p3_w, feats, (0, 1, 1))

    pairs_df = pd.concat([df_db, df_dw, df_bw], ignore_index=True)
    pairs_df.to_parquet(OUT_PAIRS, index=False)
    print(f"Saved {OUT_PAIRS}: {pairs_df.shape}", flush=True)

    # Triple: DDoS + BruteForce + Web (disjoint DDoS & BF; Web sampled without replacement from all Web flows)
    t_d = ddos_ids[d_ptr:d_ptr + N_TRIPLE]; d_ptr += N_TRIPLE
    t_b = bf_ids[b_ptr:b_ptr + N_TRIPLE]; b_ptr += N_TRIPLE
    t_w = rng.choice(web_ids, size=N_TRIPLE, replace=False)
    triple_df = engineer_triple_df(Xsrc, t_d, t_b, t_w, feats)
    triple_df.to_parquet(OUT_TRIPLE, index=False)
    print(f"Saved {OUT_TRIPLE}: {triple_df.shape}", flush=True)

    print(f"Done building parquets in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
