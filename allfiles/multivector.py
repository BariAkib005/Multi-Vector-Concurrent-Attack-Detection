"""Build synthetic multi-attack windows and train a baseline multi-label detector.
  python multivector.py --demo                      # fake toy data, checks the code runs
  python multivector.py --data data/cse-cic-ids2018 --test-data data/cic-ids2017
Label order: [DDoS, BruteForce, Web]
"""
import argparse, glob, itertools, os
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score

ATTACKS = ["DDoS", "BruteForce", "Web"]
COMBOS = list(itertools.product([0, 1], repeat=3))
FEATS = ["Flow Duration", "Tot Fwd Pkts", "Tot Bwd Pkts", "TotLen Fwd Pkts", "TotLen Bwd Pkts",
         "Pkt Len Mean", "Flow IAT Mean", "Flow IAT Std", "SYN Flag Cnt", "ACK Flag Cnt",
         "RST Flag Cnt", "PSH Flag Cnt", "Flow Byts/s", "Flow Pkts/s"]
COLS = FEATS + ["Dst Port", "Timestamp", "Label"]
RENAME_2017 = {"Destination Port": "Dst Port", "Total Fwd Packets": "Tot Fwd Pkts",
    "Total Backward Packets": "Tot Bwd Pkts", "Total Length of Fwd Packets": "TotLen Fwd Pkts",
    "Total Length of Bwd Packets": "TotLen Bwd Pkts", "Packet Length Mean": "Pkt Len Mean",
    "SYN Flag Count": "SYN Flag Cnt", "ACK Flag Count": "ACK Flag Cnt", "RST Flag Count": "RST Flag Cnt",
    "PSH Flag Count": "PSH Flag Cnt", "Flow Bytes/s": "Flow Byts/s", "Flow Packets/s": "Flow Pkts/s"}

def map_label(s):
    """DoS, Bot, Infiltration, PortScan etc. return None and are dropped."""
    s = str(s).strip().lower()
    if s == "benign": return "Benign"
    if "ddos" in s: return "DDoS"
    if "web" in s or "xss" in s or "sql" in s: return "Web"      # before brute force: "Brute Force -Web"
    if "bruteforce" in s or "patator" in s: return "BruteForce"
    return None

def load(folder, flows_per_window=50, benign_keep=20):
    """Return {class: [window DataFrames]}. Reads in chunks to fit in Colab memory."""
    parts = []
    files = sorted(glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True))
    if not files: raise SystemExit(f"No CSV files in {folder}")
    for n, path in enumerate(files):
        offset = 0
        for chunk in pd.read_csv(path, chunksize=200_000, low_memory=False, encoding="latin-1",
                                 usecols=lambda c: RENAME_2017.get(c.strip(), c.strip()) in COLS):
            chunk.columns = [RENAME_2017.get(c.strip(), c.strip()) for c in chunk.columns]
            row = np.arange(offset, offset + len(chunk)); offset += len(chunk)
            chunk["cls"] = chunk["Label"].map(map_label)
            if "Timestamp" in chunk:      # true 10-second windows
                t = pd.to_datetime(chunk["Timestamp"], dayfirst=True, errors="coerce")
                chunk["win"] = (t - pd.Timestamp("1970-01-01")) // pd.Timedelta("10s")
            else:                         # no timestamps: consecutive rows form a pseudo-window
                chunk["win"] = row // flows_per_window
            chunk = chunk.dropna(subset=["cls", "win"])
            # keep every attack window but only 1 in benign_keep benign windows
            chunk = chunk[(chunk.cls != "Benign") | (chunk.win.astype("int64") % benign_keep == 0)].copy()
            for c in FEATS + ["Dst Port"]:
                chunk[c] = pd.to_numeric(chunk[c], errors="coerce").astype("float32")
            chunk = chunk.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATS + ["Dst Port"])
            chunk["file"] = n
            parts.append(chunk[FEATS + ["Dst Port", "cls", "file", "win"]])
        print("read", os.path.basename(path))
    df = pd.concat(parts, ignore_index=True)
    pools = {c: [] for c in ["Benign"] + ATTACKS}
    for (c, _, _), g in df.groupby(["cls", "file", "win"], sort=True):
        pools[c].append(g[FEATS + ["Dst Port"]])
    return pools

def split(pools, frac=0.7):
    """Split source windows BEFORE overlaying, so no flow is in both train and test."""
    rng = np.random.default_rng(0)
    a, b = {}, {}
    for c, w in pools.items():
        if len(w) < 2: raise SystemExit(f"Need at least 2 '{c}' windows, found {len(w)}")
        idx = rng.permutation(len(w)); k = min(max(int(len(w) * frac), 1), len(w) - 1)
        a[c] = [w[i] for i in idx[:k]]; b[c] = [w[i] for i in idx[k:]]
    return a, b

def features(flows):
    x = flows[FEATS].to_numpy("float64")
    port = flows["Dst Port"].to_numpy()
    shares = [(port == p).mean() for p in (21, 22, 80, 443, 3389)]
    return np.concatenate([[len(x), len(np.unique(port))], shares,
                           x.sum(0), x.mean(0), x.std(0), x.max(0)])

def feature_names():
    return (["n_flows", "n_dst_ports"] + [f"share_port_{p}" for p in (21, 22, 80, 443, 3389)]
            + [f"{s}_{f}" for s in ("sum", "mean", "std", "max") for f in FEATS])

def synthesize(pools, combos, per_combo, seed, max_flows=2000):
    """Overlay benign background with one window of each active attack."""
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for combo in combos:
        for _ in range(per_combo):
            names = ["Benign"] + [a for a, on in zip(ATTACKS, combo) if on]
            picked = []
            for name in names:
                w = pools[name][rng.integers(len(pools[name]))]
                if len(w) > max_flows: w = w.sample(max_flows, random_state=int(rng.integers(1e9)))
                picked.append(w)
            X.append(features(pd.concat(picked))); Y.append(combo)
    return np.array(X), np.array(Y)

def report(name, model, X, Y):
    P = model.predict(X)
    f = f1_score(Y, P, average=None, zero_division=0)
    print(f"{name:34s} " + "  ".join(f"{a} F1={v:.3f}" for a, v in zip(ATTACKS, f))
          + f"  exact-match={accuracy_score(Y, P):.3f}")

def demo_data(folder):
    """FAKE flows shaped like CSE-CIC-IDS2018 CSVs. Only for testing the code."""
    rng = np.random.default_rng(1); os.makedirs(folder, exist_ok=True)
    spec = {"Benign": (30, 443, 1.0), "DDOS attack-HOIC": (300, 80, .3),
            "SSH-Bruteforce": (60, 22, 2.0), "SQL Injection": (8, 80, 4.0)}
    rows, t = [], pd.Timestamp("2026-01-01")
    for label, (n, port, scale) in spec.items():
        for _ in range(400 if label == "Benign" else 120):
            t += pd.Timedelta("10s")
            for _ in range(max(1, rng.poisson(n))):
                r = {f: round(float(rng.lognormal(3, 1) * scale), 3) for f in FEATS}
                r.update({"Dst Port": port if rng.random() < .8 else int(rng.choice([53, 80, 443, 22])),
                          "Timestamp": t.strftime("%d/%m/%Y %H:%M:%S"), "Label": label})
                rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(folder, "DEMO_fake_flows.csv"), index=False)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--test-data"); ap.add_argument("--demo", action="store_true")
    ap.add_argument("--out", default="output"); ap.add_argument("--per-combo", type=int, default=2000)
    a = ap.parse_args()
    if a.demo:
        a.data = os.path.join(a.out, "demo_raw"); demo_data(a.data)
        a.per_combo = min(a.per_combo, 200)
    if not a.data: ap.error("give --data or --demo")
    os.makedirs(a.out, exist_ok=True)
    train_pool, test_pool = split(load(a.data, benign_keep=1 if a.demo else 20))
    Xtr, Ytr = synthesize(train_pool, COMBOS, a.per_combo, seed=1)
    Xte, Yte = synthesize(test_pool, COMBOS, max(a.per_combo // 4, 1), seed=2)
    for name, X, Y in [("synthetic_train", Xtr, Ytr), ("synthetic_test", Xte, Yte)]:
        d = pd.DataFrame(X, columns=feature_names()); d[ATTACKS] = Y
        d.to_csv(os.path.join(a.out, name + ".csv"), index=False)
    def fit(X, Y): return RandomForestClassifier(100, n_jobs=-1, random_state=0).fit(X, Y)
    full = fit(Xtr, Ytr)
    report("Trained on all combinations", full, Xte, Yte)
    single = Ytr.sum(1) <= 1; multi = Yte.sum(1) >= 2
    report("Trained single, tested combined", fit(Xtr[single], Ytr[single]), Xte[multi], Yte[multi])
    joblib.dump({"model": full, "features": feature_names(), "labels": ATTACKS},
                os.path.join(a.out, "model.joblib"))
    if a.test_data:
        X, Y = synthesize(load(a.test_data, benign_keep=10), COMBOS, max(a.per_combo // 4, 1), seed=3)
        report("External test (second dataset)", full, X, Y)

if __name__ == "__main__":
    main()
