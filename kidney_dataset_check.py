"""
Checks whether blood values in the UCI Chronic Kidney Disease dataset behave like real measurements.

Run:  pip install pandas numpy    then    python kidney_dataset_check.py

Uses the official UCI file if it can be downloaded, otherwise the copy in data/.
Real-world comparison: CDC NHANES 2015-2016 blood counts, also in data/.

Background: hemoglobin (g/dL) and packed cell volume, PCV (%), both measure how much
red-cell material is in the same blood sample, so in real people they rise and fall
together. MCHC = hemoglobin / PCV * 100 is the hemoglobin concentration inside red
cells; it is about 32-36 in health and values above ~38 usually signal a lab artifact.
"""
import io
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

UCI = "https://archive.ics.uci.edu/static/public/336/data.csv"
HERE = Path(__file__).resolve().parent / "data"
MIRROR = HERE / "kidney_disease.csv"
NHANES = HERE / "nhanes_2015_2016_hgb_hct.csv"


def read_csv(url):
    """Read a file from this folder, or download it with Python. If that fails (common
    on Macs whose Python lacks certificates), use curl, which checks certificates itself."""
    if isinstance(url, Path):
        return pd.read_csv(url)
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            raw = r.read()
    except OSError:
        raw = subprocess.run(["curl", "-fsSL", "--max-time", "120", url],
                             check=True, capture_output=True).stdout
    return pd.read_csv(io.BytesIO(raw))


def load_kidney():
    for name, url in (("official UCI file", UCI), ("copy in this folder", MIRROR)):
        try:
            d = read_csv(url)
            d.columns = [c.strip().lower() for c in d.columns]
            label = "class" if "class" in d else "classification"
            d["label"] = d[label].astype(str).str.strip()
            for c in ("hemo", "pcv", "sod", "pot", "sc"):
                d[c] = pd.to_numeric(d[c].astype(str).str.strip(), errors="coerce")
            print(f"Loaded {name}: {len(d)} rows, {d.label.value_counts().to_dict()}")
            return d
        except Exception as e:
            print(f"Could not use {name}: {e}")
    raise SystemExit("No copy of the dataset could be loaded.")


def report(name, hb, pcv):
    t = pd.DataFrame({"hb": hb, "pcv": pcv}).dropna()
    r = t.hb.corr(t.pcv)
    mchc = t.hb / t.pcv * 100
    print(f"{name:44} n={len(t):5}  correlation={r:5.2f}  "
          f"MCHC {mchc.min():.1f}-{mchc.max():.1f}  above 38: {(mchc > 38).sum()}")
    return t, r


rng = np.random.default_rng(0)
d = load_kidney()
sick, well = d[d.label == "ckd"], d[d.label == "notckd"]

print("\n1. Hemoglobin vs packed cell volume")
report("Dataset: kidney patients", sick.hemo, sick.pcv)
w, r_well = report("Dataset: people without kidney disease", well.hemo, well.pcv)
n = read_csv(NHANES)
report("Real people (NHANES, all)", n.LBXHGB, n.LBXHCT)
box = n[n.LBXHGB.between(13, 17.8) & n.LBXHCT.between(40, 54)]
b, _ = report("Real people cut to the controls' ranges", box.LBXHGB, box.LBXHCT.round())

print("\n2. Could a small real sample look like this by luck?")
v = b.values
draws = [np.corrcoef(v[rng.choice(len(v), len(w), False)].T)[0, 1] for _ in range(20000)]
print(f"   Lowest correlation in 20,000 samples of {len(w)} real people: {min(draws):.2f}")
print(f"   The dataset's controls: {r_well:.2f}")

print("\n3. Does pairing the two values by row carry any information?")
obs = (w.hb / w.pcv).std()
sh = np.array([(w.hb.values / rng.permutation(w.pcv.values)).std() for _ in range(20000)])
print(f"   {100 * (sh <= obs).mean():.0f}% of random re-pairings look MORE realistic "
      "than the original rows (real data: ~0%)")

print("\n4. Pile-up on round range limits (controls)")
for c, lo, hi, nm in (("sod", 135, 150, "Sodium"), ("pot", 3.5, 5.0, "Potassium")):
    x = well[c].dropna()
    print(f"   {nm}: {x.isin([lo, hi]).sum()} of {len(x)} are exactly {lo} or {hi}")
print(f"   Controls with hemoglobin below 13: {(well.hemo < 13).sum()} of {well.hemo.notna().sum()}")
