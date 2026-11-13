"""Regenerate the seven numeric columns of the supplementary dataset of PMC11784821 from
np.random.seed(42).

Paper: "Deep learning for enhanced risk management: a novel approach to analyzing financial
reports", PeerJ Computer Science 2025, 11:e2661. https://doi.org/10.7717/peerj-cs.2661

The supplementary dataset (Supplemental Information 1, peerj-cs-11-2661-s001.csv, copied to
financial_reports.csv) has 100 rows. Its seven numeric columns are seven consecutive calls
np.random.uniform(low, high, 100) on one stream seeded with 42, in column order:

    Revenue                     uniform(1e6, 5e7)    draws   0-99
    Net Income                  uniform(5e5, 2e7)    draws 100-199
    Earnings Per Share (EPS)    uniform(1,   10)     draws 200-299
    Total Assets                uniform(5e6, 1e8)    draws 300-399
    Total Liabilities           uniform(1e6, 5e7)    draws 400-499
    Operating Income            uniform(1e6, 2.5e7)  draws 500-599
    Cash Flow from Operations   uniform(5e5, 2e7)    draws 600-699

A cell counts as reproduced only when the published number, read as a double, equals the
generated double exactly (the file prints each value with 14-17 significant digits).

Run:  python replay.py      (needs only numpy; exits non-zero if any cell fails to reproduce)
Writes compare.csv: identifier columns, then published / generated / diff for each column.
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# column, low, high  (np.random.uniform(low, high, 100), drawn in this order)
RECIPE = [
    ("Revenue", 1_000_000, 50_000_000),
    ("Net Income", 500_000, 20_000_000),
    ("Earnings Per Share (EPS)", 1, 10),
    ("Total Assets", 5_000_000, 100_000_000),
    ("Total Liabilities", 1_000_000, 50_000_000),
    ("Operating Income", 1_000_000, 25_000_000),
    ("Cash Flow from Operations", 500_000, 20_000_000),
]
N = 100

np.random.seed(42)
generated = {col: np.random.uniform(low, high, N) for col, low, high in RECIPE}

rows = list(csv.DictReader(open(HERE / "financial_reports.csv", encoding="utf-8")))
assert len(rows) == N, f"expected {N} rows, found {len(rows)}"

out = []
tally = {}
for i, r in enumerate(rows):
    line = {"row": i + 1, "Company Name": r["Company Name"], "Report Date": r["Report Date"]}
    for col, _, _ in RECIPE:
        pub = float(r[col])
        gen = float(generated[col][i])
        ok = pub == gen
        k = tally.setdefault(col, [0, 0])
        k[0] += ok
        k[1] += 1
        d = pub - gen
        line[f"{col}_published"] = r[col]
        line[f"{col}_generated"] = repr(gen)
        line[f"{col}_diff"] = "0" if d == 0 else f"{d:.2e}"
    out.append(line)

with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)

for col, (ok, n) in tally.items():
    print(f"{col}: {ok} of {n} reproduced")
tot_ok = sum(v[0] for v in tally.values())
tot_n = sum(v[1] for v in tally.values())
print()
print(f"{tot_ok} of {tot_n} cells reproduced exactly (np.random.seed(42); 7 x np.random.uniform(low, high, 100)).")
sys.exit(0 if tot_ok == tot_n else 1)
