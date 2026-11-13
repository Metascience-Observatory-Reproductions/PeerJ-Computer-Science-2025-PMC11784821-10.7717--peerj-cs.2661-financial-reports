"""Try to reproduce the two categorical columns (Company Name, Textual Disclosures).

Neither is reproduced. This script is the evidence: it tries every reading of "100 independent
random choices from the column's own list" that a NumPy or Python script could produce, and
prints the number of hits (a hit = the index sequence maps one-to-one onto the column's values).

  * np.random.randint(0, L, 100) / np.random.choice(list, 100) after np.random.seed(s), for
    s in 0..1999 and L = 20 (Company Name) or 10 (Textual Disclosures);
  * the same, after first consuming k 32-bit words of the seed-42 stream, k = 0..3999 (this
    covers "after the seven uniform columns", k = 1400, and any other number of earlier draws);
  * random.Random(s).randrange(L) x 100 for s in 0..1999;
  * floor(L * u) for the seed-42 uniform stream, at every offset 0..1999.

Run:  python search_categorical.py     (under a minute; NumPy only)
"""

import csv
import random
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / "financial_reports.csv", encoding="utf-8")))
COLS = [("Company Name", 20), ("Textual Disclosures", 10)]


def one_to_one(idx, col):
    m = {}
    for i, v in zip(idx, col):
        if m.setdefault(int(i), v) != v:
            return False
    return len(set(m.values())) == len(m)


hits = {c: [] for c, _ in COLS}
tried = {c: 0 for c, _ in COLS}
for name, L in COLS:
    col = [r[name] for r in rows]
    for seed in range(2000):
        rs = np.random.RandomState(seed)
        tried[name] += 1
        if one_to_one(rs.randint(0, L, 100), col):
            hits[name].append(f"randint seed {seed}")
        r = random.Random(seed)
        tried[name] += 1
        if one_to_one([r.randrange(L) for _ in range(100)], col):
            hits[name].append(f"random.randrange seed {seed}")
    for k in range(4000):
        rs = np.random.RandomState(42)
        if k:
            rs.randint(0, 2**32, size=k, dtype=np.uint32)   # consume k 32-bit words
        tried[name] += 1
        if one_to_one(rs.randint(0, L, 100), col):
            hits[name].append(f"randint seed 42 after {k} words")
    u = np.random.RandomState(42).random_sample(2100)
    for off in range(2000):
        tried[name] += 1
        if one_to_one(np.floor(u[off:off + 100] * L), col):
            hits[name].append(f"floor(L*u) seed 42 offset {off}")
    print(f"{name}: {tried[name]} recipes tried, {len(hits[name])} reproduce the column"
          + (f": {hits[name]}" if hits[name] else ""))
