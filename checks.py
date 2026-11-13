"""Consistency checks for PMC11784821 that need no random-number generator (NumPy only,
except check 9, which replays the notebook's own recipe with np.random).

Run:  python checks.py
Every number the README quotes under "Supporting observations" is printed here.
"""

import csv
import difflib
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / "financial_reports.csv", encoding="utf-8")))
NUM = ["Revenue", "Net Income", "Earnings Per Share (EPS)", "Total Assets", "Total Liabilities",
       "Operating Income", "Cash Flow from Operations"]
X = np.array([[float(r[c]) for c in NUM] for r in rows])
REV, NI, EPS, TA, TL, OI, CF = X.T


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


print("1. The numeric cells carry 13-17 significant digits and equal np.random.uniform output exactly")
digits = [len(r[c].replace(".", "").lstrip("0")) for r in rows for c in NUM]
print(f"   {len(digits)} cells; significant digits min {min(digits)}, max {max(digits)}")
np.random.seed(42)
bounds = [(1e6, 5e7), (5e5, 2e7), (1, 10), (5e6, 1e8), (1e6, 5e7), (1e6, 2.5e7), (5e5, 2e7)]
same_text = 0
for c, (lo, hi) in zip(NUM, bounds):
    g = np.random.uniform(lo, hi, 100)
    same_text += sum(repr(float(v)) == r[c] for v, r in zip(g, rows))
print(f"   {same_text} of 700 cells: repr(generated) is the same text as the published cell")

print("2. Column ranges: every column lies inside round-number bounds, and fills them")
for c, (lo, hi), col in zip(NUM, bounds, X.T):
    print(f"   {c}: min {col.min():.6g}, max {col.max():.6g}; bounds [{lo:.6g}, {hi:.6g}); "
          f"gap to bounds {100 * (col.min() - lo) / (hi - lo):.2f}% / {100 * (hi - col.max()) / (hi - lo):.2f}% of the range")

print("3. The columns do not behave like financial statements")
print(f"   Net Income > Revenue in {(NI > REV).sum()} of 100 rows")
print(f"   Operating Income > Revenue in {(OI > REV).sum()} of 100 rows")
print(f"   Net Income > Operating Income in {(NI > OI).sum()} of 100 rows")
print(f"   Total Liabilities > Total Assets in {(TL > TA).sum()} of 100 rows")
cm = np.corrcoef(X.T)
np.fill_diagonal(cm, 0)
print(f"   largest |correlation| between any two of the 7 columns: {np.abs(cm).max():.3f} "
      f"(Net Income vs EPS: {np.corrcoef(NI, EPS)[0, 1]:.3f})")
by = {}
for r in rows:
    by.setdefault(r["Company Name"], []).append(float(r["Revenue"]))
for name in ("Toyota Motor Corporation", "Roche Holding AG"):
    v = by[name]
    print(f"   {name}: {len(v)} rows, Revenue from {min(v):,.0f} to {max(v):,.0f}")

print("4. Report Date: 100 equally spaced timestamps from 2020-01-01 to 2023-01-01")
def ns(text):
    base, _, frac = text.partition(".")
    return np.datetime64(base.replace(" ", "T"), "s").astype("int64") * 10**9 + int(frac or 0)
t = np.array([ns(r["Report Date"]) for r in rows])
first = np.datetime64("2020-01-01", "ns").astype("int64")
last = np.datetime64("2023-01-01", "ns").astype("int64")
ideal = np.array([first + (int(last) - int(first)) * k // 99 for k in range(100)])
print(f"   first {rows[0]['Report Date']}, last {rows[-1]['Report Date']}; "
      f"largest deviation from an even grid {np.abs(t - ideal).max():.1f} ns; "
      f"step {(t[1] - t[0]) / 86400e9:.3f} days")
print("   The paper says: \"The dataset spans over ten years\"; the dates span 3.0 years.")

# Table 3, Cluster 0 (copied from the article, section Results)
TABLE3_C0 = ["JPMorgan Chase & Co.", "Samsung Electronics", "Intel Corporation", "Apple Inc.",
             "Berkshire Hathaway Inc.", "Home Depot, Inc.", "Johnson & Johnson", "Roche Holding AG",
             "Amazon.com Inc.", "United Health Group Incorporated", "Toyota Motor Corporation", "Alphabet Inc.",
             "NVIDIA Corporation", "Microsoft Corporation", "Nestle SA", "Visa Inc.", "Procter & Gamble Co.",
             "Mastercard Incorporated", "Walmart Inc.", "Facebook, Inc."]
names = list(dict.fromkeys(r["Company Name"] for r in rows))
print("5. Company Name: 20 firms; they appear in the same order as Table 3's Cluster 0")
print(f"   {len(names)} distinct names in 100 rows; first-appearance order equals Table 3 Cluster 0 "
      f"order: {[norm(n) for n in names] == [norm(n) for n in TABLE3_C0]}")
print("   (for 100 independent draws from a list in a random order the chance of that is 1 in 20! = 1 in 2.4e18)")
counts = {n: sum(r["Company Name"] == n for r in rows) for n in names}
print(f"   rows per firm: min {min(counts.values())}, max {max(counts.values())}; "
      f"Textual Disclosures: {len({r['Textual Disclosures'] for r in rows})} distinct sentences, "
      f"longest {max(len(r['Textual Disclosures']) for r in rows)} characters")

# The list of 59 companies and the 5 sentences in the supplementary notebook (Supplemental
# Information 3, peerj-cs-11-2661-s003.ipynb, cell 1), copied from the open-access file.
NOTEBOOK_COMPANIES = [
    "JPMorgan Chase & Co.", "Samsung Electronics", "Intel Corporation", "Apple Inc.",
    "Berkshire Hathaway Inc.", "Home Depot, Inc.", "Johnson & Johnson", "Roche Holding AG",
    "Amazon.com Inc.", "UnitedHealth Group Incorporated", "Toyota Motor Corporation",
    "Alphabet Inc.", "NVIDIA Corporation", "Microsoft Corporation", "Nestle SA",
    "Visa Inc.", "Procter & Gamble Co.", "Mastercard Incorporated", "Walmart Inc.",
    "Facebook, Inc.", "Pfizer Inc.", "Cisco Systems, Inc.", "Exxon Mobil Corporation",
    "Chevron Corporation", "Pepsico, Inc.", "The Coca-Cola Company", "Bank of America Corporation",
    "Wells Fargo & Company", "AT&T Inc.", "Comcast Corporation", "Merck & Co., Inc.",
    "Abbott Laboratories", "AbbVie Inc.", "L'Oréal S.A.", "Unilever N.V.", "Prologis, Inc.",
    "Morgan Stanley", "Citigroup Inc.", "General Electric Company",
    "International Business Machines Corporation (IBM)", "Oracle Corporation", "Broadcom Inc.",
    "Qualcomm Inc.", "Texas Instruments Incorporated", "Salesforce.com, Inc.",
    "PayPal Holdings, Inc.", "Netflix, Inc.", "Adobe Inc.", "ASML Holding N.V.", "Tesla, Inc.",
    "General Motors Company", "Ford Motor Company", "Honda Motor Co., Ltd.",
    "Bayerische Motoren Werke AG (BMW)", "Daimler AG", "Nissan Motor Co., Ltd.",
    "Volkswagen AG", "Peugeot S.A.", "Renault S.A.",
]
NOTEBOOK_TEXTS = [
    "The company achieved remarkable growth due to new product launches.",
    "Revenue growth was driven by strategic investments.",
    "Net income exceeded analyst expectations, boosted by strong operational performance.",
    "The firm entered several new markets, expanding its global footprint.",
    "Investment in research and development remained high, underpinning future growth.",
]
print("6. The notebook's company list begins with the dataset's 20 firms, in the dataset's order")
print(f"   notebook list: {len(NOTEBOOK_COMPANIES)} companies; its first 20 equal the dataset's first-appearance "
      f"order: {[norm(n) for n in NOTEBOOK_COMPANIES[:20]] == [norm(n) for n in names]}")
print(f"   dataset sentences that are among the notebook's 5: "
      f"{len({r['Textual Disclosures'] for r in rows} & set(NOTEBOOK_TEXTS))} of "
      f"{len({r['Textual Disclosures'] for r in rows})}")
# Table 3, Clusters 1 and 2, in the article's order
T3_C1 = ["Pfizer Inc.", "Cisco Systems, Inc.", "Exxon Mobil Corporation", "Chevron Corporation", "Pepsico, Inc.",
         "The Coca-Cola Company", "Bank of America Corporation", "Wells Fargo & Company", "AT&T Inc.",
         "Comcast Corporation", "Merck & Co., Inc.", "Abbott Laboratories", "AbbVie Inc.", "L’Oréal S.A.",
         "Unilever N.V.", "Prologis, Inc.", "Morgan Stanley", "Citigroup Inc.", "General Electric Company",
         "International Business Machines Corp (IBM)"]
T3_C2 = ["Oracle Corporation", "Broadcom Inc.", "Qualcomm Inc.", "Texas Instruments Incorporated",
         "Salesforce.com, Inc.", "PayPal Holdings, Inc.", "Netflix, Inc.", "Adobe Inc.", "ASML Holding N.V.",
         "Tesla, Inc.", "General Motors Company", "Ford Motor Company", "Honda Motor Co., Ltd.",
         "Bayerische Motoren Werke AG (BMW)", "Daimler AG", "Nissan Motor Co., Ltd.", "Volkswagen AG",
         "Toyota Motor Corporation", "Peugeot S.A.", "Renault S.A"]
t3 = [norm(n) for n in TABLE3_C0 + T3_C1 + T3_C2]
nb = [norm(n) for n in NOTEBOOK_COMPANIES]
sm = difflib.SequenceMatcher(None, t3, nb, autojunk=False)
matched = sum(b.size for b in sm.get_matching_blocks())
print(f"   Table 3 lists {len(t3)} companies in three clusters of 20; {matched} of them follow the notebook's "
      f"list in the same order (the notebook list has {len(nb)})")
print("   The three clusters are consecutive runs of that list, not groups of firms with similar finances;")
print("   the dataset has only 20 firms, so it cannot fill Table 3's Clusters 1 and 2.")

print("7. Table 6 'Actual value' is not the dataset's mean")
T6 = [10_000_000, 2_000_000, 3.50, 50_000_000, 20_000_000, 4_000_000, 3_000_000]
for c, a, m in zip(NUM, T6, X.mean(0)):
    print(f"   {c}: Table 6 actual {a:,.2f}; dataset mean {m:,.2f}")

print("8. Table 10 does not follow from Table 7 with Table 4's formula (before - after) / before x 100")
T7 = {"Credit risk": (0.75, 0.20), "Liquidity risk": (0.70, 0.25), "Market risk": (0.65, 0.30),
      "Operational risk": (0.80, 0.35)}
T10 = {"Credit risk": 70, "Liquidity risk": 60, "Market risk": 55, "Operational risk": 65}
for k, (b, a) in T7.items():
    print(f"   {k}: computed {100 * (b - a) / b:.1f}%, Table 10 prints {T10[k]}%")

print("9. Figure 2 (page 17 of the PDF) histograms are drawn from these values")
FIG2 = {  # bar heights read off the 20-bar histograms, left to right
    "Revenue": [6, 7, 6, 9, 1, 5, 7, 5, 3, 4, 5, 3, 7, 2, 6, 6, 5, 3, 3, 7],
    "Net Income": [6, 3, 5, 4, 9, 5, 9, 3, 3, 1, 9, 2, 6, 5, 3, 3, 6, 4, 9, 5],
}
for c, fig in FIG2.items():
    h = np.histogram(X[:, NUM.index(c)], bins=20)[0].tolist()
    print(f"   {c}: np.histogram(..., bins=20) = {h}; read from the figure = {fig}; equal: {h == fig}")

print("10. The notebook's own recipe (Supplemental Information 3, cell 1) does not give this file")
np.random.seed(42)
comp = list(NOTEBOOK_COMPANIES)
np.random.shuffle(comp)
np.random.choice(comp, 100)
nb_rev = np.random.normal(3e7, 1e7, 100)
print(f"   seed 42, shuffle(59 names), choice(100), then normal(3e7, 1e7, 100) for Revenue: "
      f"{int((nb_rev == REV).sum())} of 100 equal the file's Revenue; its first value is {nb_rev[0]:,.0f}, the file's is {REV[0]:,.0f}")
print("   The notebook draws 'Revenue' from a normal distribution and its dates monthly (freq='M'); the file's")
print("   Revenue is uniform on [1e6, 5e7) and its dates are 100 equally spaced timestamps.")
