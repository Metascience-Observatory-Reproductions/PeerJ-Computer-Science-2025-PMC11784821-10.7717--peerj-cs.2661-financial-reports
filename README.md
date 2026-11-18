# Reproducing data in "Deep learning for enhanced risk management: a novel approach to analyzing financial reports" with a random number generator

**Summary**

- All **700 numeric cells** of the paper's supplementary dataset (Supplemental Information 1, `peerj-cs-11-2661-s001.csv`: Revenue, Net Income, EPS, Total Assets, Total Liabilities, Operating Income and Cash Flow from Operations, 100 rows each) equal, to the last printed digit, seven consecutive `np.random.uniform(low, high, 100)` calls after `np.random.seed(42)`.
- The bounds are round numbers (for example Revenue from 1,000,000 to 50,000,000, EPS from 1 to 10).
- The article describes the dataset as "financial reports of different companies", with revenue and income "reported in USD". It also calls Supplemental Information 3 "Computer Simulation Codes", and that notebook has a comment "Generate synthetic dataset" above a different recipe. The article text never says the dataset is synthetic.
- The article's Figure 2 histograms are drawn from these values (20-bar counts of Revenue and Net Income match exactly).

## Paper

Shi X., Zhang Y., Yu M., Zhang L. "Deep learning for enhanced risk management: a novel approach to analyzing financial reports." *PeerJ Computer Science* 2025; 11: e2661.
[doi:10.7717/peerj-cs.2661](https://doi.org/10.7717/peerj-cs.2661) · [Europe PMC](https://europepmc.org/article/PMC/PMC11784821).

## Dataset

`financial_reports.csv` is Supplemental Information 1 ("Dataset"), copied unchanged: 100 rows with the columns Company Name, Report Date, the seven numeric columns above, and Textual Disclosures.

What the paper says about it:

- Dataset description: "This work’s data set is made up of a large number of documents containing financial reports of different companies."
- Table 2 (Feature description): "Total revenue reported in USD", "Net income reported in USD", "Cash flow from operating activities in USD", "Full text of financial disclosures".
- "The dataset spans over ten years, encompassing various economic conditions, which allows for robust model training and validation."
- Data Availability: "The dataset used for training and the python codes used for simulation are available in the Supplemental Files."
- The supplements are listed as "Supplemental Information 1 Dataset." and "Supplemental Information 3 Computer Simulation Codes." Supplement 3 is a Jupyter notebook (`peerj-cs-11-2661-s003.ipynb`).

The dataset is the input of the clustering, prediction and risk analyses in the Results, and Figure 2 plots its distributions.

## Finding

```python
import numpy as np
np.random.seed(42)
revenue      = np.random.uniform(1_000_000, 50_000_000, 100)   # draws   0-99
net_income   = np.random.uniform(500_000,   20_000_000, 100)   # draws 100-199
eps          = np.random.uniform(1,         10,         100)   # draws 200-299
total_assets = np.random.uniform(5_000_000, 100_000_000, 100)  # draws 300-399
total_liab   = np.random.uniform(1_000_000, 50_000_000, 100)   # draws 400-499
operating    = np.random.uniform(1_000_000, 25_000_000, 100)   # draws 500-599
cash_flow    = np.random.uniform(500_000,   20_000_000, 100)   # draws 600-699
```

- **700 of 700 cells.** The seven columns are consecutive blocks of one stream, in spreadsheet column order. The file prints each value with 13 to 17 significant digits, and every generated double equals the published one exactly. The text of `repr(generated)` is identical to the cell text in all 700 cells.
- **Ranges.** Each column fills its bounds and does not leave them. For example Revenue runs from 1,270,584 to 49,357,460 and EPS from 1.05 to 9.91.
- **Derived columns.** None. All seven are drawn directly, with no rounding.
- **Not said in the article.** The article text does not say any of these columns was generated.
- **Report Date** is not random: it is 100 equally spaced timestamps from 2020-01-01 to 2023-01-01 (check 4).

Run `python replay.py` (NumPy only). It writes `compare.csv` and exits non-zero on any mismatch. It prints:

    700 of 700 cells reproduced exactly (np.random.seed(42); 7 x np.random.uniform(low, high, 100)).

### Published vs generated values

Rows 1, 2, 99 and 100, as printed in the file and as generated. `compare.csv` has all 100 rows and the differences (all 0).

<table>
<tr><th>Row</th><th></th><th>Revenue</th><th>Net Income</th><th>Earnings Per Share (EPS)</th><th>Total Assets</th><th>Total Liabilities</th><th>Operating Income</th><th>Cash Flow from Operations</th></tr>
<tr><td rowspan="2">1</td><td>published</td><td>19352465.82352076</td><td>1112869.1208913177</td><td>6.77828481538859</td><td>9909763.511017732</td><td>6053069.572960698</td><td>17755881.136473883</td><td>3794233.7299072086</td></tr>
<tr><td>generated</td><td>19352465.82352076</td><td>1112869.1208913177</td><td>6.77828481538859</td><td>9909763.511017732</td><td>6053069.572960698</td><td>17755881.136473883</td><td>3794233.7299072086</td></tr>
<tr><td rowspan="2">2</td><td>published</td><td>47585001.01408589</td><td>12910003.019643718</td><td>1.7572596849554394</td><td>55478689.99897406</td><td>45225092.42729877</td><td>13866312.792258888</td><td>5932511.611123193</td></tr>
<tr><td>generated</td><td>47585001.01408589</td><td>12910003.019643718</td><td>1.7572596849554394</td><td>55478689.99897406</td><td>45225092.42729877</td><td>13866312.792258888</td><td>5932511.611123193</td></tr>
<tr><td rowspan="2">99</td><td>published</td><td>2245537.2104606642</td><td>17798185.273169786</td><td>6.606014282371002</td><td>76332751.44019225</td><td>48745345.57564216</td><td>5614936.451408098</td><td>3510072.947846945</td></tr>
<tr><td>generated</td><td>2245537.2104606642</td><td>17798185.273169786</td><td>6.606014282371002</td><td>76332751.44019225</td><td>48745345.57564216</td><td>5614936.451408098</td><td>3510072.947846945</td></tr>
<tr><td rowspan="2">100</td><td>published</td><td>6286679.922671918</td><td>15707573.144223666</td><td>1.768127184943912</td><td>76681573.03804483</td><td>49324326.47950054</td><td>1980846.7903954927</td><td>9882231.986168941</td></tr>
<tr><td>generated</td><td>6286679.922671918</td><td>15707573.144223666</td><td>1.768127184943912</td><td>76681573.03804483</td><td>49324326.47950054</td><td>1980846.7903954927</td><td>9882231.986168941</td></tr>
</table>

## Supporting observations (`python checks.py`)

1. **The cells equal the generator's output at full precision.** 700 of 700 cells have `repr(generated)` identical to the printed text, with 13 to 17 significant digits each.
2. **The columns do not behave like financial statements.**
   - Net Income exceeds Revenue in 23 of 100 rows, Operating Income exceeds Revenue in 27, and Total Liabilities exceed Total Assets in 14.
   - The largest correlation between any two of the seven columns is 0.250. Net Income and EPS correlate at -0.146.
   - The same firm's Revenue varies widely: Toyota Motor Corporation, 9 rows, from 1,270,584 to 35,948,995.
3. **Report Date does not match the paper's description.** The dates span 3.0 years in steps of 11.07 days. The paper says the dataset "spans over ten years".
4. **Table 3's Cluster 0 is the dataset's company list.** The 20 firms appear in the file in the same first-appearance order as Table 3's Cluster 0 (a 1-in-20! coincidence if the order were random). Table 3 lists 60 companies, but the file has only these 20.
5. **Table 3 follows the notebook's company list, not a clustering.** The notebook (Supplement 3) lists 59 companies, starting with those 20 in that order. Table 3's three clusters of 20 follow that list in order (58 of 60 entries in sequence; Toyota appears in Cluster 0 and again in Cluster 2, and one IBM entry is worded differently).
6. **Table 6's "Actual value" is not the dataset's mean.** Revenue 10,000,000 in Table 6, against a dataset mean of 24,038,856. Net Income 2,000,000 against 10,207,719. EPS 3.50 against 5.66. Only Total Assets is close (50,000,000 against 51,659,149).
7. **Table 10 does not follow from Table 7** with Table 4's formula: credit risk 73.3% computed against 70% printed, liquidity 64.3% against 60%, market 53.8% against 55%, operational 56.3% against 65%.
8. **Figure 2 is drawn from these values.** The 20-bar histograms of Revenue and Net Income, read off page 17 of the PDF by eye, equal `np.histogram(column, bins=20)` bar for bar (Revenue 6, 7, 6, 9, 1, 5, 7, ...; Net Income 6, 3, 5, 4, 9, 5, 9, ...).
9. **The notebook's own recipe does not give this file.** In Supplement 3, `np.random.seed(42)` is followed by `np.random.normal(3e7, 1e7, ...)` for Revenue, a 59-company list with `shuffle` and `choice`, five sentences and monthly dates. Replaying that recipe gives 0 of 100 matching Revenue values. The file's columns are uniform, its dates are different, its 10 sentences are not the notebook's 5.

## What the supplementary notebook says

Cell 1 of Supplement 3 begins `# Generate synthetic dataset`. Further comments read "# Random target for illustration", "# Loss plot for training and testing (synthetic values)" and "# Actual vs Predicted plots (random data for illustration)". These comments are in a supplementary file and not in the article, and the recipe they sit beside differs from the one that reproduces the published file (check 9). The article's Data Availability statement does refer to "the python codes used for simulation".

## Not explained

- **Company Name and Textual Disclosures** (200 cells) are not reproduced. `python search_categorical.py` (output in `screen/search_categorical.txt`) tries 10,000 NumPy and Python recipes for each column (random indices at seeds 0-1999 and after 0-3,999 skipped words of the seed-42 stream, `floor(L*u)` at every offset) and finds none. They may have been assigned by another program, or by hand.
- **Table 3's clusters** (observation 5) and **Tables 5 to 10** cannot be recomputed from the dataset, and the article gives no code for them in the supplement.
- **Why the notebook and the dataset differ.** The notebook that is supplied does not generate the dataset that is supplied.

## Open checks

- Whether an earlier version of this work (thesis, preprint) contains the table. None was searched for beyond the article and its supplements.
- Whether the "Actual vs predicted" values (Figure 12, Table 6) or the risk tables (Tables 7 to 10) come from a different data source.
- The Figure 2 total-assets scatter plot and the other figures were not compared with the dataset.

## Technical notes

- `np.random.uniform(low, high, n)` on the legacy `RandomState` is `low + (high - low) * u`, where each `u` combines two 32-bit Mersenne Twister outputs into one 53-bit double. Seed 42 is `init_genrand(42)`, the same state MATLAB's `rng(42)` creates, so the `u` equal MATLAB's `rand` (the generated kit below has an Octave replay).
- Seven blocks of 100 doubles use stream positions 0 to 699 (1,400 words). The two categorical columns would start at word 1,400 if drawn from the same stream; nothing there reproduces them.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access supplementary-spreadsheet screen, 2026-11-13).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- The repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | , column 'Revenue' | `np.random.seed(42)`, then `1000000 + 49000000 * np.random.random_sample(100)` | `rng(42)`, then `1000000 + 49000000 * rand(100, 1)` | 0–99 | 100 of 100 |
| F1B2 | , column 'Net Income' | `np.random.seed(42)`, then `500000 + 19500000 * np.random.random_sample(200)` | `rng(42)`, then `500000 + 19500000 * rand(200, 1)` | 100–199 | 100 of 100 |
| F1B3 | , column 'Earnings Per Share (EPS)' | `np.random.seed(42)`, then `1 + 9 * np.random.random_sample(300)` | `rng(42)`, then `1 + 9 * rand(300, 1)` | 200–299 | 100 of 100 |
| F1B4 | , column 'Total Assets' | `np.random.seed(42)`, then `5000000 + 95000000 * np.random.random_sample(400)` | `rng(42)`, then `5000000 + 95000000 * rand(400, 1)` | 300–399 | 100 of 100 |
| F1B5 | , column 'Total Liabilities' | `np.random.seed(42)`, then `1000000 + 49000000 * np.random.random_sample(500)` | `rng(42)`, then `1000000 + 49000000 * rand(500, 1)` | 400–499 | 100 of 100 |
| F1B6 | , column 'Operating Income' | `np.random.seed(42)`, then `1000000 + 24000000 * np.random.random_sample(600)` | `rng(42)`, then `1000000 + 24000000 * rand(600, 1)` | 500–599 | 100 of 100 |
| F1B7 | , column 'Cash Flow from Operations' | `np.random.seed(42)`, then `500000 + 19500000 * np.random.random_sample(700)` | `rng(42)`, then `500000 + 19500000 * rand(700, 1)` | 600–699 | 100 of 100 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **MATLAB.** `rng(seed); rand` gives the same stream as NumPy's `RandomState(seed).random_sample`;
  `rng('default')` is seed 5489. `replay.m` runs in MATLAB and in GNU Octave (Octave loads the
  MT19937 state file).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `financial_reports.csv` | Supplemental Information 1, copied unchanged (100 rows, 10 columns) |
| `replay.py` | regenerates the 700 numeric cells with NumPy and compares them; writes `compare.csv`; exits non-zero on any mismatch |
| `compare.csv` | published, generated and difference for every numeric cell |
| `checks.py` | the supporting observations above |
| `search_categorical.py` | the search for the two categorical columns, output in `screen/search_categorical.txt` |
| `requirements.txt` | `numpy` |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, `replay.m` (MATLAB/Octave), and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
python search_categorical.py
cd rngdetect_replay_kit && python replay.py && octave --no-gui --quiet replay.m
```

**Funding stated** (Funding statement). "The authors received no funding for this work."

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.
