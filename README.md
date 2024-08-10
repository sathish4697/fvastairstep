# fvastairstep

[![CI](https://github.com/sathish4697/fvastairstep/actions/workflows/ci.yml/badge.svg)](https://github.com/sathish4697/fvastairstep/actions/workflows/ci.yml)

![fvastairstep](assets/hero.png)

fvastairstep measures forecast value added (FVA) for every step of a weekly sales and operations planning (S&OP) cycle: naive baseline, statistical forecast, planner adjustment, sales override and locked consensus. Every version of every forecast is kept in a DuckDB snapshot store, each step is scored at the lag where a change could still alter production, and its value added is a paired difference against the step before it with a moving-block bootstrap interval. It also tells you which sales overrides moved the forecast toward the actual and which moved it away, and it exports CSV extracts for a Tableau workbook that is checked by a static validator. All data in the repository is synthetic.

## The problem

A dairy and plant-based beverage manufacturer runs a weekly demand review. Demand planners adjust the statistical forecast, sales overrides it for key accounts, and the consensus is locked. Plants are frozen two weeks out, yet accuracy is reported on the last version before actuals (lag 0). That rewards changes the plants could not act on, and nobody can say whether the sales overrides improve the forecast or damage it.

The questions this answers:

- Which step adds value at the frozen-horizon lag (lag 2), and is that difference larger than week-to-week noise?
- Does the ranking of steps change between lag 0 and lag 2?
- Which overrides moved the forecast toward the actual, by direction and size?
- Where, by product family and customer, does a step make the forecast worse?

## How it works

```mermaid
flowchart LR
    A["Actuals and<br/>forecast snapshots<br/>(DuckDB)"] --> B["Integrity checks<br/>future versions,<br/>duplicates, missing steps"]
    B --> C["Lag filter<br/>(frozen horizon: 2)"]
    C --> D["Errors by step<br/>WMAPE and bias"]
    D --> E["Paired FVA with<br/>block-bootstrap<br/>intervals"]
    C --> F["Override analysis<br/>hit rate and FVA<br/>by direction"]
    D --> G["CSV extracts<br/>forecast_eval<br/>stairstep_summary<br/>override_log"]
    E --> G
    F --> G
    G --> H["Tableau workbook<br/>(.twb)"]
    V["validate-twb<br/>static checks"] -.-> G
    V -.-> H
```

Snapshots hold one row per SKU x customer x target week x step x version, with the creation week and `lag = target week - creation week`. Versions exist at lags 0 to 4. The steps, in order, are `naive`, `statistical`, `planner`, `sales` and `consensus`; each one revises the one before.

- **Integrity.** `evaluate` refuses to score a store that has a version created after its target week, two versions of the same step and lag for one cell, a cell without every step (the consensus included), or a stored lag that disagrees with the creation week. Each failure names the cell.
- **Metrics.** WMAPE is `sum |A - F| / sum A` and bias is `sum (F - A) / sum A`, per step and per family x customer. FVA of a step is WMAPE of the prior step minus WMAPE of the step, in percentage points: positive means the step helped. It is reported against the prior step and against naive.
- **Naive baseline.** The actual of the same week last year, or the mean of the last four known weeks when there is no last year. Only actuals known when the version was created are used.
- **Intervals.** Weeks are resampled in moving blocks of 4 (2,000 resamples, seeded). The same resampled weeks are used for every step, so each FVA is a paired difference. A step is called harmful only when its 95% interval lies below zero, and adds value only when it lies above.
- **Overrides.** A sales override is a cell where the sales version differs from the planner version. It is classified up or down, by size (under 10%, 10-25%, 25% or more of the planner value), and as a hit when the sales value is closer to the actual than the planner value was.
- **Lag sensitivity.** The stairstep at two lags side by side, with every pair of steps whose WMAPE order differs between the lags flagged, and the paired bootstrap interval of the gap at each lag.
- **Tableau.** `export` writes `forecast_eval.csv`, `stairstep_summary.csv` and `override_log.csv` into `tableau/data/`. `tableau/fvastairstep.twb` reads them through one text-scan data source each, with a relative directory. The Stairstep sheet orders the steps by `step_order` (Tableau would sort them alphabetically) and shows each step's FVA, the 95% bootstrap bounds and the verdict from `stairstep_summary.csv`; FVA by Family is also ordered by `step_order`. The Override Direction sheet shows hit rate only, because `override_log.csv` carries no intervals.

### The synthetic data

40 SKUs in 4 families (milk, yogurt, oat drinks, almond drinks) sold to 3 grocery customers, one of them a key account: 120 series with 104 weeks of actuals. Chilled plant-based drinks peak in summer; each series has 12 promotion weeks (lift 1.6 to 2.2) and multiplicative noise. Versions are made for target weeks 8 to 103 at lags 0 to 4, which is 288,000 rows. Properties planted so the analysis can be checked against them:

- the statistical forecast misses promotion lift;
- the planner adds 80% of the lift from the promotion calendar;
- sales overrides at the key account for oat drinks are +20% on non-promotion weeks;
- every other downward override moves toward the actual about 70% of the time, and every other upward override is noise unrelated to the actual;
- consensus is sales with a 5% haircut on overrides above 25%;
- at lag 0 only, consensus incorporates near-actual information for 20% of cells.

## Quick start

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"

.venv/bin/fvastairstep generate --seed 7 --out data/        # DuckDB snapshot store + truth.json
.venv/bin/fvastairstep evaluate --lag 2                      # stairstep and family x customer table
.venv/bin/fvastairstep stairstep --compare-lags 0 2          # lag 0 vs lag 2, reversals flagged
.venv/bin/fvastairstep overrides --lag 2                     # hit rate and FVA of sales overrides
.venv/bin/fvastairstep export                                # CSV extracts into tableau/data/
.venv/bin/fvastairstep validate-twb                          # static check of the workbook
.venv/bin/fvastairstep report --out report.md                # everything above in one file
```

`evaluate`, `stairstep`, `overrides`, `export` and `report` accept `--db`, `--seed`, `--block-length` and `--resamples`. `export` writes lags 0 and 2 unless `--lags 0,1,2,3,4` is given. `stairstep_summary.csv` and `override_log.csv` are committed (about 0.6 MB together), so a clone can open the Stairstep, Lag Sensitivity and Override Direction sheets straight away; `forecast_eval.csv` (about 10 MB) is not, so run `export` before opening FVA by Family. The workbook looks for the CSVs in `tableau/data/`. `validate-twb` reads the real CSV headers when the files are present and falls back to the registry schema, which the exporter writes, when they are not.

## Example output

These are the real outputs of the commands above on the seeded data (seed 7, 11,520 cells over 96 weeks, block length 4, 2,000 resamples). FVA is in WMAPE percentage points with a 95% interval.

`fvastairstep stairstep` (lag 2):

```
step          WMAPE    bias  FVA vs prior step (pp) [95% CI]  FVA vs naive (pp)     verdict
-----------  ------  ------  -------------------------------  -----------------  ----------
naive        23.99%  -0.37%                              n/a                n/a         n/a
statistical  17.49%  -9.76%             +6.50 [+5.61, +7.27]              +6.50  adds value
planner      10.29%  -2.12%             +7.20 [+6.79, +7.60]             +13.69  adds value
sales        11.68%  -2.12%             -1.39 [-1.58, -1.22]             +12.31     harmful
consensus    11.60%  -2.11%             +0.08 [+0.07, +0.08]             +12.38  adds value
```

`fvastairstep stairstep --compare-lags 0 2`:

```
step         WMAPE lag 0  rank lag 0  WMAPE lag 2  rank lag 2
-----------  -----------  ----------  -----------  ----------
consensus          9.06%           1       11.60%           2
planner            9.55%           2       10.29%           1
sales             10.98%           3       11.68%           3
statistical       16.78%           4       17.49%           4
naive             23.75%           5       23.99%           5

Ranking reversals between lag 0 and lag 2 (WMAPE gap, 95% CI):
  lag 0: consensus beats planner by 0.48 pp [+0.30, +0.67]
  lag 2: planner beats consensus by 1.31 pp [+1.15, +1.50]
```

`fvastairstep overrides` (lag 2). FVA here is WMAPE of the planner minus WMAPE of sales computed over the overridden cells only, not over all cells:

```
direction  size    overrides   hit rate [95% CI]  FVA on overridden cells (pp) [95% CI]                        verdict
---------  ------  ---------  ------------------  -------------------------------------  -----------------------------
all        all          2953  48.1% [46.2, 49.8]                   -5.46 [-6.23, -4.82]                        damages
up         all          1324  20.8% [17.6, 23.2]                -11.64 [-12.67, -10.81]                        damages
up         10-25%       1080  22.3% [18.5, 25.2]                 -10.34 [-11.46, -9.43]                        damages
up         >=25%         244  14.3% [10.4, 18.7]                -18.18 [-20.71, -15.59]                        damages
down       all          1629  70.3% [68.3, 72.3]                   +0.63 [-0.36, +1.73]  not distinguishable from zero
down       10-25%       1285  82.2% [80.1, 84.1]                   +7.19 [+6.42, +8.12]                       improves
down       >=25%         344  25.9% [21.0, 31.1]                -19.00 [-21.54, -16.62]                        damages
```

How to read them:

- Scored at lag 0, consensus has the lowest WMAPE. At lag 2 it is the planner, and the reversal is well outside the bootstrap interval. The consensus advantage at lag 0 comes from the cells that already incorporate the outcome, which the plants could not have acted on.
- At lag 2 the sales step makes the forecast worse overall. In the family x customer table (`evaluate --lag 2`) the damage is concentrated in oat drinks at the key account: sales vs planner is -9.36 pp [-10.34, -8.64] there, with a bias of +20.53% on non-promotion weeks. Every other segment is within about one point of zero, and about half of their intervals include zero.
- Upward overrides moved toward the actual in 20.8% of cases; downward overrides in 70.3%. Even so, downward overrides as a whole are not distinguishable from zero in FVA: the 10-25% cuts help (+7.19 pp), the cuts of 25% or more overshoot the actual and hurt (-19.00 pp).
- The consensus haircut recovers 0.08 pp over sales. The interval excludes zero, but the effect is tiny next to the cost of the overrides it leaves in place.

## Design decisions

- **Score at the frozen-horizon lag, and show lag 0 as a comparison.** Lag 2 is where a change can still alter what the plant makes, so it is the default for `evaluate`, `overrides` and the report. The cost is that information arriving in the last two weeks is ignored by design. The lag is a parameter, and `--compare-lags` exists so the effect of choosing lag 0 is visible instead of assumed.
- **Paired moving-block bootstrap over weeks.** Promotion misses, seasonal drift and stale overrides persist for several weeks, so resampling single weeks would give intervals that are too narrow. Blocks of 4 weeks keep a month of dependence. Blocks are not circular, so the first and last weeks are drawn slightly less often, and with 96 weeks there are only 24 blocks per resample. Intervals are plain percentiles, with no bias correction. All steps and all segments share one set of resampled weeks, so differences between steps cancel common week effects.
- **WMAPE-based FVA, pooled over volume.** FVA is a difference of volume-weighted errors, so high-volume SKUs dominate the overall row. The family x customer table is there to show where an overall number hides a problem, as it does for the key account's oat drinks. Segment intervals are not corrected for the number of segments looked at.
- **Integrity checks are errors, not warnings.** A version created after its target week would make a late override look prescient, so nothing is scored until the store is clean. Version-from-the-future and lag-mismatch checks run over the whole store; duplicates and missing steps are checked only at the lag being scored, so a defect at lag 4 does not block scoring lag 2.
- **Naive baseline with a fallback.** Same-week-last-year needs 52 weeks of history, so target weeks 8 to 51 use the 4-week moving average. That makes the naive step weaker in the first half of the evaluation window and makes FVA against naive somewhat generous there.
- **The workbook holds ratios of sums over cell-level rows.** `WMAPE`, `Bias %`, `FVA vs Prior Step` and `FVA vs Naive` are `SUM(...) / SUM([actual])` over `forecast_eval.csv`, which is why they can be sliced by any dimension and still equal the Python metrics; the tests compute these formulas over the exported CSV and compare them with the reference. Tableau cannot resample weeks, so the bootstrap intervals are precomputed into `stairstep_summary.csv`. The workbook is validated statically (field references, captions, relative paths); it is not opened in Tableau by the test suite.

## Testing

```bash
.venv/bin/python -m pytest -q
uvx ruff check . && uvx ruff format --check .
```

The suite runs offline in about ten seconds. It checks:

- the hand-computed fixture: actuals [100, 120, 80, 100] give WMAPE 10.00% for naive, 3.75% for statistical, 10.00% with bias +10.00% for sales, FVA +6.25 pp for statistical over naive and -6.25 pp for sales over statistical;
- each integrity failure (a planted late version, a duplicate step and lag, a missing consensus, a lag mismatch) with the cell named in the message, and that a duplicate at another lag does not block scoring;
- the planted properties of the data (summer seasonality, promotion lift, statistical missing lift, planner capturing 80%, +20% on key-account oat drinks, the haircut, the lag 0 leak), and that the analysis recovers them for several seeds;
- the lag 2 acceptance results: planner FVA vs statistical with a lower bound above zero; sales FVA vs planner for oat drinks at the key account with an upper bound below zero and a non-promotion bias between +15% and +25%;
- the lag reversal, in the library and in the CLI output;
- the bootstrap: identical intervals for the same seed, consecutive-week blocks, wider intervals under serial correlation, and a block length of 1 equal to an i.i.d. paired bootstrap written as plain loops;
- override hit rates (up below 45%, down above 60%) against an independent count, and size and direction classification on a hand fixture;
- the exported CSV headers and rows, and the five Tableau calculated fields evaluated over the exported CSV against the Python reference;
- `validate-twb`: the generated and the committed workbook pass (with the committed extracts, and without `forecast_eval.csv`), the committed extracts equal a fresh export, the step axis is sorted by `step_order` and the Stairstep sheet shows the interval bounds and verdict, and a missing column, a removed or wrong sort, a Stairstep sheet without the bounds, a changed caption, an absolute or escaping data directory, a missing sheet field and a dashboard zone for a missing worksheet each fail with a specific message.

## Project layout

```
.
├── pyproject.toml
├── src/fvastairstep/
│   ├── cli.py            # generate, evaluate, stairstep, overrides, export, validate-twb, report
│   ├── domain.py         # steps, families, customers, constants
│   ├── synth.py          # seeded generator with planted properties
│   ├── naive.py          # seasonal naive with moving-average fallback
│   ├── store.py          # DuckDB snapshot store and evaluation frame
│   ├── integrity.py      # checks that refuse a bad store
│   ├── evaluate.py       # WMAPE, bias, FVA, verdicts, segments
│   ├── bootstrap.py      # moving-block bootstrap, paired
│   ├── overrides.py      # override log, hit rate, FVA by direction and size
│   ├── lags.py           # lag sensitivity and ranking reversals
│   ├── render.py         # plain-text tables
│   ├── report.py         # combined report
│   ├── registry.py       # extract schemas, calculated fields, sheet names
│   ├── exporter.py       # CSV extracts
│   ├── calc.py           # parser and evaluator for the workbook's formulas
│   ├── twb.py            # writes the Tableau workbook
│   └── twb_validate.py   # static workbook validator
├── tableau/
│   ├── fvastairstep.twb
│   └── data/             # CSV extracts written by `export` (forecast_eval.csv not committed)
├── tests/
└── .github/workflows/ci.yml
```

## License

MIT. See [LICENSE](LICENSE).

## Maintainer

Maintained by **Venkata Sathish Gorijala**, Data Analyst. Originally authored by **Sathish4697**.

[Email](mailto:gorijala.venkata@gmail.com) · [LinkedIn](https://www.linkedin.com/in/venkata-sathish-gorijala-9012a5209/)