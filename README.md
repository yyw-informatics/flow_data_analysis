# rare-event-flow-sensitivity

**A reproducible sensitivity-analysis pipeline for antigen-specific memory B-cell flow cytometry — built so that every analytical choice is explicit, swept, and auditable, and shipped with an offline interactive dashboard.**

Counting antigen-specific B cells is a rare-event problem: the cells of interest sit at roughly **0.1% of the parent gate**, buried under streptavidin background. Whether a given sample is called "responding" or "quantifiable" depends on a handful of analyst choices — which background cutoff defines positivity, how many events are enough to trust a frequency, whether a viability gate is applied. Those choices are usually made once and hidden in a methods paragraph. This repo makes them first-class: it runs the full count → classify → compare pipeline across **every combination** of those choices and quantifies how much each one actually moves the headline numbers.

> **100% synthetic data.** Nothing here is real patient or study data. A seeded biological simulator generates a tube-level dataset that mirrors the *design* of a real antigen-specific B-cell study (treatments, schedules, antigens, subsets, visits, panel batch effects, injected QC problems) without reproducing any of its values. See [`data/README.md`](data/README.md).

---

## Dashboard preview

The four static panels below are matplotlib previews for GitHub. The real artifact is the interactive **[`outputs/dashboard.html`](outputs/dashboard.html)** dashboard, generated as the last pipeline stage. It reproduces a real laboratory sensitivity dashboard's layout exactly — **22 sections** organised around the analysis's decision gates (QC acceptance → Positivity → Quantifiability → the frequency and fold-change endpoints), with a math reference, a gating-hierarchy schematic, per-gate parameter blocks, faceted Plotly figures, collapsible audit tables, threshold-robustness ("multiverse") tables with a specification curve, and a **client-side threshold explorer** (pick a positivity cutoff and a baseline; the figure redraws from embedded JSON).

> **Viewing the dashboard:** it is an HTML page plus a `sensitivity_dashboard_assets/` folder (embedded Plotly + one HTML per figure, exactly like the real lab tool). Because it uses `<iframe>`s, serve it locally rather than double-clicking: `make serve` (or `cd outputs && python -m http.server`) then open `http://localhost:8000/dashboard.html`. Firefox/Safari also open it directly from disk.

| | |
|---|---|
| ![Schedule-aware response](docs/images/study_design.png) | ![Parameter-retention heatmap](docs/images/parameter_retention.png) |
| **The response peaks on schedule.** Each schedule group peaks at a different visit, exactly as the dosing timing predicts. | **The cost of every choice.** How many samples stay "Quantifiable" as the count minimum (N) and positivity method change. |
| ![Variance share](docs/images/variance_share.png) | ![Schedule-aware fold change](docs/images/fold_change.png) |
| **What drives the answer.** The positivity-method choice explains ~95% of the variance in the reported frequency; everything else is small. | **Peak fold change by schedule.** Observed rise from each schedule's correct baseline visit. |

---

## The analysis question

For each sample we want one number per **antigen × subset × visit**: the antigen-specific frequency, measured as a paired subtraction. Every sample/visit is run as two tubes — a **probe** tube (specific signal *plus* streptavidin background) and a matched **SA control** tube (background only) — so the antigen-specific value is `probe − matched SA control`. Because the target cells are rare, that difference is small and easily swamped by noise, which is exactly why the thresholds matter.

Each result is sorted into one of **four classes** via a deliberate **two-step** logic:

1. **Positivity (is there a signal?)** — the raw probe frequency is compared against a background cutoff estimated from the SA-control distribution (per antigen × subset, panel-stratified where a batch effect exists).
2. **Quantification (is the signal reliable enough to report?)** — among positive results, is the antigen-specific event count at least `N`?

| Class | Meaning |
|---|---|
| **Not Evaluable** | A QC problem makes the result unusable (missing control, parent-count mismatch, exclusion note). |
| **Not Detected** | Evaluable, but the probe signal does not clear the background cutoff. |
| **Detected below LLOQ** | A signal is present, but too few events to quantify reliably (count `< N`). |
| **Quantifiable** | Clears the cutoff *and* has enough events — this is the number you actually report. |

A separate denominator-adequacy figure, `X = ceil(N / f_LLOQ)`, is computed as a **diagnostic only** (it tells you how deep you'd have to count to hit a target lower limit of quantification); it does not gate the classification. Quantifiability here is **N-only**.

---

## Study design

Two treatments are given on three different schedules. Antigens A/B/C are all specific to **Treatment 1** (think three antigens from one vaccine), so the *schedule* controls **when** the Treatment-1 response peaks.

| Schedule group | Label | Treatment 1 given | Peak visit |
|---|---|---|---|
| 1 | Simultaneous | V1 (Day 0) | V2 (Day 28) |
| 2 | Treatment 1 first | V1 (Day 0) | V2 (Day 28) |
| 3 | Treatment 2 first | V2 (Day 28) | V3 (Day 56) |

- **Antigens:** A, B, C (all Treatment-1 specific).
- **Subsets:** `IgD-` (all memory B cells; larger parent gate, the primary subset) and `CD27+IgD-` (classical memory B cells; smaller gate).
- **Visits:** V1 = Day 0 (baseline), V2 = Day 28, V3 = Day 56, V4 = Day 180 (waning).
- **Panel batch effect:** panel 2 is brighter for antigens B & C (a fluorochrome batch), so B/C background cutoffs are **panel-stratified** while antigen A is pooled across panels.
- **Reference donors:** leukopak control PBMCs are run in every experiment and are excluded from the schedule analysis.

The schedule-aware peak is the headline biological signal (see `docs/images/study_design.png`): Simultaneous and Treatment-1-first peak at V2, while Treatment-2-first stays flat until Treatment 1 is given at V2 and then peaks at V3.

---

## What the sensitivity analysis does

The pipeline reclassifies all results across a full grid of choices and reports both **retention** (how many results survive) and **robustness** (how much the endpoint moves).

**The parameter grid**
- **Positivity method** — four background cutoffs: `p95`, `p99`, `median + 3·MAD`, `mean + 3·SD` (with small-sample fallback and a zero-MAD floor).
- **Count minimum `N`** — `{3, 5}` antigen-specific events required to be Quantifiable.
- **Viability gate** — `{none, 70%, 75%}`, swept rather than hard-gated by default.
- **`f_LLOQ` depth** — `{none, 0.10%, 0.20%}`, which only sets the diagnostic `X`; under N-only quantifiability it has essentially no effect on the classification.

**Retention.** A parameter-retention table counts the distinct donors and samples that stay Quantifiable under every `{method × N × viability gate × f_LLOQ × subset}` cell, plus a viability-gate sweep and a retention-by-visit breakdown.

**Robustness** of the frequency and fold-change endpoints, three complementary views:
- **Tornado** — the endpoint range as each parameter is varied alone.
- **First-order variance share** — a Sobol-style correlation-ratio over the full factorial: how much of the endpoint's variance each parameter explains.
- **Specification curve** — the endpoint computed over *every* combination, sorted, with the primary specification marked.

**Headline findings** (from the seeded run):
- At primary settings (positivity `p95`, `N = 5`, `f_LLOQ = 0.10%`, no viability gate): **628 Quantifiable** results out of **1008**.
- The **positivity-method choice explains ~95% of the variance** in the reported frequency endpoint. `N` and the viability gate matter much less; `f_LLOQ` has ~0 effect.
- A stricter count minimum trims retention modestly (`N = 3` → 678 Quantifiable, `N = 5` → 628). Stricter positivity methods (`p99`, `mean_3sd`) keep fewer results than `p95`/`median_3mad`.
- Observed peak fold change is ~2–3× baseline (e.g. V2/V1 `IgD-` medians ~2.1–2.5× per antigen).
- Panel 2 background cutoffs for antigens B/C are visibly higher than panel 1 — the batch effect, correctly absorbed by panel stratification.

Fold change is **schedule-aware**: groups 1–2 compare V2/V1; Treatment-2-first uses a **dual baseline** (V3/V1 *and* V3/V2). A labeled **baseline floor** handles untrustworthy baselines — a V1/V4 baseline below the count trigger is replaced by a flagged 0.02% floor, while a too-low V2/V3 baseline is reported as N/A — and observed-only vs with-floored results are shown side by side, with the count trigger swept over `{3, 5}`.

---

## Pipeline & repo layout

```
rare-event-flow-sensitivity/
├── config.yaml              # single source of truth: design, column map, every threshold & sweep
├── data/
│   ├── raw_flow_data.csv    # seeded synthetic tube-level data (339 rows)
│   └── README.md
├── src/rareflow/            # the package (~2150 lines, all config-driven)
│   ├── config.py            # load + resolve config.yaml
│   ├── generate.py          # seeded biological simulator -> raw_flow_data.csv
│   ├── normalize.py         # tube-level wide -> long; matched-control subtraction
│   ├── qc.py                # pre-threshold QC status; drops reference/control rows
│   ├── classify.py          # background cutoffs + four-way classification
│   ├── fold_change.py       # schedule-aware fold change + baseline floor
│   ├── sensitivity.py       # retention table + tornado / variance share / spec curve
│   ├── pipeline.py          # runs every stage, writes outputs/*.csv
│   ├── sensitivity_dashboard.py  # the dashboard figures/tables/layout (lab-faithful)
│   └── dashboard.py         # adapter: feeds the synthetic pipeline into the dashboard
├── scripts/                 # thin CLIs (each puts src/ on sys.path)
│   ├── 01_generate_data.py 02_normalize.py 03_classify.py
│   ├── 04_fold_change.py 05_sensitivity.py 06_dashboard.py
│   ├── run_all.py           # one-shot: full pipeline + dashboard
│   └── make_previews.py     # matplotlib PNGs -> docs/images/
├── outputs/                 # generated tables + dashboard.html (gitkept dir)
├── docs/images/             # the four preview PNGs
├── tests/                   # pytest suite
├── environment.yml  requirements.txt  pyproject.toml  Makefile  LICENSE
```

**The six stages**, in order — each consumes the previous one's output:

`generate` → `normalize` → `qc` → `classify` → `fold_change` → `sensitivity` → `dashboard`

1. **generate** — seeded simulator writes tube-level wide data (probe + SA control per sample/visit), with realistic rare-event frequencies, the panel batch effect, and injected QC problems.
2. **normalize** — reshapes to one long row per sample × visit × subset × antigen and applies the matched-control subtraction (`ag_specific_count`, `ag_specific_frequency`).
3. **qc** — assigns a pre-threshold status (pass/pending, not evaluable, review required) and drops reference/control rows from the analysis frame.
4. **classify** — estimates background cutoffs per antigen × subset (panel-stratified for B/C) and assigns the four-way class for every parameter combination.
5. **fold_change** — schedule-aware peak/baseline ratios with the labeled baseline floor.
6. **sensitivity** — the retention table and the three robustness views, for both endpoints.

The dashboard renders all of it into one offline HTML file.

---

## Quickstart

```bash
# 1. Clone
git clone <repo-url> rare-event-flow-sensitivity
cd rare-event-flow-sensitivity

# 2. Create the environment (either one)
conda env create -f environment.yml && conda activate rareflow
#   - or -
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt

# 3. Run the whole pipeline + build the dashboard (~7s)
python scripts/run_all.py

# 4. Open the interactive dashboard (serve locally so the iframes load)
make serve          # or: cd outputs && python -m http.server
#    then open http://localhost:8000/dashboard.html
```

`scripts/run_all.py` reads the committed synthetic `data/raw_flow_data.csv` by default. To regenerate that dataset from the seed first, add `--regenerate`:

```bash
python scripts/run_all.py --regenerate
```

A run prints the headline numbers, e.g.:

```
1008 analysis results from 42 donors
628 Quantifiable at primary settings (p95, N=5, f_LLOQ=0.10%)
```

**Run stages individually** (handy for stepping through the logic):

```bash
python scripts/01_generate_data.py
python scripts/02_normalize.py
python scripts/03_classify.py
python scripts/04_fold_change.py
python scripts/05_sensitivity.py
python scripts/06_dashboard.py
```

**Makefile shortcuts:** `make all` (pipeline + previews), `make data`, `make pipeline`, `make dashboard`, `make previews`, `make test`, `make clean`.

**Tests:**

```bash
pytest          # or: make test
```

---

## Reproducibility & design notes

- **Config-driven.** Nothing in `src/` hard-codes a path or a parameter. The study design, the raw-data column map, and every threshold and sweep live in [`config.yaml`](config.yaml) and are resolved by `config.py`. Re-pointing the analysis at different settings is a config edit, not a code change.
- **One seed, fully deterministic.** The synthetic dataset comes from a single random seed (`generator.seed` in the config), so regenerating always yields the identical file and the identical downstream numbers.
- **Faithful but synthetic.** The design — treatments, schedules, antigens, subsets, visits, the panel batch effect, the injected QC problems — mirrors a real antigen-specific B-cell study. The *values* are simulated.

**What this is *not*:**
- Not medical, patient, or clinical-trial data, and not a diagnostic.
- Not a flow-cytometry gating tool — it starts from already-gated event counts, not FCS files.
- Not tuned to reproduce any specific published result; it demonstrates the *method and the tooling*.

---

## Tech

Python 3.11 · pandas · NumPy · Plotly (interactive dashboard) · matplotlib (static previews) · pytest. No network access required to build or view any output.

## License

[MIT](LICENSE) © 2024 Yuanyuan Wang
