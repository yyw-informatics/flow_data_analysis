# Methods

This is the analysis design, written from the outside in: first **what we are
trying to learn**, then **the measurement choices** an analyst has to make, then
**the exact formulas**, then **the numbers** the seeded pipeline actually produces.
Jargon is defined inline. The whole point of the project is that several of those
"choices" are not obviously right or wrong — so instead of fixing each one, we
*sweep* it and measure how much the conclusion depends on it. That is the
sensitivity analysis.

The dataset is 100% synthetic (`src/rareflow/generate.py`), but the design mirrors a
real antigen-specific memory B-cell flow-cytometry study.

---

## Layer 0 — The study question

Three antigens (A, B, C) all belong to **Treatment 1**. Donors get Treatment 1 and
Treatment 2 on one of three **schedules**, which controls *when* the Treatment-1
response should peak:

| Schedule | Treatment 1 given | Expected peak visit |
|---|---|---|
| Simultaneous | V1 (Day 0) | V2 (Day 28) |
| Treatment 1 first | V1 (Day 0) | V2 (Day 28) |
| Treatment 2 first | V2 (Day 28) | V3 (Day 56) |

Visits: **V1** = Day 0 baseline, **V2** = Day 28, **V3** = Day 56, **V4** = Day 180
(waning). The question is: **how much do antigen-specific memory B cells rise from
baseline to peak, and does that depend on the schedule?** Two readouts answer it —
the **antigen-specific frequency** (how common these cells are) and the **fold
change** from baseline to peak.

The catch: these cells are **rare**, ~0.1% of the parent gate. When the signal you
are measuring is that small, the rules you use to decide "is this real?" and "is this
big enough to trust?" can move the answer as much as the biology does. That is what
makes every choice below a sensitivity dimension.

---

## Layer 1 — The measurement choices (and why each is a sweep)

**Denominator / subset.** We measure antigen-specific cells as a fraction of a
parent gate. Two parent gates are available: **IgD-** (all memory B cells, larger)
and **CD27+IgD-** (classical memory B cells, smaller). A smaller, cleaner gate
concentrates the signal but has fewer cells, so it is noisier. *Why a sweep:* the
choice of denominator changes both the frequency value and how many results survive
the count minimum. IgD- is the primary subset; CD27+IgD- is carried alongside.

**Background subtraction (paired tubes).** Each `sample × visit` is run as a
**probe** tube (specific signal + streptavidin background) and an **SA control**
tube (background only). The antigen-specific value is `probe − matched SA control`.
*Why it matters:* without the matched control you cannot tell a real rare population
from streptavidin stickiness. Negative subtracted values are kept (signal below
background = a Not-Detected candidate).

**Positivity vs quantification — a two-step.** These are deliberately separate
questions, judged on *different* numbers:

1. **Positivity** ("is the probe above background?") is judged on the **raw probe
   frequency** against a background threshold estimated from the SA-only controls.
2. **Quantification** ("is the result big enough to report?") is judged on the
   **background-subtracted count N**.

A result must pass step 1 to even be considered in step 2. Keeping them separate
avoids letting a noisy subtraction decide positivity.

**The count minimum N.** A result is **Quantifiable** only if its antigen-specific
count `N = probe − SA ≥` a minimum. *Why a sweep:* with ~0.1% populations, choosing
N = 3 vs N = 5 visibly changes how many donors clear the bar. Swept over **{3, 5}**.

**The viability gate.** Samples with low live-cell percentage are suspect. Instead
of hard-dropping everything below 70% up front (the legacy rule), the default mode
treats viability as a **swept** inclusion criterion: we recompute everything under
**no gate / ≥70% / ≥75%** so the dashboard shows how much the gate costs. *Why a
sweep:* a hard gate silently removes data; sweeping makes its impact visible.

**The f_LLOQ depth.** `f_LLOQ` is a target lower-limit-of-quantification frequency.
It sets an **informational parent-count depth** `X = ceil(N / f_LLOQ)` — "to reliably
see a frequency of f, you'd want at least X parent cells." In the default design this
is a **diagnostic only**: quantifiability is **N-only**, so a strong responder with
enough N but a small parent gate stays Quantifiable. Swept over `{none, 0.10%,
0.20%}` to show it has essentially no effect on the headline (it only changes the
reported X depth). *Why a sweep:* it lets us *demonstrate* that the denominator-depth
rule, if you chose to enforce it, would or would not change the conclusion — here it
does not.

**The baseline floor.** Fold change divides peak by baseline. If the baseline is
near zero, the ratio explodes on noise. When a baseline result's count is below a
**trigger**, a Day-0/Day-180 (V1/V4) baseline is replaced by a small **labeled floor
(0.02%)** so we divide by a sensible substitute instead of noise; a V2/V3 baseline
below the trigger yields **N/A** instead (those visits should not be near zero if the
biology is right, so a low value there is a red flag, not something to rescue).
Floored pairs are flagged and reported **separately** from observed pairs, and the
trigger is swept over **{3, 5}**. *Why a sweep:* imputing a baseline is a judgment
call; showing observed-only and with-floor side by side keeps it honest.

---

## Layer 2 — The formulas

### Matched-control subtraction (`normalize.py`)

For each `sample × visit × subset × antigen`:

```
N  (ag_specific_count)      = probe_count − matched_SA_count          # negatives kept
ag_specific_frequency       = (probe_pct − SA_pct) / 100              # a proportion
raw_probe_frequency         = probe_pct / 100                          # positivity numerator
matched_background_frequency = SA_pct / 100                            # threshold input
```

### Pre-threshold QC (`qc.py`)

Before any threshold, each result gets `qc_status ∈ {qc_pass_or_pending,
review_required, not_evaluable}` (most-severe-wins):

- **not_evaluable** — missing SA control (can't subtract), or SA-vs-probe parent
  counts differ by ≥ 2× (subtraction unreliable), or a free-text note matching
  "exclude all" / "no SA".
- **review_required** — a soft flag (e.g. an antigen-scoped exclude note, or a
  donor-level "no V1" flag); kept out of the primary branch.
- Reference (Leukopak) and `control`-visit rows are dropped from the schedule
  analysis (but kept in the normalized output).

### Background (positivity) thresholds (`classify.py`)

A threshold is estimated **per `(antigen, subset[, panel])` stratum** from the
QC-eligible SA-only control frequencies. Antigens **B & C are panel-stratified**
(separate thresholds for panel 1 and panel 2, because panel 2 is brighter); antigen
**A is pooled** across panels. Four methods, with `v` the control values:

| Method | Definition |
|---|---|
| `p95` | 95th percentile of `v` |
| `p99` | 99th percentile of `v` |
| `median_3mad` | `median(v) + 3 · MAD(v)`, where `MAD = median(|v − median(v)|)` |
| `mean_3sd` | `mean(v) + 3 · SD(v)` (sample SD, ddof = 1) |

Guards: a **small-sample fallback chain** (full stratum → drop panel → subset only →
global) kicks in when a stratum has fewer than the minimum controls; a **zero-MAD
floor** substitutes a tiny positive value when `median_3mad` would otherwise produce
a degenerate zero threshold.

A result is **positive / above background** when its `raw_probe_frequency` exceeds
the stratum's threshold.

### The classification cascade (`classify.py`)

For each result × specification (`method × N × f_LLOQ`):

```
if not (qc_eligible and all required values present):   Not Evaluable
elif not above_background:                              Not Detected
elif ag_specific_count >= N:                            Quantifiable
else:                                                   Detected below LLOQ
```

`X = ceil(N / f_LLOQ)` is computed and a `parent_count_pass = parent_count ≥ X` flag
is recorded, but in the default config (`apply_parent_count_X_gate: false`) it does
**not** gate quantifiability — it is reported as a denominator-adequacy diagnostic.

### Schedule-aware fold change (`fold_change.py`)

Fold change = followup antigen-specific frequency ÷ baseline antigen-specific
frequency, computed only where the **followup is Quantifiable**. The comparisons are
schedule-specific:

| Schedule | Comparison(s) |
|---|---|
| Simultaneous | V2 / V1 |
| Treatment 1 first | V2 / V1 |
| Treatment 2 first | V3 / V1 **and** V3 / V2 (dual baseline) |

The dual baseline for Treatment-2-first checks the peak against both Day-0 (V1) and
the pre-Treatment-1 visit (V2). **Baseline floor rule:** with `b_count` the baseline
count and `trigger` the swept value,

```
if floor enabled and b_count < trigger:
    if baseline visit in {V1, V4}:  baseline_used = 0.0002 (0.02% floor); status = floored
    if baseline visit in {V2, V3}:  fold = NaN;            status = na_below_count_threshold
else:
    baseline_used = baseline value
fold = followup / baseline_used        # NaN if baseline_used <= 0
```

Summaries report all-pairs and **observed-only** (floored excluded) medians side by
side.

### Robustness metrics (`sensitivity.py`)

Two endpoints are stress-tested: the **median Quantifiable antigen-specific
frequency** and the **median observed peak fold change**, each over the full
factorial of the swept parameters.

- **Tornado** — vary one parameter at a time (others at the primary specification)
  and record the endpoint's `low`, `high`, and `range`. The longest bar is the most
  influential single knob.
- **First-order (Sobol-style) variance share** — for parameter `x_i`,
  `S_i = Var( E[Y | x_i] ) / Var(Y)`, the fraction of the endpoint `Y`'s total
  variance explained by `x_i` alone, estimated as a main-effect / correlation-ratio
  decomposition over the full grid. The shares sum to ≤ 1; the remainder is reported
  as `interactions (residual)`.
- **Specification curve** — the endpoint computed under **every** combination,
  sorted, with each combination's parameter settings and a `rank`. A flat curve means
  the conclusion is robust; a cliff shows which choice flips it. The primary
  specification is marked.

The **primary specification** is positivity `p95`, `N = 5`, `f_LLOQ = 0.10%`,
viability gate `none` (and fold-change count trigger 3).

---

## Layer 3 — The numbers (seeded run)

From the single configured seed:

- **339 tube rows → 1014 long results** (1008 from 42 donors across 3 schedules × 3
  antigens × 2 subsets × 4 visits, plus 6 Leukopak reference rows).
- At the **primary settings** (p95, N = 5, f_LLOQ = 0.10%, no viability gate):
  **628 Quantifiable results.**
- **Loosening the count minimum** raises retention: N = 3 → **678**, N = 5 → **628**.
  Stricter positivity methods (`p99`, `mean_3sd`) keep fewer than `p95` /
  `median_3mad`.
- **Observed peak fold change ≈ 2–3× baseline** (e.g. V2/V1 IgD- medians per antigen
  ≈ 2.1–2.5×), consistent with the simulated ~3× responder boost partially diluted by
  non-responders.
- **Panel batch effect is real and visible:** for antigens B/C the panel-2 background
  thresholds run well above panel-1 (e.g. p95 IgD-, antigen B: ≈ 0.072% panel 1 vs
  ≈ 0.150% panel 2). Antigen A, pooled, sits in between.

**The headline robustness finding:** the **positivity-method choice explains ≈ 95% of
the variance** in the reported frequency endpoint (variance share ≈ 0.95). The count
minimum N and the viability gate matter much less (≈ 0.02 and ≈ 0.01), and **f_LLOQ
has ≈ 0 effect** — exactly as expected, since under N-only quantifiability f_LLOQ only
sets the informational X depth. For the fold-change endpoint the positivity method
still dominates (≈ 0.60), with the count minimum N the next-largest driver (≈ 0.14)
and the viability gate a smaller but non-trivial slice (≈ 0.06).

**Why this is the useful result:** it tells a reviewer exactly where to spend their
scrutiny. The number that decides the conclusion is the **positivity rule**, not the
count minimum or the viability gate — so that is the choice to defend, pre-register,
or report under multiple definitions, while the others can be set on practical
grounds with confidence that they do not move the answer.
