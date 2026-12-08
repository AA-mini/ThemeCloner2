# ThemeCloner: Findings

> **Paper parked 8 December 2026.** The results below are the record for the paper
> (angles 1 and 2). Work continues on angles 3 and 4 — sector content and regime — see
> `HANDOFF.md`. New diagnostics D8 and D9 (§4.7, §5.6) are the first steps of that work.

**Status:** current as of 8 December 2026. All results come from three backtests that
differ only in how the stock universe is built, run on the frozen datasets in
`data/`, quarterly rebalancing, 19 rebalance dates, **32 groups: 14 themes and 18
industry control groups**. Each configuration is reproducible: repeated runs of the
same configuration produce identical evaluation tables (cell `4c`).

| Run | Universe | Purpose |
|---|---|---|
| **A — `yahoo`** | Free ticker lists, fixed membership | Methodological exhibit only. **Not a result.** See §6. |
| **B — `crsp_survivors`** | CRSP, point-in-time, survivors only | Control: isolates survivorship from everything else |
| **C — `crsp`** | CRSP, point-in-time, all securities | **The result universe.** Every claim below is from this run unless stated. |

**What the evidence currently supports, in four lines:**

1. **Universe construction, not survivorship, decides the results.** Free data
   overstates tracking two- to threefold; survivorship costs almost nothing (§4.1).
2. **Holdings-free replication works better for industries than for themes**, on
   tracking and on stock ranking across the eligible pool, in all three universes.
   Inside the selected basket, themes rank as well as industries. ETF weighting and
   geography do not explain the gap (§4.2–§4.3). The exception is precious-metals
   miners, the theme that behaves like an industry (§4.6).
3. **Themes are less sectoral than industries, but not more distinctive.** Several
   themes are repackaged industries (§4.5).
4. **Tracking improves when cross-sectional dispersion is high — for industries as
   much as for themes** (§5).

**What changed since 3 December, including three earlier claims now withdrawn:**

- The control set grew from 7 to **18 industry groups**, chosen by a rule fixed before
  any result was seen (§2.2). The sector yardsticks are now the 11 GICS sectors only.
- **Withdrawn:** "themes retain their content after sector removal; industries do
  not" (was ESTABLISHED). It rested on a ratio that drops a third of the data and on
  7 controls; with 18 it reduces mostly to themes being less sectoral (§4.5).
- **Withdrawn:** "industries do not rank better than themes". With 18 controls they
  rank clearly better (§4.2).
- **Withdrawn:** "free data manufactures a theme-versus-industry gap". With 18
  controls the gap exists on clean data too; free data inflates it (§4.1).
- New: the ETF construction test (§2.4, §4.3) and the regime and crowding results on
  32 groups (§5).

**Companion documents:** `FINDINGS_filter_tradeoff.md` (why candidate filters are
loose), `data/DATA_README.md`, `CRSP_build.ipynb` (data construction, control
screening C10–C11), `Diagnostics.ipynb` (D1–D7, every test in §4–§6),
`config/etf_construction.csv` (documented ETF construction).

---

## 1. What the engine does

Holdings-free by construction: a theme is defined by the *returns* of the thematic
ETFs tracking it, never by their published constituents. The claim under test is
that a theme's membership can be recovered from return comovement alone.

**Step 1 — residualize.** For each stock *i* over a trailing 208-week window:

```
r_it − rf_t = α_i + Σ_k β_ik f_kt + ε_it
```

with `f` the Fama-French five factors plus momentum. Comovement in `ε` cannot be
explained by market, size, value, profitability, investment or momentum.

**Step 2 — extract latent factors.** RP-PCA on the standardized residual panel of
the covariance universe, K = 15. Residuals are mean-zero by construction, so the
risk-premium weight γ is immaterial and this reduces to PCA. Yields factor returns
`F_t` and loadings `Λ`.

**Step 3 — fingerprint each group.** Regress each ETF's residual returns on the 15
factors; take the top 5 by absolute loading; form a consensus across the group's
ETFs.

**Step 4 — score and select.** Regress each target stock on the same factors, measure
distance to the group fingerprint in factor space (covariance-weighted, penalized for
disagreement among the group's ETFs). Stocks clearing the admission filters form the
eligible pool; the closest 30 form the basket.

Themes and industry controls go through the identical pipeline. Factors are
re-estimated at every rebalance date. **Factor *k* in one quarter is not the same
object as factor *k* in the next** — order and sign are not fixed. Exported loadings
must be aligned before use as fixed features.

---

## 2. Data

### 2.1 The result universe (CRSP)

CRSP Daily Stock File via WRDS, 2016-01-04 to 2026-10-30: 23,621,122 rows,
18,140 securities.

**Security filters,** set from the data rather than assumed (`CRSP_build.ipynb` C3):

| Filter | Keep | Rationale |
|---|---|---|
| `SecurityType` | `EQTY` | Operating companies. Exactly matches `SecuritySubType == COM`; `CORP` + `REIT` issuer types sum to the same share, confirming `ACOR` is the fund label. Retains REITs, which the Timber theme requires. |
| `PrimaryExch` | `N`, `Q`, `A` | NYSE, Nasdaq, NYSE American. `R` and `B` (Arca, Cboe) hold 7 operating companies between them; the rest are funds. |
| `ShareType` | `NS`, `SB` | Ordinary shares and shares of beneficial interest. Excludes 669 ADRs and 166 unit structures (mostly SPACs). |

**ADRs are excluded** for two reasons: it matches the standard `SHRCD 10/11`
convention, and ADRs trade against a home market that closed hours earlier, which
biases the daily correlations the measurement layer depends on.

**Point-in-time membership.** At each quarter end a security is assigned by the
market cap it had *then*: covariance universe ≥ $1bn, target universe $50M–$1bn,
disjoint by construction. Must have traded within 10 days of the date.

| | Median per quarter | Range |
|---|---|---|
| Covariance universe | 2,132 | 1,723 – 2,476 |
| Target universe | 1,930 | 1,804 – 2,801 |

Distinct securities ever in either universe: 7,849. Membership is as of the most
recent quarter end on or before each rebalance date — never forward-looking, but up
to a quarter stale.

**Return panels.** Log returns, keyed by PERMNO (tickers are recycled between
companies and would splice unrelated firms together). Weekly = sum of daily
`log(1 + DlyRet)` within the week, matching the Yahoo construction. 12,594,309 daily
observations; 2,723 trading days × 7,849 securities; median 4,778 trading in a given
week. `DlyRet` already contains the delisting return; total losses are floored at
−99% (1 observation). 1,229 duplicate rows removed — CRSP emits these when a security
has two distribution events in a day, and summing them would double that day's return.

**Extreme returns are genuine.** 2,092 weekly observations exceed ±100% in log terms
(0.08%). Only 55 of the 1,305 affected securities have duplicate rows, and the worst
cases are $1–7M companies — the collapses a current-listings pull never shows.

### 2.2 ETFs, groups and controls

`config/etfs.csv` lists **106 ETFs**:

| Role | ETFs listed | Usable | Groups |
|---|---|---|---|
| Thematic | 41 | 39 | 14 themes, 2–5 ETFs each |
| Industry controls (`INDUSTRY:` prefix) | 47 | 47 | 18 groups, scored identically to themes |
| Sector yardsticks | 11 | 11 | the 11 GICS Level 1 sector SPDRs |
| Style factor | 7 | 7 | growth, value, quality, GARP, momentum |

Two thematic ETFs miss the 85% weekly coverage threshold used by the engine: IRBO is
delisted on Yahoo and BUG reaches 79%. Robotics & AI and Cybersecurity therefore
fingerprint on 2 ETFs each. (BUG has full coverage over the 2021–26 daily window, so
the measurement layer includes it.) ETFs and factors are sourced identically across
all three runs; only the stock universe differs.

**Two roles, kept separate.** The 11 GICS sector ETFs are *yardsticks*: each group's
most correlated sector is what the sector-removal test strips out (§3.2). The 18
industry groups are *controls*: they are scored like themes and give every
theme-level result a benchmark. A sector ETF cannot be a control group, because its
closest yardstick is itself and it would lose all its tracking by construction.

**How the 18 controls were chosen — a rule, fixed before any result was seen:**

1. **Candidates** (`CRSP_build.ipynb` C10): industry ETFs one level below GICS sector,
   19 candidate groups, organised by GICS sector. A fund qualifies if it existed
   before 2018, reached $50m and still trades; a group needs at least 2 qualifying
   funds. All 19 groups passed. Funds are aggregated by ticker across CRSP PERMNO
   spans, so a sponsor change is not mistaken for a closure (the bug in the §2.3 scan).
2. **Filters** (C11), on daily FF6 residuals over the measurement window, thresholds
   set in advance:
   - drop a group that is a **near-copy of its sector yardstick** (|corr| > 0.90);
   - drop a group that **duplicates an existing theme** (|corr| > 0.80).

   One group was dropped: **Oil & Gas E&P**, a near-copy of XLE (0.921). Two passed
   narrowly and are kept under the rule — Metals & Mining against Critical Minerals
   (0.74) and Software against Cybersecurity (0.70) — and are flagged for robustness.
   No pair of kept industries correlates above 0.80.
3. **Consequences:** KRE, IGV and XBI stop being yardsticks and join the Banks,
   Software and Biotech controls. ARKG leaves Biotech, because its provider describes
   it as a thematic fund rather than an industry index.

The 18 controls: Banks, Biotech, Capital Markets, Health Care Providers, Homebuilders,
Insurance, Medical Devices, Metals & Mining, Midstream Energy, Mortgage REITs, Oil
Services, Pharmaceuticals, Retail, Semiconductors, Software, Telecom, Transportation,
Travel & Leisure.

**Closeness to the sector yardstick still differs.** The 18 controls average 0.50
correlation with their dominant sector ETF, the themes 0.42. Both sets span a similar
range, but the difference is why §4.5 holds closeness fixed.

**Changes to the theme set, recorded for the paper.** The theme set went from 11 to
14 themes earlier in the project, with two substantive changes:

- **AI Infrastructure was removed.** Its ETF blend correlated **0.91** with the
  semiconductor group on FF6 residuals, it retained only 45% of its tracking after
  sector removal, and its pre-2018 constituents were not a coherent theme — the label
  post-dates the funds. IGPT and QTUM were dropped with it; SOXX moved to the
  Semiconductors control.
- **URA moved from Clean Energy to Nuclear Energy.** Uranium is not renewable, and the
  classifiers themselves split it (§2.3).

The four themes added then — Nuclear Energy, Precious Metals Miners, Global
Infrastructure and Internet & E-commerce — were chosen for structural reasons
(small-cap pure-play density, factor diversity), not because they were expected to
work. Precious Metals Miners turning out to be the strongest group (§4.6) was not
anticipated.

### 2.3 The ETF universe, and why no classifier can group it

The CRSP file contains every US-listed ETF over the period, including those that
closed. Among funds that existed at the start of the sample and ever reached $50m
(1,509 funds), **273 appear to have closed — 258 liquidated and only 15 merged.**
Thematic funds mostly die outright rather than being absorbed, and every one of them
is invisible to a current-listings pull.

> **This figure is an upper bound and is not yet publishable.** The scan behind it
> groups by PERMNO, so a fund that changes sponsor is recorded as a closure plus a new
> fund (TAN, SILJ and MJ are flagged closed while still trading). The control screen
> (C10) already uses the corrected per-ticker logic; the closure count has not yet
> been recomputed with it. See §9.

**No standard classification scheme can represent a theme.** The CRSP mutual fund
summary carries three independent classifiers — `lipper_class`, `lipper_obj_cd` and
`crsp_obj_cd`. All three fail in both directions. They merge distinct themes:

| Code | Themes collapsed into it |
|---|---|
| `GTK` Global Science & Technology | Cybersecurity, Fintech, Robotics |
| `ID` Industrials | Defense, US Infrastructure, Agribusiness |
| `BM` Basic Materials | Critical Minerals, Timber |
| `AE` Alternative Energy | Clean Energy, Uranium |

And they split single themes: Agribusiness spans `ID` and `S`; Critical Minerals
spans `BM` and `AE`; Cybersecurity spans `TK` and `GTK`. All three are sector
schemes, and themes cut across sectors. There is therefore no off-the-shelf
classification to use, so the theme set must be hand-specified — the source of the
selection look-ahead recorded in §7.

**Providers disagree about their own themes.** Mean pairwise correlation of weekly
FF6-residual returns among a group's own ETFs — how much of a target there is to hit
before the engine is asked to hit it:

| Theme | Agreement | | Industry | Agreement |
|---|---|---|---|---|
| **Precious Metals Miners** | **0.94** | | Mortgage REITs | 1.00 |
| Cybersecurity | 0.91 | | Oil Services | 0.97 |
| Defense | 0.90 | | Insurance | 0.92 |
| Timber & Forestry | 0.88 | | Semiconductors | 0.90 |
| Global Infrastructure | 0.88 | | Midstream Energy | 0.89 |
| Water | 0.82 | | Homebuilders | 0.84 |
| Robotics & AI | 0.80 | | Medical Devices | 0.82 |
| Clean Energy | 0.78 | | Software | 0.81 |
| Nuclear Energy | 0.69 | | Biotech | 0.80 |
| Fintech | 0.63 | | Banks | 0.79 |
| Internet & E-commerce | 0.59 | | Health Care Providers | 0.78 |
| US Infrastructure | 0.53 | | Pharmaceuticals | 0.77 |
| Agribusiness | 0.48 | | Transportation | 0.75 |
| **Critical Minerals** | **0.43** | | Capital Markets | 0.73 |
| | | | Metals & Mining | 0.69 |
| | | | Telecom | 0.67 |
| | | | Travel & Leisure | 0.55 |
| | | | Retail | 0.37 |

Themes span 0.43–0.94; industries mostly agree (median 0.80). §4.4 shows that where
theme providers disagree, ranking fails.

### 2.4 How the ETFs are built — and why it might matter

A US small-cap basket can only hold US small caps. An ETF that holds foreign stocks,
or that is cap-weighted towards megacaps, is harder for such a basket to resemble for
reasons unrelated to its theme. Themes and industries differ sharply on this:

| Group average share of… | Equal-weighted funds | Funds whose index is not global |
|---|---|---|
| 14 themes | 14% | 31% |
| 18 industries | 36% | 94% |

Two sources measure it:

- **Documented construction** (`config/etf_construction.csv`): each of the 88 scored
  ETFs' weighting method and index eligibility universe (US, US-listed, North
  America, global). 24 facts were checked against a source; 64 follow from the index
  family (e.g. the SPDR Select Industry family is modified equal-weight, MSCI ACWI
  indices are global). Several funds changed index inside the sample window — HACK and
  IPAY in January 2024, IBUY in 2024 — and the five Invesco "Dynamic" funds were
  renamed in 2023 and not re-checked.
- **Returns-based exposures** (`Diagnostics.ipynb` D6), estimated for every ETF in
  every forward window, so they describe each fund *as it was then*:
  - `foreign_beta` — sensitivity to the non-US component of VXUS, after removing the
    US market, the FF styles and US energy and materials (XLE, XLB), so that commodity
    swings are not mistaken for geography;
  - `smb_beta` — loading on the size factor: how small-cap the fund's holdings behave.

The two sources agree, which validates the returns-based measures:

| | foreign_beta | smb_beta |
|---|---|---|
| Funds tracking a global index | 0.63 | — |
| Funds tracking a domestic index | 0.04 | — |
| Equal-weighted funds | — | 0.61 |
| Other funds | — | 0.22 |

Over the sample, themes carry **+0.35 more foreign exposure** and **0.13 less
small-cap tilt** than industries. §4.3 tests whether that explains the gap.

---

## 3. How the claims are measured

All measurements run on the forward window after each rebalance date, using
residuals fitted *inside* that window. This decomposes comovement that has already
occurred; it is not a forecast, so in-window fitting introduces no look-ahead.

**Measurement frequency is daily** while the model remains weekly: at weekly
frequency the evaluation target is too noisy to resolve the result (§4.4).

### 3.1 Tracking

```
tracking = corr( mean_i∈basket ε_it , mean_j∈group ε_jt )
```

Two estimators appear below and should not be compared number for number: the
engine's own weekly forward-window tracking (`basket_residual_etf_corr`, used in
§4.1) and the daily measurement layer's `corr_raw` (§4.2–§4.5). They rank groups
differently in detail but agree in every direction reported.

### 3.2 Sector share

Both sides are regressed on the dominant sector yardstick and what remains is
correlated:

```
b̃ = b − X(X′X)⁻¹X′b        X = [1, dominant sector ETF residual]
ẽ = e − X(X′X)⁻¹X′e
corr_ex_top = corr(b̃, ẽ)        loss = corr_raw − corr_ex_top
```

The dominant sector is the GICS yardstick most correlated (in absolute value) with
the group's ETF blend in that window. `loss` is the tracking the sector takes away; it
is defined for every group-period. The ratio `corr_ex_top / corr_raw` (retention) is
reported only for comparison: it is undefined whenever `corr_raw ≤ 0.05`, which drops
153 of 512 group-periods (30%), and unstable near that boundary (§4.5).

### 3.3 Rank IC

```
exposure_i = corr( ε_it , mean_j∈group ε_jt )   over the forward window
rank IC    = ρ_Spearman( score_i , exposure_i )
```

### 3.4 The measurement-ceiling correction

`exposure_i` is estimated, not observed. A rank IC against a noisy target is
attenuated toward zero whether or not the model has skill, so **a low IC is not by
itself evidence of no skill.** Reliability is measured by splitting the forward
window in half and scaling to the full window by Spearman-Brown:

```
R = 2 r_half / (1 + r_half)          ceiling = √R          ρ_true = ρ_obs / √R
```

If `ρ_true` is real it must be stable when R changes; if it is an artefact it will
move. §4.4 runs that test across six measurements spanning a fourfold range of R.

### 3.5 Per-ETF measurement (D6)

Tests 1 and 2 compare each basket with the *average* of its group's ETFs. D6 also
compares the same basket with **each ETF separately**. Basket, group and period are
identical across a group's ETFs, so differences between them come from the funds.
D6 reproduces Tests 1 and 2 exactly (maximum difference 3×10⁻¹⁶ over 1,088
matched rows), so its per-ETF numbers are not an artefact of
re-implementation.

### 3.6 Inference

The unit of comparison between themes and industries is the **group** (14 against
18), because the question is about groups and because periods within a group are not
independent: 52-week windows stepped quarterly overlap by 75%, leaving roughly four
independent years. Tests used:

- **Permutation of group labels** — if "theme" versus "industry" made no difference,
  any 14 of the 32 groups could have been the themes. Exact or Monte Carlo over the
  relabellings. Each group keeps its whole history, so overlap and market regimes are
  held fixed rather than modelled, and no distribution is assumed.
- **Freedman–Lane permutation** for a theme effect while holding covariates fixed.
- **Cluster bootstrap over groups** for within-group (per-ETF) effects.

A block bootstrap over periods was tried first and set aside as the primary test: with
4 effective years it assumes one stable process across a 2022 drawdown and a 2025
rally, and resampling 7–18 groups with replacement is too coarse. It answers a
different question — whether a result would hold in other years — which only more
history can settle (§9).

---

## 4. Results

### 4.1 Universe construction mattered far more than survivorship — ESTABLISHED

Median tracking of the engine's own forward windows (`basket_residual_etf_corr`,
pooled over group-periods):

| | Run A Yahoo | Run B CRSP survivors | Run C CRSP full | Construction (A→B) | Survivorship (B→C) |
|---|---|---|---|---|---|
| 14 themes | 0.418 | 0.173 | 0.154 | 0.245 | 0.019 → **93% / 7%** |
| 18 industries | 0.575 | 0.279 | 0.287 | 0.296 | −0.008 → **~100% / 0%** |
| Group-periods beating placebo (p < 0.10) | 58% | 33% | 32% | | |

Run A → Run B holds survivorship constant, so that difference is universe
construction alone; Run B → Run C is survivorship. The 11-theme runs gave
0.343 → 0.101 → 0.086 (94% / 6%). **The decomposition holds on three group sets — the
original 11 themes, the current 14, and 18 industry groups it was never fitted to.**

This cuts against the received wisdom. Papers using free data routinely flag
survivorship and rarely audit universe construction. Here the audited risk was
second-order and the unaudited one decisive. §6 shows what the contaminated universe
gets wrong and, honestly, what it gets right.

### 4.2 Holdings-free replication works better for industries than for themes — SUPPORTED

The main substantive result. It holds on both measures, in all three universes, at
every horizon.

**Ranking.** Corrected rank IC, mean over groups (§3.4):

| Run | Horizon | 14 themes | 18 industries | p (industries > themes) |
|---|---|---|---|---|
| C — CRSP full | 13w | −0.029 | +0.079 | 0.051 |
| | 26w | −0.048 | +0.095 | 0.026 |
| | 52w | **−0.070** | **+0.100** | **0.019** |
| B — survivors | 13w | −0.042 | +0.092 | 0.026 |
| | 26w | −0.070 | +0.100 | 0.014 |
| | 52w | −0.100 | +0.106 | 0.010 |
| A — Yahoo | 52w | +0.045 | +0.242 | 0.007 |

p-values from permutation of group labels (§3.6). Across the eligible pool, industries
rank their candidates the right way round; themes rank them slightly the wrong way
round. Pooled over all 32 groups the corrected IC is +0.025 — the earlier "no usable
ranking" is a statement about themes.

**The ranking gap sits below the basket, not inside it.** Within the 30 stocks the
engine actually selects, themes and industries rank equally well (group means of the
uncorrected within-basket IC):

| Run | Horizon | Themes, within basket | Industries, within basket | p | Themes, pool | Industries, pool | p |
|---|---|---|---|---|---|---|---|
| C | 13w | +0.067 | +0.084 | 0.37 | −0.025 | +0.045 | 0.07 |
| C | 52w | +0.091 | +0.089 | 0.52 | −0.065 | +0.059 | 0.02 |
| B | 52w | +0.083 | +0.115 | 0.30 | −0.096 | +0.068 | 0.01 |

13 of 14 themes rank positively inside the basket (Run C, 52 weeks); 3 of 14 across the
pool. For themes the score is informative at the top and inverts further down; for
industries it is informative throughout (§4.4). For an investor holding the basket,
the theme penalty is therefore in tracking, not in the order of the selected stocks.
The within-basket comparison uses 30 stocks with a narrow score range, so it is noisy
and not reliability-corrected; read it as "no detectable gap", not as equality.

**Tracking.** Pooled over group-periods, industries track at 0.287 against 0.154 for
themes (Run C) and beat their placebos more often (36% of periods against 27%). Tested
with the group as the unit (daily `corr_raw`, median per group, 52 weeks, two-sided
permutation p):

| | All 32 groups | Without Precious Metals Miners |
|---|---|---|
| Run C: themes minus industries | −0.071 (p 0.36) | **−0.127 (p 0.03)** |
| Run B: themes minus industries | −0.048 (p 0.52) | −0.101 (p 0.08) |

**Precious Metals Miners masks the tracking gap.** It is a theme, and the best tracker
in the study (0.87), so it lifts the theme average. Without it themes track about 0.13
worse than industries. Both versions are reported; the exception is the subject of
§4.6.

**What makes a group work is not its label.** The four best-tracked groups are one
theme and three industries:

| Group | Type | Tracking | Placebo: median p, share of periods < 0.10 | Rank IC (corrected) |
|---|---|---|---|---|
| Precious Metals Miners | theme | 0.869 | 0.048, 84% | +0.273 |
| Oil Services | industry | 0.851 | 0.048, 74% | +0.176 |
| Banks | industry | 0.666 | 0.048, 89% | +0.623 |
| Mortgage REITs | industry | 0.612 | 0.048, 84% | +0.316 |

A median placebo p of 0.048 is the minimum attainable with 20 placebos: the basket
beat every random basket in most periods. All four are many small listed firms driven
by one strong economic factor — gold, oil, interest rates and credit (§4.6). Banks is
not an artefact of the March 2023 failures: it tracks above 0.5 in 16 of 19 quarters,
and the window covering the failures (starting December 2022) is its weakest interior
quarter at 0.21.

**Per group, Run C** (tracking is the engine's weekly measure; the rest are daily, 52
weeks):

| Group | Type | Tracking | Placebo p (share < 0.10) | Ex-sector | Loss | Dominant sector (closeness) | Rank IC | Agreement |
|---|---|---|---|---|---|---|---|---|
| Precious Metals Miners | T | 0.869 | 0.048 (84%) | 0.826 | 0.026 | XLB (0.40) | +0.273 | 0.94 |
| Oil Services | I | 0.851 | 0.048 (74%) | 0.424 | 0.258 | XLE (0.80) | +0.176 | 0.97 |
| Banks | I | 0.666 | 0.048 (89%) | 0.532 | 0.051 | XLF (0.43) | +0.623 | 0.79 |
| Mortgage REITs | I | 0.612 | 0.048 (84%) | 0.495 | 0.063 | XLRE (0.38) | +0.316 | 1.00 |
| Travel & Leisure | I | 0.424 | 0.143 (47%) | 0.029 | 0.035 | XLY (0.24) | −0.089 | 0.55 |
| Semiconductors | I | 0.403 | 0.095 (53%) | 0.155 | 0.121 | XLK (0.68) | +0.079 | 0.90 |
| Critical Minerals | T | 0.382 | 0.143 (37%) | 0.139 | 0.040 | XLB (0.45) | −0.211 | 0.43 |
| Insurance | I | 0.372 | 0.333 (21%) | 0.223 | 0.043 | XLF (0.59) | +0.428 | 0.92 |
| Internet & E-commerce | T | 0.334 | 0.190 (26%) | 0.083 | 0.005 | XLC (0.46) | −0.009 | 0.59 |
| Metals & Mining | I | 0.327 | 0.238 (26%) | 0.232 | 0.063 | XLB (0.52) | −0.185 | 0.69 |
| Software | I | 0.321 | 0.190 (16%) | 0.107 | 0.027 | XLI (0.25) | +0.208 | 0.81 |
| Retail | I | 0.246 | 0.143 (47%) | 0.126 | 0.036 | XLY (0.39) | +0.123 | 0.37 |
| Nuclear Energy | T | 0.244 | 0.190 (32%) | 0.134 | 0.006 | XLB (0.19) | −0.258 | 0.69 |
| Capital Markets | I | 0.226 | 0.286 (26%) | 0.069 | 0.079 | XLF (0.62) | +0.384 | 0.73 |
| Cybersecurity | T | 0.206 | 0.238 (5%) | 0.111 | 0.014 | XLK (0.14) | +0.284 | 0.91 |
| US Infrastructure | T | 0.179 | 0.286 (32%) | 0.054 | 0.039 | XLI (0.70) | −0.045 | 0.53 |
| Midstream Energy | I | 0.178 | 0.476 (11%) | 0.078 | 0.144 | XLE (0.67) | −0.194 | 0.89 |
| Biotech | I | 0.162 | 0.190 (26%) | −0.025 | 0.091 | XLV (0.56) | −0.179 | 0.80 |
| Health Care Providers | I | 0.141 | 0.429 (11%) | 0.021 | 0.068 | XLV (0.58) | +0.240 | 0.78 |
| Medical Devices | I | 0.133 | 0.429 (0%) | 0.014 | 0.033 | XLV (0.56) | +0.037 | 0.82 |
| Homebuilders | I | 0.130 | 0.143 (42%) | 0.139 | 0.010 | XLI (0.34) | +0.109 | 0.84 |
| Water | T | 0.119 | 0.143 (32%) | 0.130 | 0.027 | XLI (0.47) | +0.208 | 0.82 |
| Fintech | T | 0.110 | 0.190 (26%) | 0.023 | 0.020 | XLF (0.25) | −0.176 | 0.63 |
| Robotics & AI | T | 0.078 | 0.381 (16%) | 0.076 | 0.020 | XLK (0.28) | −0.168 | 0.80 |
| Pharmaceuticals | I | 0.070 | 0.286 (26%) | 0.014 | 0.114 | XLV (0.78) | −0.122 | 0.77 |
| Global Infrastructure | T | 0.065 | 0.333 (21%) | 0.024 | 0.090 | XLU (0.72) | −0.084 | 0.88 |
| Agribusiness | T | 0.036 | 0.619 (11%) | 0.030 | 0.011 | XLB (0.46) | −0.308 | 0.48 |
| Timber & Forestry | T | 0.030 | 0.381 (21%) | 0.072 | 0.014 | XLB (0.47) | −0.044 | 0.88 |
| Transportation | I | −0.019 | 0.190 (26%) | −0.029 | 0.005 | XLI (0.42) | −0.059 | 0.75 |
| Clean Energy | T | −0.024 | 0.381 (16%) | 0.013 | −0.000 | XLF (0.22) | −0.332 | 0.78 |
| Telecom | I | −0.027 | 0.286 (26%) | −0.023 | −0.010 | XLU (0.18) | −0.098 | 0.67 |
| Defense | T | −0.095 | 0.476 (21%) | 0.026 | −0.004 | XLI (0.60) | −0.116 | 0.90 |

Financial industries rank best of all groups (Banks +0.62, Insurance +0.43, Capital
Markets +0.38, Mortgage REITs +0.32). Weak closeness for Software (XLI, 0.25) and
Telecom (XLU, 0.18) reflects megacap-dominated yardsticks rather than an odd
classification: once the market factor is removed, what remains of XLK and XLC is
mostly a handful of megacaps (§7).

### 4.3 ETF construction does not explain the gap — SUPPORTED, one channel open

Themes are mostly global, cap-weighted funds; industries mostly domestic, often
equal-weighted (§2.4). Three tests ask whether that, rather than the label, drives
§4.2.

**Test 1 — documented construction, across groups (D5).** Theme coefficient holding
the share of equal-weighted and of non-global ETFs fixed (Freedman–Lane):

| Run C | No controls | Construction held fixed |
|---|---|---|
| Tracking (engine) | −0.109 (p 0.21) | −0.239 (p 0.05) |
| Rank IC (corrected, 52w) | −0.170 (p 0.04) | −0.126 (p 0.29) |

Run B is the same (tracking −0.107 → −0.205; IC −0.206 → −0.128). Equal-weighting, if
anything, *lowers* tracking (−0.38, p 0.11) — the opposite of the objection. But at
group level, theme and geography are almost the same split, so this test cannot
separate them for ranking.

**Test 2 — the clean test: same basket, same quarter, different fund (D6–D7).**
Within each group and period, does the basket track or rank better against its more
domestic, or more small-cap, ETF? Effects per unit of exposure, 95% CI from a group
bootstrap, and the share of the theme gap they would produce given the themes'
+0.35 foreign / −0.13 small-cap difference:

| Run C, 52w | Foreign exposure | Small-cap tilt | Share of theme gap explained |
|---|---|---|---|
| Tracking | +0.004 [−0.05, +0.06] | +0.054 [−0.05, +0.21] | **8%** |
| Tracking, excl. changed/unchecked ETFs | +0.036 [−0.02, +0.10] | +0.073 [−0.04, +0.24] | −5% |
| Rank IC (pool) | −0.121 [−0.32, +0.00], p 0.05 | −0.078 [−0.15, +0.02] | **27%** |
| Rank IC, excl. changed/unchecked ETFs | −0.041 [−0.14, +0.02] | −0.054 [−0.13, +0.05] | **6%** |

"Changed/unchecked" are the eight funds whose index changed in the window or could not
be verified (HACK, IPAY, IBUY and the five Invesco Dynamic funds). Run B: tracking 1%
(−11% excluding), ranking 27% (6% excluding). The non-overlapping 13-week windows
agree: tracking 1% (−7%), ranking 21% (0.5%).

Global holdings make no difference to how well a basket tracks a fund. They lower
ranking somewhat, enough to account for at most about a quarter of the theme gap —
and that rests on the eight funds whose construction changed or is unverified; without
them it is about 5%.

**Test 3 — returns-based exposures across groups (D7 step 4).** Test 1 with each
group's measured foreign exposure and small-cap tilt in place of documented labels —
answering the concern that today's construction may not describe a fund over the
whole window:

| Run C, 52w | No controls | Exposures held fixed |
|---|---|---|
| Tracking, all 32 groups | −0.071 (p 0.36) | −0.168 (p 0.04) |
| Tracking, without Precious Metals | −0.127 (p 0.03) | −0.151 (p 0.03) |
| Rank IC (pool, uncorrected), all 32 groups | −0.121 (p 0.05) | −0.095 (p 0.17) |
| Rank IC (pool, uncorrected), without Precious Metals | −0.142 (p 0.02) | −0.082 (p 0.18) |

Run B agrees in every cell. The widening on tracking with all 32 groups is Precious
Metals again: a global fund that tracks best, so holding foreign exposure fixed removes
its lift to the theme average. Without it, construction barely moves the tracking gap.

**Verdict.** ETF construction does not explain the theme gap in tracking at all, and
explains little of it in ranking. The headline stands with one qualification:

> **Open channel — basket selection.** Test 2 holds the basket fixed, so it rules out
> construction as a reason the *same basket* matches funds differently. It cannot rule
> out construction as a reason the engine *builds worse baskets* for global themes —
> a fingerprint estimated from global funds against a US covariance universe may itself
> be noisier. For tracking, Test 3 covers that channel and the gap holds. For ranking,
> the group-level shrinkage (−0.142 → −0.082 without Precious Metals) leaves room for
> up to ~40% of the ranking gap to run through basket selection. A direct test is in
> §9: re-fingerprint the three themes with two or more domestic funds (Clean Energy,
> Water, Internet) on those funds alone and compare their baskets.

### 4.4 Stock-level ranking and the measurement ceiling — ESTABLISHED (method)

The six measurements that establish the correction (11-theme Yahoo run, weekly and
daily), spanning a fourfold range of target reliability:

| Frequency | Horizon | Obs | Reliability | Ceiling | Rank IC | **Corrected IC** |
|---|---|---|---|---|---|---|
| Weekly | 13w | 13 | 0.161 | 0.402 | 0.022 | **0.054** |
| Weekly | 26w | 26 | 0.220 | 0.469 | 0.028 | **0.060** |
| Weekly | 52w | 52 | 0.301 | 0.549 | 0.030 | **0.055** |
| Daily | 13w | 65 | 0.417 | 0.645 | 0.037 | **0.057** |
| Daily | 26w | 130 | 0.508 | 0.712 | 0.035 | **0.049** |
| Daily | 52w | 260 | 0.655 | 0.810 | 0.039 | **0.048** |

Reliability varies fourfold, raw IC moves with it as √R predicts, and the corrected
figure does not move. The correction also made a successful out-of-sample prediction:
before the daily run, R at 13 weeks was predicted to rise from 0.161 to roughly 0.49
and corrected IC to hold at 0.05; observed 0.417 and 0.057.

On the result universe, pooled medians over group-periods, Run C:

| | Horizon | Reliability | IC, eligible pool | IC, within the basket of 30 | Corrected (pool) |
|---|---|---|---|---|---|
| Themes | 13w | 0.31 | −0.024 | +0.056 | −0.042 |
| | 52w | 0.50 | −0.062 | +0.072 | −0.088 |
| Industries | 13w | 0.37 | +0.030 | +0.083 | +0.050 |
| | 52w | 0.46 | +0.052 | +0.084 | +0.077 |

Reliability is similar for both, so the difference is not a measurement artefact.

**The pool/basket inversion is a theme phenomenon.** For industries, ranking is
positive across the pool and within the basket: the score is informative throughout.
For themes it is positive within the selected 30 and negative across the 250–600
eligible names: the top of the ranking carries signal and extending it inverts.
Consistent with errors-in-variables in the theme scores — noisy fingerprints place
stocks with no real exposure in the middle of the ranking — but untested. Because the
ranking gap in §4.2 lives entirely here, this test has moved up the list (§9).

**Provider agreement predicts ranking for themes.** Agreement among a theme's own ETFs
(§2.3) correlates with its rank IC at **ρ +0.54 (p 0.047)** across the 14 themes;
across industries +0.20 (p 0.42), because industry funds mostly agree; across all 32,
+0.35 (p 0.053). The lowest-agreement themes rank worst: Critical Minerals (0.43,
−0.21) and Agribusiness (0.48, −0.31). Where providers disagree about what a theme
is, the ETF blend corresponds to no coherent target and no ranking can match it. The
correlation runs across groups, so overlap matters less here, but the group-level ICs
are themselves built from overlapping windows; read it as suggestive.

### 4.5 How much of a theme is its sector — DESCRIPTIVE (demoted)

This was the earlier candidate headline ("themes retain their content after sector
removal; industries do not"). With 18 controls and better measures it reduces to a
descriptive fact.

**Run C, 52 weeks, group means** (permutation p, §3.6):

| | 14 themes | 18 industries | p |
|---|---|---|---|
| Tracking before sector removal | 0.146 | 0.212 | n.s. |
| **Tracking the sector takes away** (`loss`) | **0.022** | **0.068** | **0.002** |
| Tracking left after removal | 0.124 (median 0.074) | 0.143 (median 0.092) | 0.60 |
| Retention ratio (for comparison only) | 0.80 | 0.62 | 0.048 |
| Closeness to dominant sector ETF | 0.42 | 0.50 | |
| Sector R²_adj of the ETF blend (median) | 0.29 | 0.33 | |

Run B: loss 0.025 against 0.064 (p 0.008). Themes lose much less tracking to their
sector — but after removal they track no better than industries. **Closeness to the
sector yardstick explains most of the loss** (ρ +0.66 across the 32 groups; +0.76 in
Run B): groups that sit near a sector ETF lose more when it is removed, which is close
to definitional. Holding starting tracking and closeness fixed, themes keep +0.027
more after removal (p 0.031), but without Precious Metals the effect is +0.017
(p 0.16), and +0.012 (p 0.25) in Run B.

**Are themes repackaged industries?** Share of each theme ETF blend's FF6-residual
variance explained (ETF level, daily, 2021–26; R², FF6 residuals; "closest industry" is
the one that adds most to the dominant sector):

| Theme | Dominant sector alone | + closest industry | All 11 sectors | All sectors + 18 industries |
|---|---|---|---|---|
| US Infrastructure | 0.48 | 0.54 (Metals & Mining) | 0.70 | 0.76 |
| Global Infrastructure | 0.51 | 0.59 (Midstream) | 0.62 | 0.70 |
| Critical Minerals | 0.20 | **0.56 (Metals & Mining)** | 0.29 | 0.59 |
| Internet & E-commerce | 0.22 | 0.36 (Software) | 0.40 | 0.58 |
| Water | 0.22 | 0.32 (Homebuilders) | 0.47 | 0.56 |
| Cybersecurity | 0.02 | **0.49 (Software)** | 0.06 | 0.53 |
| Defense | 0.36 | 0.41 (Transportation) | 0.40 | 0.50 |
| Precious Metals Miners | 0.16 | 0.41 (Metals & Mining) | 0.23 | 0.48 |
| Agribusiness | 0.22 | 0.27 (Midstream) | 0.44 | 0.48 |
| Fintech | 0.06 | 0.24 (Software) | 0.19 | 0.38 |
| Timber & Forestry | 0.23 | 0.25 (Homebuilders) | 0.26 | 0.33 |
| Nuclear Energy | 0.04 | 0.25 (Metals & Mining) | 0.12 | 0.33 |
| Robotics & AI | 0.08 | 0.17 (Semiconductors) | 0.18 | 0.30 |
| Clean Energy | 0.05 | 0.11 (Semiconductors) | 0.15 | 0.27 |
| **Median** | **0.21** | **0.34** | **0.28** | **0.49** |

For comparison, the 11 sectors plus the *other* 17 industries explain a median 41% of
an industry. Themes are therefore about as distinct from the sector-and-industry map as
industries are from each other — neither repackaged industries in general, nor more
distinctive. Individually, some are mostly an industry: **Cybersecurity is Software**
(2% → 49%; blend correlation 0.65, fingerprint cosine 0.73), **Critical Minerals is
Metals & Mining** (20% → 56%; 0.73), Robotics & AI tracks Semiconductors (0.51;
cosine 0.53), and US Infrastructure is 70% explained by sectors alone. Others are
mostly unexplained — Clean Energy (73%), Robotics & AI (70%), Nuclear and Timber
(67%) — but the engine fails on most of them, so distinct does not mean recoverable.

### 4.6 The exception that explains the rule — ESTABLISHED (single case), mechanism CONJECTURE

**Precious Metals Miners** is the one theme on which the engine does everything it is
designed to do: tracking 0.869, 0.826 left after sector removal, corrected rank IC
+0.273, and its baskets beat every one of 20 random baskets in most periods (median
placebo p 0.048; below 0.10 in 84% of periods). Its five providers agree more closely
than any other theme's (0.94), and standard factors explain little of it (FF R² 0.21,
lowest of all 32 groups).

It shares its profile with three industries — Oil Services, Banks, Mortgage REITs
(§4.2). The common thread is a **dense small-cap population driven by one strong
economic factor**: hundreds of junior gold and silver miners move with gold; oil
service companies with oil; small banks and mortgage REITs with rates and credit.
Where such a population exists, returns-based discovery works whatever the label.
Where a theme is structurally large-cap (Defense is primes, US Infrastructure is large
contractors) or lacks a single driver (Clean Energy, Robotics, Fintech), there is
nothing coherent to find. This is consistent with everything above, but it rests on
four cases and is untested directly (§9).

### 4.7 Ill-fitting funds within a group — DESCRIPTIVE; effect on selection OPEN

A group's target is the equal-weight blend of its funds, so a fund that represents the
theme poorly pulls the target away from what the others agree on. D8 measures each
fund's **peer fit** — correlation of its FF6 residual with the average of the other
funds in its group — over the 252 trading days *before* each rebalance date, so it
could be used as a screen.

**Worst-fitting fund per group** (mean ex-ante peer fit; full list in D8):

| Fund | Group | Peer fit | Construction |
|---|---|---|---|
| PBJ | Agribusiness | 0.22–0.25 | tiered, US (a food & beverage fund) |
| IBUY | Internet & E-commerce | 0.51–0.53 | equal, global |
| ARKF | Fintech | 0.56 | active, global |
| KBWB | Banks | 0.69 | cap, US |
| CGW | Water | 0.69–0.70 | cap, global |
| XPH | Pharmaceuticals | 0.70–0.71 | equal, US |
| ICLN | Clean Energy | 0.71–0.72 | cap, global |

In two-fund groups both funds get the same fit, so neither can be singled out; the
pairs that agree least are Critical Minerals (LIT, COPX; 0.44), Retail (XRT, RTH;
0.47) and Travel & Leisure (PEJ, JETS; 0.48–0.49).

The same fund is the worst in its group in most quarters, though quarter-to-quarter
persistence of the fit itself is modest (within-group ρ +0.22 to +0.28).

**Dropping the worst fund** (16 groups with 3+ funds, Run C): agreement among the
remaining funds rises by **+0.11 for themes** and +0.07 for industries (Agribusiness
+0.38, without PBJ). But the existing baskets do **not** track the pruned blend better
(−0.007 at 13 weeks, 95% CI [−0.013, −0.001]; −0.005 at 52 weeks). This is evaluation
only: the baskets were built with every fund in the reference set.

**Agreement is a property of the group, not a timing signal.** Across groups, a group's
ex-ante agreement predicts its tracking (ρ +0.40 to +0.50 over 32 groups) and ranking
(+0.39 to +0.46). Within a group over time, higher agreement before a date does not
predict better tracking after it (−0.04 to −0.08).

**The engine already has the screen.** `MatchingConfig.min_etf_agreement`
(`src/matching_v3.py`) drops a fund whose factor-loading cosine agreement with its
siblings falls below a threshold; it is set to 0.0 (off) and has never been run on.
Because matching uses the 75th-percentile distance across a group's funds, a dissenting
fund can veto candidates that match the others well — so it may hurt *selection* more
than this evaluation can show. The test is a Run C with `MIN_ETF_AGREEMENT = 0.4`
(`HANDOFF.md`).

---

## 5. The regime finding

### 5.1 Tracking moves with dispersion at the same time — SUPPORTED

Within each group, periods with higher cross-sectional dispersion in the group's own
eligible pool *during* the forward window are periods of higher tracking: ρ **+0.26**
(Run C), **+0.41** (Run B), +0.10 (Yahoo), 32 groups × 16 periods (D1, "after").

An earlier version measured dispersion market-wide on the Yahoo large-cap panel,
against median tracking per period (11 themes): ρ +0.74 / +0.72 / −0.08. That version
survives detrending (+0.79) but not first differences (+0.20, p 0.48), measures
dispersion on the wrong universe, and **has not been re-run on 32 groups**; it is
superseded by the group-level figures above and by §5.2.

### 5.2 Dispersion measured beforehand predicts tracking — SUPPORTED

Dispersion measured on each group's own eligible pool in the 52 weeks *before* the
rebalance date, against tracking in the 52 weeks *after*. 32 groups, 16 periods, 512
group-periods:

| Run | Before, pooled | **Before, within group** | After, pooled | After, within group |
|---|---|---|---|---|
| C — CRSP full | +0.03 (p 0.47) | **+0.24** (p < 0.001) | +0.08 | +0.26 |
| B — CRSP survivors | +0.03 (p 0.49) | **+0.26** (p < 0.001) | +0.09 | +0.41 |
| A — Yahoo | −0.19 | **−0.11** (p 0.02) | −0.11 | +0.10 |

The relationship lives *inside* each group over time; pooled across groups it is
near zero, because high-dispersion groups are not high-tracking groups. p-values
treat periods as independent and are overstated (§3.6); the replication across two
clean universes and three group sets (11, 21 and 32 groups: +0.24/+0.26, +0.27/+0.33,
+0.24/+0.26) carries more weight than any one of them.

**In usable units** — periods sorted into thirds by prior dispersion, within group:

| Tercile | Run C | Run B | Run A (Yahoo) |
|---|---|---|---|
| Low | 0.157 | 0.159 | 0.441 |
| Mid | 0.160 | 0.162 | 0.418 |
| High | **0.237** | **0.234** | 0.415 |
| **High − low** | **+0.079** | **+0.075** | **−0.027** |
| Share of group-periods tracking > 0.10, low → high | 53% → 65% | 55% → 63% | 91% → 92% |

Tracking rises by about half in the most dispersed third, in both clean universes. 24
of 32 groups show it. Largest gaps: Homebuilders +0.310, Global Infrastructure +0.299,
Metals & Mining +0.278, Clean Energy +0.245, Semiconductors +0.236.

**The regime effect is not thematic.**

| | 14 themes | 18 industries | p (difference) |
|---|---|---|---|
| Mean high − low gap | +0.076 | +0.082 | ~0.9 |
| Groups with a positive gap | 9 | 15 | |
| Mean within-group ρ (before) | +0.18 | +0.20 | 0.84 |

Three of the five largest gaps are industries. **Any returns-based small-cap
replication tracks better when cross-sectional dispersion is high, and themes are no
exception.** ρ ≈ 0.25 is about 6% of variance: a conditioning variable, not a trading
switch.

**The clean universes agree group by group; Yahoo does not.** Rank correlation of
each group's own ρ (before) across runs:

| Pair | Spearman | Sign agreement |
|---|---|---|
| Run C vs Run B | **+0.72** | 26 of 32 |
| Run C vs Yahoo | +0.24 (p 0.19) | — |
| Run B vs Yahoo | −0.07 | — |

Positive ρ in 24, 24 and 15 of 32 groups respectively.

### 5.3 Five groups reverse — OPEN

Groups whose tracking falls as prior dispersion rises, in both clean universes:

| Group | Type | ρ before, Run C | ρ before, Run B | Tercile gap (Run C) |
|---|---|---|---|---|
| Cybersecurity | theme | −0.53 | −0.42 | −0.114 |
| Robotics & AI | theme | −0.49 | −0.19 | −0.054 |
| Telecom | industry | −0.38 | −0.41 | −0.072 |
| Software | industry | −0.15 | −0.02 | −0.033 |
| Banks | industry | −0.09 | −0.02 | −0.027 |

Cybersecurity, Robotics & AI and Telecom are clear in both universes and in the
tercile test; Software and Banks are near zero. With the industry controls in place
the reversal no longer looks thematic either: it clusters in software and
communications (Cybersecurity is Software, §4.5). Untested hypothesis: in these
groups dispersion reflects stock-specific news pulling names apart, whereas in
commodity, rate and infrastructure groups it reflects a common driver pulling them
together. Banks is a different case: it tracks well in every regime (§4.2), so there is
little room for dispersion to help.

### 5.4 Tracking improves through the sample — OPEN

10 of 11 themes tracked better in the second half of the 11-theme runs, and the
leaders were not the young themes (Critical Minerals +0.278, Clean Energy +0.167;
Robotics +0.026), so **theme maturation is rejected as the explanation**. Partly
explained by §5.2: the early windows sit in the 2022 drawdown, when cross-sectional
correlations spiked. **Not recomputed on 32 groups.** A single pooled tracking figure
averages regimes where the engine does nothing with regimes where it works.

### 5.5 The groups are not one crowded trade — ESTABLISHED

Measured on FF5 + momentum residuals of each group's equal-weight ETF blend (D3):

- **Mean pairwise correlation across all 32 groups: 0.04.** Among the 14 themes 0.12;
  themes against industries 0.04. Themes are mildly more related to each other than to
  the controls, which is what a valid control set looks like.
- One pair above 0.70 and seven above 0.50: Critical Minerals–Metals & Mining (0.73),
  Biotech–Pharmaceuticals (0.67), Cybersecurity–Software (0.65), Midstream–Oil
  Services (0.58), Metals & Mining–Precious Metals (0.54), US Infrastructure–Water
  (0.54), Semiconductors–Robotics & AI (0.51). Three of these are the theme-to-industry
  overlaps of §4.5, found independently.
- Fingerprint overlap in the engine's own factor space agrees: **21 of 496 pairs**
  above cosine 0.40, led by Biotech–Pharmaceuticals 0.79, Cybersecurity–Software 0.73
  and Midstream–Oil Services 0.71.

**Factor diversity.** Market beta spans 0.71 (Pharmaceuticals) to 1.35
(Semiconductors); FF5+momentum R² spans 0.21 (Precious Metals Miners) to 0.90 (US
Infrastructure). SMB spans 0.03 to 0.98 and HML −0.54 to +1.37: Oil Services, Banks and
Mortgage REITs are strongly value-tilted, Biotech, Internet and Medical Devices the
opposite. The group with the best replication is the one standard factors explain
least, which is consistent with §4.6.

### 5.6 Theme volatility: strong in the window, weak beforehand — SUPPORTED / WEAK

§5.2 uses dispersion across the eligible small caps. D9 uses the theme itself: the
volatility of the group's ETF blend after removing FF5 + momentum.

**In the same window, theme volatility matters a lot.** When the theme's residual
component is loud, tracking is higher (within-group ρ **+0.19** at 13 weeks, **+0.31** at
52 weeks; 22–26 of 32 groups) and stock-level exposures are estimated more reliably
(ρ **+0.31**, 31 of 32 groups; reliability (split-half, scaled to the full window) 0.30
→ 0.41 from the calmest to the loudest third of 13-week windows). Calm windows give
noisy estimates.

**Measured beforehand, it barely predicts.** Run C / Run B, within group:

| Measured over the 63 days before the date | Next 13 weeks | Next 52 weeks |
|---|---|---|
| Theme vol | +0.09 / +0.12 (t 1.7 / 2.7) | +0.06 / +0.08 |
| Theme vol, market vol held fixed | +0.07 / +0.09 | +0.09 / +0.07 |
| Vol pickup (63-day vol / 252-day vol) | +0.04 / +0.05 | +0.10 / +0.12 (t 2.3 / 2.7) |
| Market vol | +0.08 / +0.11 | +0.03 / +0.07 |
| Top minus bottom third of theme vol | +0.028 / +0.046 | +0.015 / +0.020 |

Theme volatility persists only weakly from one quarter to the next (ρ +0.28), so a
quarterly reading says little about the next quarter. Pool dispersion (§5.2, +0.24 /
+0.26 at 52 weeks) is the stronger signal measured beforehand. Loud spells in themes
are shorter than the quarterly cycle, which is consistent with Candès et al. (FAJ
2025), who define a theme as a transient correlation among residual returns.

**The part that helps is not the distinctively thematic part.** Removing the 11 sectors
and the industry groups as well leaves a "pure" theme component. Its volatility
predicts tracking less than the FF6-residual volatility does (+0.03 / +0.07 at 13
weeks), and a theme's distinctness from sectors and industries predicts tracking
*negatively* (−0.13 / −0.16 at 13 weeks, t −2.1 / −2.9): themes track better in the
quarters when they move more like an industry. Distinctness itself is stable (mean 0.48
for themes, 0.52 for industries; within-group SD 0.06 for themes, 0.07 for industries).
Tracking here is measured against the full ETF blend, which includes its industry part.
Whether baskets capture the pure component is untested and is the next question for
angle 3 (`HANDOFF.md`).

---

## 6. What the contaminated universe did — a methodological result

Run A is **not a result** and none of its numbers should be published as findings.
It is evidence about free data.

Three defects, none of which is survivorship:

1. **Universe overlap.** The target and covariance universes were designed disjoint
   by size ($50M–$1bn and ≥$1bn). In the data they shared **1,274 names — 61% of the
   target universe** — including Alcoa, American Airlines and Ambev, all several
   billion dollars. The `marketCap` field the filters relied on did not do what the
   code assumed. The engine was therefore scoring large caps plausibly held by the
   very ETFs it matched them against, making part of the tracking mechanical.
2. **Incomplete source lists.** 2,650 tickers against 4,193 securities still listed
   at the end of the CRSP sample — roughly 1,500 live companies absent for reasons
   unrelated to survivorship. 109 of 2,650 (4.1%) did not match CRSP at all.
3. **Fixed membership.** Today's market cap applied to every historical date.

**Same 32 groups, same code, same measurement:**

| Structure | Run C | Run B | Run A (Yahoo) |
|---|---|---|---|
| Tracking, themes / industries | 0.154 / 0.287 | 0.173 / 0.279 | **0.418 / 0.575** |
| Group-periods beating placebo | 32% | 33% | **58%** |
| Theme rank IC, corrected (13/26/52w) | − − − | − − − | **+ + +** |
| Industries rank better than themes (52w, p) | 0.019 | 0.010 | 0.007 |
| Prior dispersion predicts tracking (within group) | +0.24 | +0.26 | **−0.11** |
| High − low tercile gap | +0.079 | +0.075 | **−0.027** |
| Per-group ρ (before) agrees with Run C | — | +0.72 | +0.24 |
| **Per-group tracking order agrees with Run C** | — | +0.88 | **+0.61** |

**What free data gets wrong:** levels and dynamics. It overstates tracking two- to
threefold, nearly doubles the share of baskets that beat chance, turns the theme
ranking positive (+0.060 / +0.053 / +0.045 against −0.029 / −0.048 / −0.070), and
removes the regime structure entirely: tracking is 0.441, 0.418 and 0.415 across
terciles of a variable that moves it by half in both clean universes. Its measured
reliability is the *highest* of the three (pooled 0.44 / 0.54 / 0.64), so the
correction cannot be blamed: the contaminated target is easier to measure and
measures the wrong thing.

**What free data gets right:** the cross-section. Groups that track well on CRSP track
well on Yahoo (+0.61), and industries beat themes in all three universes. A researcher
using free data would rank the groups roughly correctly and draw every quantitative
and dynamic conclusion wrongly.

**A diagnostic others can apply:** a real signal varies with its environment. If a
result does not move with the regime, suspect the universe before the model.

---

## 7. Limitations

**Few independent observations.** 52-week windows stepped quarterly overlap by 75%,
leaving about four independent years. The group-level permutation tests (§3.6) are
valid for *these 32 groups over this period*; they say nothing about other years.
Whether the theme gap holds in a different market is a question only more history can
answer. Within-group p-values that treat periods as independent (§5) are overstated.

**The selection channel is untested** (§4.3). Construction is ruled out as a reason
the same basket matches funds differently, not as a reason the engine builds worse
baskets for global themes. Up to ~40% of the pool ranking gap could run through it.

**The specification evolved.** The sector test went from a retention ratio (7
controls) to `loss` (18 controls) to `loss` with closeness held fixed; the construction
test was added after the theme gap appeared, in response to an objection. Each step is
recorded here with its results, including the claims it withdrew. The paper should
report the path, not only the end point.

**Multiple testing.** 32 groups and several metrics. Per-group claims rest on the
placebo test, which with 20 placebos cannot report p below 0.048. Four groups reach
that floor; whether they would clear a stricter threshold is unknown until a final run
with more placebos (§9). §4.6 rests on one theme and three industries.

**Group selection.** The 14 themes were chosen by hand in 2026, and §2.3 shows no
classifier could have chosen them instead. The 18 controls were chosen by a rule fixed
in advance (§2.2), which removes the look-ahead on that side but not on the theme side.
Two controls passed the duplicate filter narrowly (Metals & Mining, Software).

**Yardsticks dominated by megacaps.** Once the market factor is removed, XLK and XLC
are mostly a handful of megacaps' own movements. Groups whose natural sector is
technology or communications (Software, Cybersecurity, Telecom, Robotics) therefore
show low closeness and little sector loss for reasons unrelated to their content.

**GICS changed inside the window.** In March 2023 payment companies moved from
Information Technology to Financials, changing XLK and XLF as yardsticks for Fintech,
Software and Capital Markets. The September 2018 creation of Communication Services
precedes the daily window (January 2021), so XLC exists throughout.

**ETFs changed inside the window.** HACK and IPAY changed index in January 2024 and
IBUY in 2024; the five Invesco Dynamic funds were renamed in 2023 and not re-checked.
Results are reported with and without these eight funds (§4.3).

**Exposures are estimated.** `foreign_beta` and `smb_beta` come from the same window as
the tracking and carry estimation error, which pulls within-basket effects towards zero.
They separate global from domestic funds cleanly (0.63 against 0.04, §2.4), so the
attenuation is limited, but the within-basket effects are lower bounds.

**ETF-side survivorship.** The ETF set contains only survivors, and thematic ETFs
typically launch after a theme has run. Measured (§2.3) but not corrected. **CRSP
fixes survivorship on the stock side; the ETF side is quantified but open.**

**The §2.3 closure count is inflated** by the PERMNO grouping. 273 is an upper bound;
the corrected count is not yet computed.

**Per-group estimates are unstable.** Under Run A, Defense moved from −0.01 (weekly)
to +0.17 (daily) and Fintech from +0.11 to −0.06 — same stocks, same periods. Only
signs that replicate across universes and measurements should be reported.

**Microstructure noise in daily returns.** Stale prices and bid-ask bounce in thinly
traded small caps bias daily correlations towards zero; the daily results are
conservative. No Dimson correction applied.

**Membership staleness** up to one quarter. **Return floor** at −99% (1 observation).
**ADRs excluded** — defensible, but a deviation from a Yahoo-style pull. **Factor
identity** not comparable across periods (§1). **Degrees of freedom:** the 15-parameter
`corr_ex_sector` is undefined at 13 weeks; reported sector results use the single-control
`corr_ex_top`, which is safe at every window.

---

## 8. Status of every claim

| Claim | Status | Evidence |
|---|---|---|
| Universe construction cost far more than survivorship | Established | §4.1 — 93/7 themes, ~100/0 industries; holds on 11, 14 and 18-group sets |
| Free data overstates tracking and placebo passes, flips theme ranking, erases the regime | Established | §6 — same 32 groups, same code |
| Free data preserves the group ordering | Established | §6 — tracking order +0.61 vs Run C |
| The two clean universes agree group by group | Established | §5.2, §6 — tracking order +0.88, regime ρ +0.72 |
| **Industries rank better than themes across the eligible pool** | **Supported** | §4.2 — corrected IC −0.070 vs +0.100, p 0.019 (Run C), 0.010 (B) |
| Inside the selected basket, themes rank as well as industries | Supported | §4.2 — +0.091 vs +0.089 (Run C 52w) |
| **Industries track better than themes, excluding Precious Metals** | **Supported** | §4.2 — −0.127 (p 0.03) Run C, −0.101 (p 0.08) Run B |
| ETF construction does not explain the tracking gap | Supported | §4.3 — within-basket share 8% (−5% excl.); gap holds with exposures fixed |
| ETF construction explains little of the ranking gap | Supported, one channel open | §4.3 — within-basket 27% (6% excl.); selection channel untested |
| Provider agreement predicts theme ranking | Supported | §4.4 — ρ +0.54 (p 0.047) across 14 themes |
| The ranking null is not a measurement artefact | Established | §4.4 — 6 measurements, R 0.16–0.66, corrected IC flat |
| The theme pool/basket inversion is errors-in-variables | Open | §4.4 — consistent, untested |
| Themes lose less tracking to their sector than industries | Established (descriptive) | §4.5 — loss 0.022 vs 0.068, p 0.002 |
| Themes keep more tracking after sector removal | **Not supported** | §4.5 — 0.124 vs 0.143, p 0.60 |
| Most of the sector loss is closeness to the yardstick | Supported | §4.5 — ρ +0.66 / +0.76 |
| Themes are as distinct from sectors and industries as industries are from each other | Supported | §4.5 — median 49% vs 41% explained |
| Cybersecurity ≈ Software; Critical Minerals ≈ Metals & Mining; Robotics ≈ Semiconductors | Established | §4.5, §5.5 — explained variance, blend corr and fingerprint cosine agree |
| No standard classifier can represent a theme | Established | §2.3 |
| Precious Metals Miners is a genuine exception | Established (single case) | §4.6 — tracking 0.87, IC +0.27, placebo floor in 84% of periods |
| Dense small caps with one economic driver is what makes a group work | Conjecture | §4.6 — four cases, no direct test |
| Prior dispersion predicts tracking | Supported | §5.2 — within-group +0.24/+0.26, 24 of 32 groups |
| Tracking rises by half in the most dispersed third | Supported | §5.2 — +0.079/+0.075 |
| **The regime effect is not thematic** | **Supported** | §5.2 — +0.076 themes vs +0.082 industries |
| Software and communications groups reverse on dispersion | Open | §5.3 — replicates, no mechanism tested |
| Tracking improves through the sample | Open | §5.4 — not re-run on 32 groups |
| The group set is not one crowded trade | Established | §5.5 — mean pairwise 0.04; 21 of 496 fingerprint pairs > 0.40 |
| Thematic ETFs mostly liquidate rather than merge | Open | §2.3 — closure count inflated |
| Some funds fit their group badly (PBJ, IBUY, ARKF, CGW, ICLN) | Established (descriptive) | §4.7 — ex-ante peer fit 0.22–0.72 |
| Dropping the worst fund makes the group more coherent | Established | §4.7 — agreement +0.11 themes, +0.07 industries |
| Dropping the worst fund improves the baskets | Open | §4.7 — not in evaluation; needs a run with `MIN_ETF_AGREEMENT = 0.4` |
| Group agreement predicts tracking and ranking across groups | Supported | §4.7 — ρ +0.40 to +0.50 |
| Theme volatility goes with tracking and estimate reliability in the same window | Supported | §5.6 — +0.19/+0.31 tracking, +0.31 reliability (31/32) |
| Theme volatility measured beforehand predicts tracking | Weak | §5.6 — +0.09/+0.12 at 13w, weaker at 52w |
| Themes track better when they move like an industry | Supported, needs care | §5.6 — distinctness −0.13/−0.16 at 13w; target includes industry part |
| ~~Themes retain their content after sector removal; industries do not~~ | **Withdrawn** | §4.5 |
| ~~Industries do not rank better than themes~~ | **Withdrawn** | §4.2 |
| ~~Free data manufactures a theme-vs-industry gap~~ | **Withdrawn** | §4.1, §6 |

---

## 9. Outstanding work

**The paper is parked** (8 December 2026). The list below is what it would need. New
work on angles 3 and 4 is planned in `HANDOFF.md`.

**Blocking for submission**

1. **Selection-channel test** (§4.3). Re-fingerprint Clean Energy (PBW, QCLN), Water
   (PHO, FIW) and Internet (FDN, PNQI) on their domestic funds only, rerun Run C, and
   compare baskets, tracking and ranking with the global versions. Closes the one open
   route for construction.
2. **Errors-in-variables test** for the theme pool/basket inversion (§4.4): split each
   forward window in half, score on one half, evaluate on the other. Now blocking,
   because the ranking gap in §4.2 lives entirely in that inversion.
3. **Sub-period check.** Split the 19 rebalance dates into halves and confirm the
   tracking and ranking gaps in each. Not a substitute for more history, but the
   cheapest test of whether the result belongs to one regime.
4. **Fix the ETF closure count** (§2.3, §7) with the per-ticker logic C10 already uses.
5. **Final Run C with more placebos**, to resolve the four groups sitting at the
   p = 0.048 floor. Expensive; options are 100 placebos for the final run only, or more
   placebos for the four groups only.

**Strengthens the paper**

6. **Sector removal with closeness held fixed** as a formal test (the unfinished D4),
   replacing the descriptive §4.5 comparison.
7. **Robustness to the near-miss controls:** drop Metals & Mining and Software and
   confirm §4.2.
8. **Mechanism for §4.6:** a direct measure of small-cap density and single-driver
   strength per group (e.g. count of eligible names with high loading; first-PC share of
   the eligible pool), tested against tracking across all 32 groups.
9. **Re-run §5.1 (market-wide version) and §5.4** on 32 groups, with dispersion on the
   CRSP target universe.
10. **Basket size:** where the theme ranking turns negative between 30 and the full
    pool.
11. **Literature positioning** and a decision on what from the July draft survives (the
    factor-ownership, momentum and coherence results were built on free data).

**Housekeeping**

12. ~~**Re-track `period_scores.parquet`.**~~ Done (9 Dec) as an eligible-only copy,
    `period_scores_eligible.parquet` (exact, zstd; 14–30 MB per run); the full file stays
    git-ignored. Every diagnostic uses eligible rows only (`HANDOFF.md` §5, step 4).

**Later**

13. **ETF-side survivorship correction.**
14. **EDGAR filing dates** for the full universe.
15. **Dimson lead-lag correction** on the daily measurement layer.
