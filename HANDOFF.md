# HANDOFF — 8 December 2026

Moving from the claude.ai chat to Claude Code. This file is the state of the project,
the new direction, and the next steps. `CLAUDE.md` holds the working rules;
`FINDINGS.md` holds every result with its evidence.

---

## 1. Where things stand

- **Engine and data are settled.** CRSP point-in-time universe (Run C) is the result
  universe; Run B (survivors) and Run A (Yahoo) are controls. 32 groups (14 themes, 18
  industry controls chosen by a fixed rule, C10–C11). 11 GICS sectors as yardsticks.
  All three runs are committed (`167fe7e`, `cece2a9`, `8e3f9fc`); D5–D7 in `c352127`.
- **The paper is parked**, not abandoned. It would be built on angles 1 and 2 below;
  `FINDINGS.md` §9 lists what it still needs. Target journals were FAJ / JPM / JFDS.
  The July draft (`ThemeCloner_Draft.docx`, in the claude.ai project) is obsolete: its
  claims (factor ownership, Water > Financials, momentum battery, 0.78–0.95 tracking)
  were built on free Yahoo data.
- **Work now moves to angles 3 and 4**, which the user finds more interesting. The user
  will add findings from other papers in this space at the start of the next session.

## 2. The four angles

| # | Angle | Status | Where |
|---|---|---|---|
| 1 | How the stock universe is built decides results; survivorship barely matters | Established; paper spine | FINDINGS §4.1, §6 |
| 2 | Holdings-free replication works better for industries than themes (tracking; ranking across the pool, not inside the basket); ETF construction doesn't explain it; Precious Metals is the exception | Supported; paper core | §4.2–§4.4, §4.6 |
| 3 | How much of a theme is its sector/industry | Descriptive so far; **new focus** | §4.5, §4.7, §5.6 |
| 4 | Regime: when replication works | Supported (dispersion); **new focus** | §5.1–§5.3, §5.6 |

What angles 3 and 4 have shown so far:

- Themes lose less tracking than industries when their sector is removed (0.022 vs
  0.068, p 0.002) but keep no more afterwards (0.124 vs 0.143, p 0.60). Most of the loss
  is closeness to the yardstick (ρ +0.66).
- Themes are about as distinct from the sector-and-industry map as industries are from
  each other (median 49% vs 41% of residual variance explained). Some themes are
  relabelled industries: Cybersecurity ≈ Software, Critical Minerals ≈ Metals & Mining,
  Robotics & AI ≈ Semiconductors.
- Tracking rises about half in the most dispersed third of periods (pool dispersion
  measured beforehand, within-group ρ +0.24 / +0.26), for industries as much as themes.
- Theme volatility (new, D9): strong in the same window, weak beforehand; the part of
  a theme that helps tracking is its industry-like part (§5.6, and section 4 here).

## 3. The research question for the new phase

Candès, Hastie, Hogan, Kahn, Luo & Spector (FAJ 2025, "Thematic Investing: A
Risk-Based Perspective") define a theme as a significant *transient* correlation among
residual returns and test it on given baskets. We discover members from ETF returns.
Combining angles 3 and 4:

> **When is a theme a separate, trackable thing — and can a returns-based engine find
> it in those periods and not otherwise?**

Two properties, both measurable from returns: how **distinct** the theme is from sectors
and industries (angle 3), and how **active** its residual component is (angle 4). The
engine currently ignores both: fingerprints use a 208-week window regardless of whether
the theme was quiet or loud, and the target blend is whatever the ETFs hold, including
their industry part.

## 4. What we found on 8 December (D8, D9 — in `Diagnostics.ipynb`, results in FINDINGS §4.7, §5.6)

**D8 — ill-fitting funds (user's point 2).** Some funds fit their group badly, measured
ex ante: PBJ in Agribusiness (peer fit 0.22–0.25; a food & beverage fund), IBUY in
Internet (0.51–0.53), ARKF in Fintech (0.56, active), CGW in Water and ICLN in Clean
Energy (~0.70). Dropping the worst fund raises the group's agreement (+0.11 for themes;
+0.38 for Agribusiness) but the *existing* baskets don't track the pruned blend better
(−0.005 to −0.007) — evaluation only, since the baskets were selected using all funds.
Group agreement predicts tracking and ranking across groups (ρ +0.40 to +0.50) but is
not a timing signal within groups (−0.04 to −0.08). **The engine already has the
screen** — `MIN_ETF_AGREEMENT` in cell 1a / `MatchingConfig.min_etf_agreement`, set to
0.0 (off), suggested value 0.4, never run. Matching uses the 75th-percentile distance
across funds, so a dissenting fund can veto good candidates: selection may suffer more
than the evaluation shows.

**D9 — theme volatility (user's point 3).** We had previously tested dispersion across
the small-cap pool (D1–D2), not the theme's own volatility.
- *Same window:* loud theme → higher tracking (ρ +0.19 at 13w, +0.31 at 52w) and more
  reliable stock-level exposure estimates (ρ +0.31, 31 of 32 groups; reliability
  (split-half, scaled to the full window) 0.30 → 0.41 calm to loud). The user's intuition is right: calm windows
  give noisy estimates.
- *Beforehand:* weak. Theme vol over the 63 days before a date predicts next-quarter
  tracking at +0.09 / +0.12 (t 1.7 / 2.7), partly market vol. Theme vol persists only
  +0.28 quarter to quarter — loud spells are shorter than the quarterly cycle.
- *Pure theme:* vol of the component left after sectors and industries predicts less
  (+0.03 / +0.07), and distinctness predicts tracking *negatively* (−0.13 / −0.16):
  themes track better when they move like an industry. Caveat: tracking is measured
  against the full ETF blend, which contains the industry part.

**What this means for the user's vol-qualifier idea.** A quarterly vol gate would buy
little, because quarterly vol barely carries over. Two versions could work and are
testable:
1. **Weight the estimation, don't gate it.** Keep a long window but weight each day by
   how active the theme was (or use only the loud days) when estimating stock-to-theme
   exposure. This uses the loud periods where estimates are reliable without throwing
   away sample size. A hard cut on a short window (e.g. PCs from the last quarter only)
   would be noisy — at 13 weeks reliability is ~0.35 even before any cut.
2. **Decide faster.** Monthly rebalancing (`REBALANCE_FREQ = "M"` exists) with a 21-day
   vol read, so loud spells are caught while they last.

On the PCs specifically: the 15 factors come from 208 weeks of ≥$1bn stocks, so a theme
that is loud for one quarter is diluted and may not be among the 15 at all. Rather than
re-estimating PCs on short windows, test a direct exposure (correlation with the theme's
residual) estimated on activity-weighted days, against the engine's PC-based score.

## 5. Next steps, in order

Each step says whether it is a bolt-on (diagnostic, engine untouched) or an engine
switch (needs a run). Fix thresholds before looking at results.

**A. Housekeeping (first session)**
1. ~~Push the handover commit (FINDINGS, HANDOFF, CLAUDE.md, D8/D9 drafts and outputs).~~
   **Done** (`3c0c460`, pushed).
2. ~~Add D8 and D9 to `Diagnostics.ipynb`; run them; check the numbers match FINDINGS
   §4.7 / §5.6.~~ **Done** (9 Dec). D8 and D9 are cells in `Diagnostics.ipynb`; the
   `dev/` drafts are deleted. Numbers reproduce; D9 now also computes the reliability
   result (+0.31, 31 of 32; terciles 0.30 / 0.33 / 0.41), which previously had no code.
3. ~~Add a `RUN_LABEL` switch to cell 1a.~~ **Done** (9 Dec). Appended to `RUN_TAG`,
   default `""`. Each run's manifest and artifacts folder now keep its full config
   (`0b7df07`), since `outputs/run_config.json` is overwritten by every run.
4. ~~Re-track `period_scores.parquet`.~~ **Done differently** (9 Dec): the full file stays
   git-ignored; an eligible-only copy, `period_scores_eligible.parquet`, is tracked —
   eligible rows only, every column, full float64 precision, zstd level 9. Sizes: crsp
   17.8 MB, crsp_survivors 13.8 MB, yahoo 30.0 MB (full files 93.5 / 71.2 / 135.4 MB).
   Cell 4b2 now writes it on every run; `dev/oneoff_period_scores_eligible.py` created it
   for the three existing runs and checked it reads back identical. Diagnostics D0 loads
   it when the full file is missing; every D-cell (D1, D6) uses eligible rows only, every
   basket name is eligible, and D1 gives an identical table from either file. Both CRSP
   files equal the versions tracked before the size problem (`167fe7e`, `cece2a9`): engine
   outputs keyed by PERMNO, no prices, returns or market caps.

*Note — files without a run tag always hold the LAST run, whatever it was.* Only
`outputs/artifacts/<RUN_TAG>/`, `test1_*_<RUN_TAG>.csv`, `test2_*_<RUN_TAG>.csv` and
`repro_reference_<RUN_TAG>_*.pkl` are per run. Everything else the engine writes is
overwritten by each run: `outputs/run_config.json` (also rewritten whenever cell 1a is
re-run), `outputs/v3_*.csv`, `outputs/fig_v3_chart*.png`, `outputs/semantic_review_*.csv`
and `data/wf_*.parquet`. As of 8 Dec they hold `crsp_agree04`, not Run C (and
`run_config.json` holds the reset cell 1a). Read run settings from
`outputs/artifacts/<RUN_TAG>/run_config.json` or the manifest's `config` key, never from
the untagged files; after a variant run, re-run Run C before using them.

**B. ETF screen — the selection test for point 2 (engine switch, one run)**
5. Run C with `MIN_ETF_AGREEMENT = 0.4`, `RUN_LABEL = "_agree04"`. Compare with Run C on
   tracking, rank IC (pool and basket) and agreement, group by group — especially
   Agribusiness, Internet, Fintech, Water, Clean Energy. Report the audit trail of which
   funds were dropped (`dropped_for_agreement`). 2-fund groups are untouched by design.
   Wait for the papers the user is bringing before choosing other screens.

   **Done** (run `3b5e393`, analysed 8 Dec; report only, FINDINGS not yet updated).
   - *What changed:* 33 of 608 group-quarters, only Agribusiness (19), Fintech (9) and
     Internet & E-commerce (5); baskets changed in exactly those 33. Water and Clean
     Energy never fell below 0.4. Dropped (fund-quarters): PBJ 19, MOO 3, VEGI 2; ARKF 5,
     IPAY 5; IBUY 5, FDN 3, PNQI 1. 10 quarters were left with one fund (Agribusiness 5,
     Internet 4, Fintech 1). The run did not save `dropped_for_agreement`; the list was
     rebuilt with the engine's own `build_theme_reference_sets` from the saved in-sample
     factors and matches both runs' fund counts in all 608 group-quarters.
   - *Result* (30 measurable quarters at 13w, 26 at 52w; paired by quarter, agree04 − C):
     tracking vs the all-fund average falls (13w −0.063, 10 up / 20 down; 52w −0.019);
     vs the trimmed average it does not improve (13w −0.030, median +0.011, 17 / 13; 52w
     −0.002, 13 / 13). Run C's baskets track the all-fund average better than the
     trimmed one; agree04's lean the other way — the target moved, the baskets did not get
     better at hitting it. Within-basket rank IC rises (+0.08 to +0.09, about 2 : 1); pool
     IC barely moves (+0.00 to +0.04). Agribusiness gains slightly against its trimmed
     average (+0.01 / +0.03); Fintech and Internet lose against both. Engine placebo pass
     rate unchanged (17% / 17% at 13w); a pool-draw placebo passes less often. Three
     groups, 30 quarters, mostly Agribusiness: descriptive. Per-ETF tracking for the run
     is in `outputs/d6_per_etf_crsp_agree04.csv`.
   - *Cell 6f's "0% dropped at 0.4"* is measured after the filter, on surviving funds in
     groups that still have 3+ funds (946 = the 271 untrimmed group-quarters). Before the
     filter, 4.3% of 1,045 fund-quarters sit below 0.4. The 19.7% in the `matching_v3.py`
     comment is from the 30 Jul 11-theme run.

**C. Angle 3 — does the engine capture the pure theme? (bolt-on, needs CRSP locally)**
6. D10: tracking against the *pure* component — correlate the basket residual and the
   blend residual after removing FF6 + 11 sectors + industry blends, in each forward
   window. Themes vs industries; compare with `corr_raw`. This is the direct test of
   "non-sector, non-industry content", which §4.5 only approached through single-sector
   removal.
7. D11 (later): holdings check on Precious Metals Miners. The one theme that works
   (§4.6) may partly be finding its funds' own constituents, since index membership and
   ETF flows move those stocks together. Pull SEC N-PORT holdings (quarterly, from 2019)
   for GDX, GDXJ, RING, SIL and SILJ; at each rebalance date, record what share of the
   basket the funds held, drop those names and measure tracking again (placebos as
   usual). If tracking holds, the success is not a rediscovered constituent list. Extend
   to other groups only if it matters here. This is a test, not a reclassification
   (rule 4). Output group-level shares only; the CUSIP-to-PERMNO match uses CRSP and
   stays local.

**D. Angle 4 — regime mechanism and activity-weighted estimation (bolt-ons first, then
engine switch)**

*Note — Dimson correction moves up* (from FINDINGS §9 item 15). If small caps trade
less in stress, the daily correlation bias changes with the regime, so it can feed into
the regime results (D1, D9, and D12–D13 below), not only shrink them as §7 assumes.
Check that those results survive a Dimson correction (one lead and one lag) in the
measurement layer before reading them as evidence.

8. D12: split pool dispersion into theme signal and stock noise. D1 measures the raw
   cross-sectional spread of the pool's returns, which mixes theme signal (helps
   tracking) with stock-specific noise (hurts it); D9 measured only the signal side. For
   each group-date: σ_θ² = variance of the blend's FF6 residual (as in D9); σ_e² = mean
   idiosyncratic variance of pool stocks after removing their exposure to that residual;
   signal-to-noise = σ_θ² / (σ_e²/30). Add common idiosyncratic volatility (Herskovic,
   Kelly, Lustig & Van Nieuwerburgh 2016) as the market-wide noise measure. Tests, fixed
   in advance: (a) within group, does signal-to-noise predict tracking, before and in
   the window; (b) does raw dispersion add anything once it is included; (c) in the
   reversing groups (Cybersecurity, Robotics & AI, Telecom; §5.3), do high-dispersion
   periods show rising σ_e with flat σ_θ?
9. D13: is it better replication or a louder theme? Correlation rises mechanically when
   the theme's variance rises (Forbes & Rigobon 2002), which matters most for D9's
   same-window result. By regime (D1 terciles, D9 theme-vol terciles), report alongside
   `corr_raw`: basket beta to the blend, tracking error, a Forbes–Rigobon-adjusted
   correlation, and a hit rate (on days the theme residual moves more than 2σ, share
   where the basket moves the same way), split into up and down days. If correlation
   rises with regime but beta and hit rate do not, the regime effect is the theme
   getting louder, not the engine replicating better.
10. D14: for each group-date, score the eligible pool three ways from trailing CRSP daily
    data: (i) engine score; (ii) correlation with the theme's residual over the trailing
    252 days; (iii) the same on activity-weighted days (e.g. weights ∝ 21-day theme vol,
    or loudest third of days). Evaluate against forward exposure (rank IC, reliability-
    corrected) and as 30-stock baskets (tracking), split by theme-vol state.
11. If (iii) beats (i) and (ii), build it into the engine behind a switch.
12. Monthly cycle: one Run C with `REBALANCE_FREQ = "M"` and a fast vol read — check
    runtime first.

**E. Literature**
13. Position against the user's papers (Candès et al. FAJ 2025 first). Our contribution
    vs theirs: we discover members from ETF returns; they test given baskets.

**F. Later engine switches (each needs a run with its own `RUN_LABEL`; ask first)**
14. Extra factors in the residualisation: rates (TLT), commodities (gold, oil, copper).
    Not ARKK or other speculative-growth ETFs: they are themselves thematic funds, so
    using them would be circular. A commodity factor is dropped for a group whose blend
    correlates with it above a threshold fixed before the run (so gold stays in Precious
    Metals Miners' theme) — a rule on data, not a hand choice. Question: does the
    Cybersecurity / Robotics & AI reversal (§5.3) disappear? Switch default: off.
    Note: `INCLUDE_COMMODITY` already exists in cell 1a (adds DBC/DBE/DBB/GLD/DBA via
    `get_combined_factors` in `src/residualize.py`). It only acts when the factor data
    is re-pulled (`USE_FROZEN_DATA = False`, which overwrites `data/`), and it applies to
    every group at once, with no rates factor and no per-group drop rule. Extend it
    rather than adding a second switch, and make it work from frozen data.
15. Noise-weighted baskets: inverse-idiosyncratic-variance weights, or a ridge tracking
    regression, in place of equal weights. Should matter most where σ_e is high, so read
    it against D12. Switch default: equal weight.

## 6. Decision log (most recent first)

- 8 Dec: paper parked; focus moves to angles 3 and 4. D8, D9 written and run.
- 6 Dec: FINDINGS rewritten for 32 groups. Three claims withdrawn (themes retain content
  after sector removal; industries don't rank better; free data manufactures the gap).
  Review found the ranking gap sits below the basket, and the basket-selection channel
  for ETF construction is untested.
- D5–D7 construction test: documented labels first, then returns-based exposures
  estimated in each window, because today's composition may not describe a fund across
  the whole window. Construction explains none of the tracking gap and at most ~27% of
  the ranking gap (~6% without the eight funds whose index changed or is unverified).
- Runs A, B, C re-run on 32 groups with 20 placebos (6 Dec).
- Controls expanded from 7 to 18 by a fixed rule; yardsticks = 11 GICS sectors only. Oil &
  Gas E&P dropped as a near-copy of XLE (0.921). ARKG removed; KRE/IGV/XBI became
  controls.
- Block bootstrap replaced by group-label permutation (4 effective years make period
  resampling unreliable). Retention ratio replaced by `loss` (the ratio drops 30% of the
  data). Yahoo `period_scores.parquet` un-tracked (129 MB). `N_PLACEBOS` fixed at 20.

## 7. Things that exist only outside the repo

- claude.ai project "Thematic Engine": July-era HANDOFF/FINDINGS/draft (obsolete), and
  V1-era instructions. Nothing there is needed to continue.
- `ThemeCloner_V3_run_results.zip` (git-ignored) on the user's machine.
- CRSP extract and derived panels: `data/crsp*` on the user's machine only.
- Walk-forward history `data/wf_*.parquet` (per-PERMNO residual returns, betas,
  loadings): local only since `1f9dd4c`. Commits from `3f1d20b` (2 Dec) to `3b5e393`
  still contain them; whether to rewrite history is the user's decision (pending).
