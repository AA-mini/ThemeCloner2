# ThemeCloner: Findings

**Status:** current as of 29 November 2026. All numbers below come from the frozen
dataset in `data/`, quarterly rebalancing, 19 rebalance dates (Dec 2021 – Jun 2026),
11 themes. Results are reproducible: two independent runs of the same configuration
produce an identical evaluation table (cell `4c`).

**Companion documents:** `FINDINGS_filter_tradeoff.md` (why candidate filters are set
loose), `IMPLEMENTATION_NOTES.md`, `data/DATA_README.md`.

---

## 1. What the engine does

The engine is holdings-free: a theme is defined by the returns of the thematic ETFs
that track it, never by their published constituents. The claim under test is that
stocks belonging to a theme can be identified from return comovement alone.

**Universe.** 1,832 US-listed stocks above $1bn form the covariance universe used to
estimate factors. 2,092 smaller US-listed stocks form the target universe that gets
scored. 50 ETFs: 29 thematic ETFs spanning 11 themes (2–3 each), 14 sector and
subsector controls (all 11 GICS Level 1 sectors plus regional banks, software and
biotech), and 7 style-factor ETFs. All returns are weekly log returns, Friday close.

**Step 1 — residualize.** For each stock *i* in a trailing 208-week window, regress
excess returns on the Fama-French five factors plus momentum:

```
r_it − rf_t = α_i + Σ_k β_ik f_kt + ε_it
```

The residual `ε_it` is what the rest of the pipeline uses. Comovement in `ε` cannot
be explained by market, size, value, profitability, investment or momentum.

**Step 2 — extract latent factors.** Apply RP-PCA to the standardized residual panel
of the covariance universe, retaining K = 15 factors. Because residuals have mean
approximately zero, the risk-premium weight γ is immaterial and this reduces to PCA.
This yields a factor return series `F_t` (15 × T) and loadings `Λ` (1,832 × 15).
Factors are re-estimated at every rebalance date, so factor *k* in one quarter is not
the same object as factor *k* in the next — sign and order are not fixed.

**Step 3 — fingerprint each theme.** Regress each thematic ETF's residual returns on
the 15 factors and take the top 5 by absolute loading. A theme's fingerprint is the
consensus across its 2–3 ETFs.

**Step 4 — score and select.** Regress each target stock's residual returns on the
same factors, then measure distance to the theme fingerprint in factor space
(Mahalanobis-weighted by the factor covariance, with a penalty for disagreement
across the theme's ETFs). Stocks passing the admission filters form the eligible
pool (250–600 names per theme); the 30 closest form the basket.

Everything above uses only data available at the rebalance date.

---

## 2. How the three claims are measured

All three measurements run on the forward window after each rebalance date, using
residuals fitted inside that window. This is a decomposition of comovement that has
already occurred, not a forecast, so in-window fitting introduces no look-ahead.

### 2.1 Tracking — does the basket move like the theme?

Equal-weight the basket's residual returns and correlate with the equal-weight blend
of the theme's ETF residuals:

```
tracking = corr( mean_i∈basket ε_it , mean_j∈theme ε_jt )
```

### 2.2 Sector share — is that tracking just sector exposure?

Regress both sides on the sector control ETFs and correlate what is left:

```
b̃_t = b_t − X_t (X_t′X_t)⁻¹ X_t′ b_t          X = [1, sector ETF residuals]
ẽ_t = e_t − X_t (X_t′X_t)⁻¹ X_t′ e_t
tracking_ex_sector = corr( b̃ , ẽ )
retention = tracking_ex_sector / tracking
```

Two versions are reported: `corr_ex_top` removes the single sector most correlated
with the theme (2 parameters, safe at any window length), and `corr_ex_sector`
removes all 14 controls (15 parameters, needs a long window — see §5).

How sector-like a thematic ETF is in the first place is the R² of that second
regression, reported adjusted for the number of regressors:

```
R²_adj = 1 − (1 − R²)(n − 1)/(n − p − 1)
```

Raw R² rises mechanically with more regressors, so only the adjusted figure is
quoted below.

### 2.3 Rank IC — is the ordering within a basket any good?

Spearman correlation between the model's score and each stock's realized forward
exposure to the theme:

```
exposure_i = corr( ε_it , mean_j∈theme ε_jt )     over the forward window
rank IC    = ρ_Spearman( score_i , exposure_i )
```

---

## 3. The measurement-ceiling correction

This is the methodological core of the paper and it is what makes the ranking result
interpretable rather than merely disappointing.

`exposure_i` is not observed — it is estimated from a finite forward window, and its
sampling error does not vanish. A rank IC computed against a noisy target is
attenuated toward zero whether or not the model has skill, so a low IC is not by
itself evidence of no skill.

**Measuring the noise.** Split the forward window in half, compute exposure
separately in each half, and correlate the two across stocks. That split-half
agreement `r_half` is scaled to the full window by the Spearman-Brown formula:

```
R = 2 r_half / (1 + r_half)
```

More generally, lengthening a measurement by a factor *n* gives
`R_n = n R₁ / (1 + (n−1) R₁)`, which is why both longer windows and higher-frequency
data raise R.

**The ceiling.** By Spearman's correction for attenuation, an observed correlation
relates to the true one as `ρ_obs = ρ_true √(R_x R_y)`. The model's score is
computed, not estimated, so `R_x = 1`, giving:

```
ρ_obs = ρ_true √R        ceiling = √R        ρ_true = ρ_obs / √R
```

`ceiling` is the highest rank IC a *perfect* model could score against this target.
`ρ_true` — reported as `corrected_ic` — is the model's skill net of measurement noise.

**The test this makes possible.** If `corrected_ic` is a real quantity, it must be
stable when R changes. If it is an artifact, it will move. Section 4.3 runs that test.

---

## 4. Results

### 4.1 Tracking is real (established)

Median basket-vs-ETF correlation across themes and periods is **0.34** at a 52-week
forward window, ranging from 0.58 (Water) to 0.08 (Clean Energy). The engine
recovers theme-level exposure from returns alone.

### 4.2 About 70% of that tracking is genuinely thematic (established)

| Measure | Weekly | Daily |
|---|---|---|
| Tracking | 0.358 | 0.343 |
| After removing the dominant sector | 0.259 | 0.218 |
| **Retention** | **0.72** | **0.70** |
| Thematic ETF explained by sectors (R²_adj) | — | **0.35** |

Per theme at 52 weeks, daily measurement:

| Theme | Tracking | Ex-sector | Retention | Theme is sector | Sector |
|---|---|---|---|---|---|
| Water | 0.582 | 0.484 | 0.83 | 0.48 | XLI |
| Critical Minerals | 0.464 | 0.370 | 0.81 | 0.29 | XLB |
| Robotics & AI | 0.354 | 0.353 | 0.99 | 0.17 | XLK |
| AI Infrastructure | 0.457 | 0.308 | 0.75 | 0.53 | XLK |
| Agribusiness | 0.337 | 0.257 | 0.62 | 0.39 | XLB |
| US Infrastructure | 0.452 | 0.254 | 0.61 | **0.71** | XLI |
| Timber & Forestry | 0.351 | 0.223 | 0.65 | 0.23 | XLB |
| Cybersecurity | 0.225 | 0.162 | 0.54 | 0.38 | IGV |
| Defense | 0.247 | 0.114 | 0.43 | 0.38 | XLI |
| Fintech | 0.128 | 0.095 | 0.74 | 0.23 | XBI |
| Clean Energy | 0.083 | 0.086 | 0.86 | 0.25 | XLF |

Two readings matter. First, the engine finds more than sector: 70% of tracking
survives sector-neutralization. Second, thematic ETFs are themselves substantially
sector products — a third of a typical one is explained by plain sector ETFs, and US
Infrastructure at 0.71 is an industrials fund with a different label. That second
point is the vendor-gap argument and does not depend on the engine working at all.

**Caveat on an earlier version of this result.** Run with only three sector controls
(XLF, XLK, XLE) retention was 0.96 — but the missing sectors were precisely the ones
most themes live in. Themes whose true sector *was* controlled averaged 0.78
retention; themes whose sector was absent averaged 0.94. The full 14-control result
above supersedes it.

### 4.3 Stock-level ranking carries a signal of 0.05 (established, and negative)

| Frequency | Horizon | Obs | Reliability R | Ceiling √R | Rank IC | **Corrected IC** |
|---|---|---|---|---|---|---|
| Weekly | 13w | 13 | 0.161 | 0.402 | 0.022 | **0.054** |
| Weekly | 26w | 26 | 0.220 | 0.469 | 0.028 | **0.060** |
| Weekly | 52w | 52 | 0.301 | 0.549 | 0.030 | **0.055** |
| Daily | 13w | 65 | 0.417 | 0.645 | 0.037 | **0.057** |
| Daily | 26w | 130 | 0.508 | 0.712 | 0.035 | **0.049** |
| Daily | 52w | 260 | 0.655 | 0.810 | 0.039 | **0.048** |

This is the central result. Reliability varies fourfold across these six
measurements — from 0.16 to 0.66 — and raw rank IC varies with it, rising from 0.022
to 0.039 roughly as √R predicts. The corrected figure does not move: every one of
the six lands at approximately **0.05**.

That stability is the evidence. Had 0.05 been an artifact of how exposure was
measured, changing the frequency, the window length and the number of observations
would have moved it. It did not. The model's true ranking skill is therefore about
0.05 — real, but an order of magnitude below what would support an investment
claim — and the earlier possibility that the ranking test was simply too noisy to
resolve anything is now closed.

The correction also made a successful out-of-sample prediction: before the daily run,
R at 13 weeks was predicted to rise from 0.16 to roughly 0.49 and corrected IC to
stay at 0.05. Observed: R = 0.417, corrected IC = 0.057.

### 4.4 What does not replicate (per-theme ranking)

Per-theme rank IC is not stable across measurement frequency and should not be
reported without this caveat. Defense moved from −0.01 (weekly) to +0.17 (daily);
Fintech from +0.11 to −0.06. Same stocks, same periods — the sign flip is sampling
noise, not a finding. With 19 rebalance dates drawn from 208-week windows stepped
quarterly, consecutive training windows share about 94% of their data, so the
effective number of independent observations is nearer 3–4 than 19.

Only the extremes survive both runs:

- **Water**: +0.22 weekly, +0.29 daily; roughly 0.34 corrected either way. The only
  theme strong on both tracking and ranking.
- **Critical Minerals (−0.23), Clean Energy (−0.18), Agribusiness (−0.14)**:
  consistently negative, meaning the model orders these themes backwards.

Critical Minerals and Agribusiness are also the two themes whose own ETFs agree least
with each other (mean pairwise residual correlation 0.34 and 0.52, against 0.92 for
Cybersecurity). Where the providers disagree about what a theme is, the ETF blend
corresponds to no coherent target. Clean Energy does not fit that explanation (0.77
agreement) and is unexplained.

No per-theme significance test has been run. These are replication judgments, not
p-values.

---

## 5. Known limitations

**Survivorship bias.** Ticker lists are current-listing snapshots from Yahoo, so
companies that delisted, merged or failed between 2018 and 2026 are absent. CRSP via
WRDS is required for final tables; the daily CRSP file has been requested.

**Overlapping periods.** As above, effective N is 3–4, not 19. Any pooled p-value
that treats periods as independent overstates significance. Placebos preserve the
time structure but do not fix the degrees-of-freedom problem.

**Multiple testing.** 11 themes × several metrics. One theme at p ≈ 0.05 is expected
by chance.

**Degrees of freedom in the full sector decomposition.** `corr_ex_sector` fits 15
parameters. At weekly frequency it is undefined at 13 weeks and inflated at 26; at
daily frequency (65+ observations) it is well-behaved at every horizon. This is one
of the reasons the measurement layer moved to daily data.

**Microstructure noise in daily returns.** Thinly traded small caps have stale prices
and bid-ask bounce, both of which bias daily correlations with an ETF downward. The
daily results are therefore conservative. A Dimson-style lead-lag correction has not
been applied.

**Theme selection look-ahead.** The 11 themes were chosen in 2026 knowing which
themes mattered, and the ETF set contains only survivors — thematic ETFs that closed
are absent, and thematic ETFs typically launch after a theme has already run.

**Factor identity across periods.** Factors are re-estimated each quarter; `factor_3`
is not the same object from one quarter to the next. The exported loadings must be
aligned before being used as fixed features over time.

---

## 6. Status of each claim

| Claim | Status | Evidence |
|---|---|---|
| Returns alone recover theme-level exposure | Established | §4.1, tracking 0.34 median |
| ~70% of tracking is thematic, not sector | Established | §4.2, retention 0.70–0.72 across both frequencies |
| Thematic ETFs are ~1/3 sector by construction | Established | §4.2, R²_adj 0.35; US Infrastructure 0.71 |
| Stock-level ranking skill ≈ 0.05 | Established | §4.3, six measurements, R from 0.16 to 0.66 |
| Ranking is too weak to support an alpha claim | Established | §4.3 |
| Water is distinct on both dimensions | Supported, not established | §4.4, replicates across frequency; no significance test |
| Three themes rank backwards | Supported, not established | §4.4, replicates across frequency |
| Low ETF agreement explains backwards ranking | Conjecture | §4.4, fits 2 of 3 cases |
| Results hold on survivorship-free data | Untested | §5, pending CRSP |
