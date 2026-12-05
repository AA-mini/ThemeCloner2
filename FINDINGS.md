# ThemeCloner: Findings

**Status:** current as of 3 December 2026. All results come from three backtests that
differ only in how the stock universe is built, run on the frozen datasets in
`data/`, quarterly rebalancing, 19 rebalance dates, **14 themes and 7 industry
control groups**. Each configuration is reproducible: repeated runs of the same
configuration produce identical evaluation tables (cell `4c`).

**The industry control group is central to what follows.** Seven groups built from
sector and subsector ETFs (Semiconductors, Homebuilders, Midstream Energy, Biotech,
Insurance, Pharmaceuticals, Travel & Leisure) are run through the identical
pipeline. They are things that *are* sectors, which gives every theme-level result a
benchmark: a number that looks the same for themes and for industries is measuring
the pipeline, not the theme.

| Run | Universe | Purpose |
|---|---|---|
| **A — `yahoo`** | Free ticker lists, fixed membership | Methodological exhibit only. **Not a result.** See §7. |
| **B — `crsp_survivors`** | CRSP, point-in-time, survivors only | Control: isolates survivorship from everything else |
| **C — `crsp`** | CRSP, point-in-time, all securities | **The result universe.** Every claim below is from this run unless stated. |

**Companion documents:** `FINDINGS_filter_tradeoff.md` (why candidate filters are
loose), `data/DATA_README.md`, `CRSP_build.ipynb` (data construction),
`Diagnostics.ipynb` (every test in §4–§6).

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

**Step 3 — fingerprint each theme.** Regress each thematic ETF's residual returns on
the 15 factors; take the top 5 by absolute loading; form a consensus across the
theme's 2–3 ETFs.

**Step 4 — score and select.** Regress each target stock on the same factors, measure
distance to the theme fingerprint in factor space (covariance-weighted, penalized for
disagreement among the theme's ETFs). Stocks clearing the admission filters form the
eligible pool; the closest 30 form the basket.

Factors are re-estimated at every rebalance date. **Factor *k* in one quarter is not
the same object as factor *k* in the next** — order and sign are not fixed. Exported
loadings must be aligned before use as fixed features.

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

### 2.2 ETFs and controls

`config/etfs.csv` lists 81 ETFs; **79 clear the 85% coverage threshold** and enter the
panel:

| Role | ETFs | Groups |
|---|---|---|
| Thematic | 39 | 14 themes, 2–5 ETFs each |
| Industry controls (`INDUSTRY:` prefix) | 19 | 7 groups, scored identically to themes |
| Sector and subsector controls | 14 | 11 GICS Level 1 sectors + regional banks, software, biotech |
| Style factor | 7 | growth, value, quality, GARP, momentum |

Two ETFs are dropped: IRBO is delisted on Yahoo and BUG reaches only 79% coverage, so
Robotics & AI and Cybersecurity each run on 2 ETFs rather than 3. ETFs and factors are
sourced identically across all three runs; only the stock universe differs.

The sector and subsector controls serve two purposes: they are the regressors in the
sector-removal test (§3.2) and, as a group, they define the industry control set
(§4.2). They are never scored as themes — only the 21 `theme`-type groups are.

**Changes from the 11-theme configuration, and why.** The group set went from 11
themes / 52 ETFs to 14 themes + 7 industry controls / 81 ETFs. Two changes are
substantive and should be stated in the paper rather than buried:

- **AI Infrastructure was removed entirely.** Its ETF blend correlated **0.91** with
  the semiconductor industry group on FF6 residuals, it retained only **45%** of its
  tracking after sector removal, and its pre-2018 constituents were not a coherent
  theme — the label post-dates the funds. It was not a theme, it was a semiconductor
  fund with a newer name. IGPT and QTUM were dropped with it, and SOXX moved to the
  `INDUSTRY: Semiconductors` control group where it belongs. Robotics & AI survives
  the same test only marginally (0.51, §4.4), and that is reported rather than
  resolved by deletion.
- **URA moved from Clean Energy to Nuclear Energy.** Uranium is not renewable, and the
  classifiers themselves split it (`AE` covers both, §2.3). Clean Energy keeps the
  broad renewable funds; Nuclear Energy is URA and NLR.

The four new themes are Nuclear Energy, Precious Metals Miners, Global Infrastructure
and Internet & E-commerce. The expanded set was specified before any of its results
were seen, and the new groups were chosen for *structural* reasons — Precious Metals
Miners and Nuclear Energy for small-cap pure-play density, Internet & E-commerce and
Global Infrastructure for factor diversity (§5.5) — not because they were expected to
work. Precious Metals
Miners turning out to be the strongest group in the study (§4.4) was not anticipated.

### 2.3 The ETF universe, and why no classifier can group it

The CRSP file contains every US-listed ETF over the period, including those that
closed. Among funds that existed at the start of the sample and ever reached $50m
(1,509 funds), **273 appear to have closed — 258 liquidated and only 15 merged.**
Thematic funds mostly die outright rather than being absorbed, and every one of them
is invisible to a current-listings pull. This quantifies ETF-side survivorship, which
the stock-side CRSP work does not address.

> **This figure is an upper bound and is not yet publishable.** The scan groups by
> PERMNO, so a ticker that changes registrant is recorded as a closure plus a new
> fund. TAN, SILJ and MJ are flagged closed while still trading. See §7.

**No standard classification scheme can represent a theme.** The CRSP mutual fund
summary carries three independent classifiers — `lipper_class`, `lipper_obj_cd` and
`crsp_obj_cd`. All three fail in both directions.

They merge distinct themes:

| Code | Themes collapsed into it |
|---|---|
| `GTK` Global Science & Technology | Cybersecurity, Fintech, Robotics |
| `ID` Industrials | Defense, US Infrastructure, Agribusiness |
| `BM` Basic Materials | Critical Minerals, Timber |
| `AE` Alternative Energy | Clean Energy, Uranium |

And they split single themes: Agribusiness spans `ID` and `S`; Critical Minerals
spans `BM` and `AE`; Cybersecurity spans `TK` and `GTK`.

The reason is structural rather than a defect of implementation: all three are
sector schemes, and themes cut across sectors — which is the same property §4.2
measures from the return side. This has two consequences. It is direct evidence for
the vendor gap, from the classifiers' own data rather than by assertion. And it
explains why holdings-free thematic work is attempted at all: there is no
off-the-shelf classification to use, so the theme set must be hand-specified, which
is the source of the selection look-ahead recorded in §7.

**Providers disagree about their own themes.** Mean pairwise correlation of
FF6-residual returns among a group's own ETFs — how much of a target there is to hit
before the engine is asked to hit it:

| Group | Agreement | n | | Group | Agreement | n |
|---|---|---|---|---|---|---|
| **Precious Metals Miners** | **0.94** | 5 | | Clean Energy | 0.78 | 3 |
| INDUSTRY: Insurance | 0.93 | 2 | | INDUSTRY: Pharmaceuticals | 0.77 | 3 |
| Cybersecurity | 0.91 | 2 | | Nuclear Energy | 0.69 | 2 |
| Defense | 0.90 | 3 | | Fintech | 0.63 | 3 |
| INDUSTRY: Semiconductors | 0.90 | 4 | | Internet & E-commerce | 0.59 | 3 |
| INDUSTRY: Midstream Energy | 0.89 | 3 | | INDUSTRY: Travel & Leisure | 0.55 | 2 |
| Timber & Forestry | 0.88 | 2 | | US Infrastructure | 0.53 | 2 |
| Global Infrastructure | 0.88 | 4 | | Agribusiness | 0.48 | 3 |
| INDUSTRY: Homebuilders | 0.84 | 3 | | INDUSTRY: Biotech | 0.44 | 2 |
| Water | 0.82 | 3 | | **Critical Minerals** | **0.43** | 2 |
| Robotics & AI | 0.80 | 2 | | | | |

Agreement spans 0.43 to 0.94 and is **not** a function of group type — industries
occupy both ends (Insurance 0.93, Biotech 0.44). Where providers disagree, the ETF
blend corresponds to no coherent target, and §4.3 shows this is measurable in the
results. Note that Precious Metals Miners, the one group the engine replicates well,
is also the group whose five providers agree most closely.

---

## 3. How the claims are measured

All measurements run on the forward window after each rebalance date, using
residuals fitted *inside* that window. This decomposes comovement that has already
occurred; it is not a forecast, so in-window fitting introduces no look-ahead.

**Measurement frequency is daily** while the model remains weekly. The reason is in
§4.3: at weekly frequency the evaluation target is too noisy to resolve the result.

### 3.1 Tracking

```
tracking = corr( mean_i∈basket ε_it , mean_j∈theme ε_jt )
```

### 3.2 Sector share

Both sides are regressed on the sector controls and what remains is correlated:

```
b̃ = b − X(X′X)⁻¹X′b        X = [1, sector ETF residuals]
ẽ = e − X(X′X)⁻¹X′e
tracking_ex_sector = corr(b̃, ẽ)
retention = tracking_ex_sector / tracking
```

`corr_ex_top` removes the single dominant sector (2 parameters, safe at any window);
`corr_ex_sector` removes all 14 (15 parameters, needs a long window — see §7). How
sector-like a thematic ETF is in the first place is the R² of that regression,
reported adjusted:

```
R²_adj = 1 − (1 − R²)(n − 1)/(n − p − 1)
```

Raw R² rises mechanically with regressors; **only adjusted figures are quoted.**

### 3.3 Rank IC

```
exposure_i = corr( ε_it , mean_j∈theme ε_jt )   over the forward window
rank IC    = ρ_Spearman( score_i , exposure_i )
```

### 3.4 The measurement-ceiling correction

`exposure_i` is estimated, not observed, and its sampling error does not vanish. A
rank IC against a noisy target is attenuated toward zero whether or not the model has
skill, so **a low IC is not by itself evidence of no skill.**

Reliability is measured by splitting the forward window in half, computing exposure
in each, correlating across stocks, and scaling to the full window by Spearman-Brown:

```
R = 2 r_half / (1 + r_half)          generally  R_n = n R₁ / (1 + (n−1) R₁)
```

By Spearman's correction for attenuation, `ρ_obs = ρ_true √(R_x R_y)`. The model's
score is computed rather than estimated, so `R_x = 1`:

```
ceiling = √R          ρ_true = ρ_obs / √R
```

**The test this enables:** if `ρ_true` is a real quantity it must be stable when R
changes; if it is an artefact it will move. §4.3 runs that test across six
measurements spanning a fourfold range of R.

---

## 4. Results

### 4.1 Universe construction mattered 13× more than survivorship — ESTABLISHED

Median tracking of the engine's own forward windows (`basket_residual_etf_corr`,
52-week forward, themes only), 21-group configuration:

| | Run A Yahoo | Run B CRSP survivors | Run C CRSP full |
|---|---|---|---|
| Tracking, 14 themes | 0.418 | 0.173 | 0.154 |
| Tracking, 7 industry controls | 0.705 | 0.197 | 0.187 |
| Group-periods with placebo p < 0.10 | 54% | 27% | 29% |

Run A → Run B costs **0.245** of tracking and holds survivorship constant, so that
difference is universe construction alone. Run B → Run C costs a further **0.019**,
which is survivorship. **93% versus 7%.**

The 11-theme runs gave 0.343 → 0.101 → 0.086: a loss of 0.242 then 0.015, or **94%
versus 6%**. The decomposition is therefore stable across two different theme sets,
which is the strongest form the claim takes.

This cuts against the received wisdom. Papers using free data routinely flag
survivorship and rarely audit universe construction. Here the audited risk was
second-order and the unaudited one was decisive.

A second symptom of the same defect: in the contaminated universe the industry
controls track **far** better than the themes (0.705 against 0.418), while in both
clean universes the two are nearly equal (0.187 against 0.154). Free data manufactures
a theme-versus-industry difference that does not exist, and in the wrong direction.

> **Metric note.** This section uses the engine's weekly forward-window tracking.
> §4.2 and §4.4 use `corr_raw` from the daily measurement layer, which is a different
> estimator on different data and gives a different per-group ordering. The two should
> not be compared number for number; each is internally consistent.

### 4.2 Themes retain their content after sector removal; industries do not — ESTABLISHED

This is the central result, and it requires the control group. On the result
universe at 52 weeks:

| | 14 themes | 7 industry controls |
|---|---|---|
| Tracking | 0.133 | 0.137 |
| Tracking after removing the dominant sector | **0.111** | **0.072** |
| **Retention (mean)** | **0.78** | **0.53** |
| Retention (median) | **0.85** | 0.55 |
| Theme is sector (R²_adj) | **0.37** | **0.44** |

Themes and industries track **equally well** — 0.133 against 0.137. The difference
appears only after sector-neutralization: industries lose roughly half their
tracking, themes keep four fifths of it. Pharmaceuticals retains 8%, Midstream 30%,
Biotech 39%, against Internet 93%, Clean Energy 92% and Nuclear 91%.

Without the control group, "73% retention" was a number with nothing to compare it
to. With it, the claim is that thematic ETFs contain non-sector content that
industry portfolios do not — demonstrated on a set of groups processed identically.

Thematic ETFs are nonetheless substantially sector products in absolute terms: a
median adjusted R² of **0.38** pooled against plain sector ETFs, and three groups
above 0.6 (US Infrastructure 0.71, Global Infrastructure 0.63, and among the
controls Semiconductors 0.62 and Pharmaceuticals 0.63).

### 4.3 Stock-level ranking carries no usable signal — ESTABLISHED

The six measurements that establish the method (11-theme Yahoo run, weekly and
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
figure does not move: every value is ≈ **0.05**. That stability is the evidence. The
correction also made a successful out-of-sample prediction — before the daily run, R
at 13 weeks was predicted to rise from 0.161 to roughly 0.49 and corrected IC to hold
at 0.05; observed 0.417 and 0.057.

On the result universe with 21 groups the signal is negative:

| Horizon | Reliability | Ceiling | Rank IC (pool) | Rank IC (basket) | **Corrected IC** |
|---|---|---|---|---|---|
| 13w | 0.331 | 0.575 | −0.034 | +0.064 | **−0.058** |
| 26w | 0.406 | 0.638 | −0.034 | +0.087 | **−0.054** |
| 52w | 0.507 | 0.712 | −0.062 | +0.098 | **−0.087** |

Run B agrees (−0.036, −0.086, −0.108). **There is no usable stock-level ranking.**
Reliability of 0.51 at 52 weeks means the target is adequate, so this is not a
measurement failure.

**The pool/basket divergence is a robust feature, not noise.** Rank IC within the
selected 30 is positive (+0.098) while across the eligible pool it is negative
(−0.062), and this has appeared in every clean-universe run at every horizon. The
scoring is non-monotonic: the top of the ranking carries weak signal, and extending
it across 250–600 candidates inverts the relationship. Consistent with
errors-in-variables — the highest-scoring names are the most extreme beta estimates,
and extreme estimates revert — but distinguishing "the model is wrong" from "the
model's tail is estimation noise" is unresolved (§7).

**Provider agreement predicts ranking, and nothing else does.** The §2.3 agreement
figure — how much a group's own ETFs agree with each other — correlates with median
rank IC at **ρ +0.45 across all 21 groups (p 0.041)** and **+0.55 across the 14 themes
alone (p 0.042)**. It does not predict tracking at all (ρ +0.00). The two lowest-
agreement themes are the two that rank most backwards: Critical Minerals (0.43
agreement, IC −0.094) and Agribusiness (0.48, −0.165). Clean Energy remains the
exception, ranking badly at −0.067 despite 0.78 agreement.

This promotes what was a conjecture to a measured relationship, and it changes the
interpretation of the null. **A substantial part of the ranking failure is not the
engine's: it is that the thing being ranked against is not well defined.** Where the
providers converge on a target, scores line up with it; where they do not, the blend
is a mixture of different ideas and no ranking can match it. The cross-sectional
p-values here are only lightly affected by the overlap problem — the correlation runs
across groups, not periods — but the group-level IC medians are themselves computed
from overlapping windows, so 0.04 should be read as suggestive rather than decisive.

**Industries do not rank better than themes.** A plausible hypothesis — that
well-defined industry membership would be easier to recover — is rejected. Industry
rank IC is scattered across the distribution: Insurance is highest of all groups at
+0.257, while Biotech (−0.220), Midstream (−0.167), Pharmaceuticals (−0.107) and
Travel & Leisure (−0.105) sit in the negative tail. Median IC is marginally *worse*
for industries (−0.105) than themes (−0.075).

### 4.4 One theme works, and it tells you why — ESTABLISHED (single case)

Per group at 52 weeks, result universe, ordered by tracking after sector removal:

| Group | Tracking | Ex-sector | Retention | Is sector | Rank IC | Sector |
|---|---|---|---|---|---|---|
| **Precious Metals Miners** | **0.862** | **0.836** | **0.97** | 0.30 | **+0.195** | XLB |
| INDUSTRY: Insurance | 0.204 | 0.187 | 0.87 | 0.40 | +0.257 | XLF |
| INDUSTRY: Semiconductors | 0.249 | 0.157 | 0.55 | 0.62 | +0.072 | XLK |
| Water | 0.174 | 0.151 | 0.89 | 0.47 | **+0.181** | XLI |
| INDUSTRY: Homebuilders | 0.125 | 0.124 | 0.86 | 0.31 | +0.047 | XLRE |
| Critical Minerals | 0.148 | 0.119 | 0.85 | 0.31 | −0.188 | XLB |
| Nuclear Energy | 0.106 | 0.109 | 0.91 | 0.15 | −0.238 | XLE |
| Internet & E-commerce | 0.068 | 0.075 | 0.93 | 0.48 | −0.046 | XLC |
| Timber & Forestry | 0.084 | 0.070 | 0.85 | 0.24 | −0.014 | XLB |
| Robotics & AI | 0.092 | 0.065 | 0.77 | 0.17 | −0.106 | XLK |
| US Infrastructure | 0.081 | 0.056 | 0.59 | 0.71 | −0.047 | XLI |
| INDUSTRY: Midstream Energy | 0.231 | 0.052 | 0.30 | 0.44 | −0.167 | XLE |
| Fintech | 0.052 | 0.045 | 0.69 | 0.23 | −0.059 | XBI |
| Cybersecurity | 0.111 | 0.044 | 0.39 | 0.39 | **+0.120** | IGV |
| INDUSTRY: Travel & Leisure | 0.042 | 0.023 | 0.68 | 0.19 | −0.105 | XLY |
| Defense | 0.029 | 0.023 | 0.89 | 0.41 | −0.091 | XLI |
| Agribusiness | 0.020 | 0.013 | 0.75 | 0.40 | −0.239 | XLB |
| INDUSTRY: Pharmaceuticals | 0.138 | 0.009 | 0.08 | 0.63 | −0.107 | XLV |
| Global Infrastructure | 0.058 | −0.008 | 0.54 | 0.63 | −0.132 | XLU |
| Clean Energy | −0.020 | −0.037 | 0.92 | 0.24 | −0.247 | XLF |
| INDUSTRY: Biotech | −0.033 | −0.048 | 0.39 | 0.51 | −0.220 | XBI |

**Precious Metals Miners is an extreme outlier at 0.862 tracking — 3.5× the next
group** — with 0.836 surviving sector removal, 97% retention, only 30% sector
content, and a positive rank IC of +0.195. It is the only group on which the engine
does everything it is designed to do.

The explanation is **small-cap pure-play availability**. The $50m–$1bn target
universe contains hundreds of junior gold and silver miners: genuine, numerous,
small-cap representatives of exactly that theme. Where such companies exist in
quantity, returns-based discovery works. Where a theme is structurally large-cap
(Defense is primes, US Infrastructure is large contractors, semiconductor-adjacent
themes are megacaps) there is nothing small to find, and tracking collapses to
0.02–0.09. This was a conjecture in earlier versions of this document; the five-ETF
Precious Metals group added in the expansion is its first clean demonstration.

**Two themes measure as industries.** Robotics & AI correlates 0.51 with the
semiconductor industry group on FF-residualized ETF blends and 0.52 on fingerprint
cosine — two independent measures agreeing — and retains 77% with a −0.106 rank IC.
AI Infrastructure was dropped for the same reason at 0.91 (§2). Of the themes marketed
as artificial-intelligence exposure, neither is separable from semiconductors.

**Water and Cybersecurity are the only other groups positive on ranking** (+0.181 and
+0.120), and Cybersecurity's retention is weak at 0.39, so Water is the one
conventional theme that holds up on both dimensions.

**The placebo test agrees, and only for this group.** Each group-period's basket
tracking is compared against randomly drawn baskets of the same size from the same
eligible pool. Precious Metals Miners has a median placebo p-value of **0.048** and
clears p < 0.10 in **79% of periods**. The next best are Travel & Leisure (0.095, 58%)
and Homebuilders (0.095, 53%); the median group sits at p ≈ 0.29 with under a third of
periods significant, and Agribusiness (0.667) and Defense (0.476) never clear it.
Pooled across all group-periods, only 29% beat their placebos at p < 0.10 on the
result universe against 54% on the contaminated one.

## 5. The regime finding

### 5.1 Tracking rises with cross-sectional dispersion — SUPPORTED

Spearman correlation between median tracking per period and candidate regime
measures (16 periods). **These are the 11-theme runs; this cell has not been re-run
on the 21-group configuration**, so treat the levels as indicative and §5.2, which
has been re-run, as the current evidence:

| Measure | CRSP full | CRSP survivors | Yahoo |
|---|---|---|---|
| **Cross-sectional dispersion** | **+0.74** | **+0.72** | −0.08 |
| Average pairwise correlation | −0.00 | +0.34 | −0.06 |
| Market volatility | +0.21 | +0.51 | +0.15 |
| Market return | −0.33 | −0.36 | −0.13 |

The relationship survives detrending (+0.79) and is not co-trending: dispersion
itself barely trends (ρ +0.27) while tracking does (+0.56). Both show a U-shape —
dispersion 0.051 → 0.045 through 2023–24 → 0.053 by 2025; tracking 0.115 → 0.015–0.03
→ 0.18. **First differences correlate only +0.20 (p 0.48)**, the most conservative
test, which does not confirm. Suggestive with a mechanism, not established.

### 5.2 Dispersion is knowable in advance — SUPPORTED

Dispersion measured on each group's own eligible pool, in the 52 weeks *before* the
rebalance date versus the 52 weeks *after*. 21 groups, 16 periods, 336 group-periods:

| Run | BEFORE pooled | **BEFORE within-group** | AFTER pooled | AFTER within-group |
|---|---|---|---|---|
| CRSP full | +0.10 (p 0.060) | **+0.27** (p 0.000) | +0.13 | +0.32 |
| CRSP survivors | +0.12 (p 0.025) | **+0.33** (p 0.000) | +0.18 | +0.45 |
| Yahoo | −0.27 (p 0.000) | **−0.08** (p 0.149) | −0.20 | +0.10 |

Two independent clean universes agree, and the 21-group figures are slightly stronger
than the 11-theme ones they replace (+0.24/+0.26 previously). Within-group exceeding
pooled means this is a time-series relationship inside each group, not an artefact of
high-dispersion groups happening to be high-tracking groups.

**In usable units** — periods sorted into thirds by prior dispersion, within group:

| Tercile | CRSP full | CRSP survivors | Yahoo |
|---|---|---|---|
| Low | 0.113 | 0.123 | 0.442 |
| Mid | 0.131 | 0.134 | 0.415 |
| High | **0.204** | **0.202** | 0.416 |
| **High − low** | **+0.091** | **+0.080** | **−0.025** |
| Mann-Whitney p (one sided) | 0.000 | 0.000 | 0.785 |

**Tracking nearly doubles**, monotonically, in both clean universes. The share of
group-periods clearing 0.10 rises 46% → 47% → 64%. **16 of 21 groups** show the
effect, against 7 of 11 under the old theme set — the expansion strengthened it.
The largest gaps are Homebuilders +0.310, Global Infrastructure +0.299, Clean Energy
+0.245, Semiconductors +0.236 and Critical Minerals +0.185.

**Important qualification, new with the control group: the regime effect is not
thematic.** Two of the five largest tercile gaps are industry controls, and the
industry group mean gap is comparable to the theme mean. Dispersion-conditionality is
therefore a property of *small-cap return matching in general*, not something specific
to themes. This weakens the "themes work in dispersed regimes" framing and replaces
it with a more defensible one: **any returns-based small-cap replication improves when
cross-sectional dispersion is high, and thematic groups are no exception.** Angle 4 of
the paper should be stated that way.

ρ ≈ 0.30 is ~9% of variance: a conditioning variable, not a trading switch.

**How far the two clean universes agree, group by group.** Rank correlation of each
group's own `rho_before` across runs — the test of whether the per-group ordering is a
property of the data or of the universe:

| Pair | Spearman | Sign agreement |
|---|---|---|
| CRSP full vs CRSP survivors | **+0.61** (p 0.003) | 17 of 21 |
| CRSP full vs Yahoo | +0.42 (p 0.060) | 13 of 21 |
| CRSP survivors vs Yahoo | −0.10 (p 0.681) | — |

The two clean universes agree substantially with each other and neither agrees
consistently with Yahoo: +0.42 and −0.10 straddle zero, which is what noise looks like,
not a weaker version of the same signal. Had the +0.42 been real, the survivors run
would have had to show it too.

### 5.3 Four groups reverse consistently — OPEN

Groups whose tracking falls as prior dispersion rises, in both clean universes:

| Group | ρ_before CRSP | ρ_before survivors | Tercile gap |
|---|---|---|---|
| Cybersecurity | −0.53 | −0.42 | −0.114 |
| Robotics & AI | −0.49 | −0.19 | −0.054 |
| Internet & E-commerce | −0.40 | +0.45 | −0.026 |
| Timber & Forestry | −0.36 | +0.03 | −0.034 |

Cybersecurity and Robotics & AI replicate the sign across both universes and the
tercile test; Internet & E-commerce and Timber & Forestry do not, so only the first
two should be reported. Both are software-heavy growth themes. Untested hypothesis:
for these, dispersion reflects idiosyncratic stock news pulling names apart, whereas
for commodity and infrastructure themes it reflects thematic rotation pulling them
together.

### 5.4 Tracking improves through the sample — OPEN

10 of 11 themes tracked better in the second half of the 11-theme runs. The leaders
were **not** the young themes: Critical Minerals +0.278 and Clean Energy +0.167
improved most, while Robotics (+0.026) and AI Infrastructure (+0.129) improved least.
**Theme maturation is therefore not the driver**, which was the obvious hypothesis
and is rejected. Partially but not wholly explained by §5.1, since the early forward
windows sit in the 2022 drawdown when cross-sectional correlations spiked.
**Not yet recomputed on 21 groups.** Consequence for reporting: a single pooled
tracking figure is misleading — it averages a regime where the engine does nothing
with one where it reaches 0.18.

### 5.5 The groups are not crowded, and the themes are not one trade — ESTABLISHED

A standing objection to any multi-theme result is that thematic funds all load on the
same thing, so 21 groups are not 21 observations. Measured on FF5 + momentum
residuals of each group's equal-weight ETF blend:

- **Mean pairwise correlation across all 21 groups: 0.07.** No pair above 0.70; three
  above 0.50.
- Mean among the 14 themes **0.12**; mean theme-against-industry **0.04**. Themes are
  mildly more related to each other than to the industry controls, which is what a
  valid control group should look like.
- The three pairs above 0.50 are US Infrastructure–Water (0.54),
  **Semiconductors–Robotics & AI (0.51)** and Biotech–Pharmaceuticals (0.51). The
  second is the §4.4 finding appearing independently; the first and third are
  acknowledged near-duplicates.
- Fingerprint overlap in the engine's own 15-factor PCA space agrees: **9 of 210 pairs
  above median cosine 0.40**, led by Biotech–Pharmaceuticals 0.68, US
  Infrastructure–Water 0.61 and Robotics & AI–Semiconductors 0.52.

**Factor diversity.** Market beta spans 0.71 (Pharmaceuticals) to 1.35
(Semiconductors). FF5+momentum R² spans 0.21 (Precious Metals Miners) to 0.90 (US
Infrastructure) — the one group the engine replicates well is also the one least
explained by standard factors, which is consistent. SMB ranges −0.03 to +0.98 and HML
−0.79 to +0.63, so the set is not uniformly growth: Insurance, Travel & Leisure,
Midstream and Defense are value-tilted, and Biotech, Internet and Precious Metals are
the opposite.

---

## 6. What the contaminated universe did — a methodological result

Run A is **not a result** and none of its numbers should be published as findings.
It is evidence about free data, and in that role it is one of the paper's stronger
contributions.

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

**Run A reproduces none of the structure both clean universes agree on:**

| Structure | Run C | Run B | Run A |
|---|---|---|---|
| Corrected rank IC sign (13/26/52w) | − − − | − − − | **+ + +** |
| Prior dispersion predicts tracking (within-group) | +0.27 | +0.33 | **−0.08** |
| High-minus-low tercile gap | +0.091 | +0.080 | **−0.025** |
| Industry controls track like themes | 0.187 / 0.154 | 0.197 / 0.173 | **0.705 / 0.418** |
| Per-group ordering agrees with Run C | — | +0.61 | +0.42, but −0.10 vs Run B |
| Tracking vs dispersion (contemporaneous)¹ | +0.74 | +0.72 | −0.08 |
| Tracking improves through sample¹ | 10 of 11 | yes | mixed |

¹ 11-theme runs; these two cells have not been re-run on the 21-group configuration.

The first row is the cleanest comparison, because all three runs carry the same 21
groups and the same measurement: corrected rank IC is **+0.096 / +0.087 / +0.091** on
Yahoo against **−0.058 / −0.054 / −0.087** on CRSP full and **−0.036 / −0.086 /
−0.108** on CRSP survivors. The free-data universe does not merely overstate the
signal, it **reverses its sign**. Note also that Yahoo's measured reliability is the
*highest* of the three (0.445 / 0.549 / 0.652), so the correction cannot be blamed:
the contaminated target is easier to measure and measures the wrong thing.

**The first five rows are strict like-for-like comparisons** — same 21 groups, same
measurement, same code path in all three runs. The last two are carried over from the
11-theme runs and are indicative. On three of the five current rows Run A does not
merely fail to reproduce the result, it **produces the opposite sign**:
corrected rank IC, the within-group dispersion relationship, and the tercile gap. On
the fourth it invents a difference that is not there, and on the fifth its per-group
ordering agrees with neither clean run consistently.

The within-group dispersion figure is the sharpest of these. In the clean universes
tracking rises with prior dispersion inside each group (+0.27, +0.33, both p < 0.001).
In the contaminated universe the same measurement on the same groups gives **−0.08
(p 0.149)** — no relationship, leaning negative. Tracking by tercile is 0.442 / 0.415 /
0.416: high, flat, and if anything slightly *worse* in the most dispersed third.

**The contaminated universe produced tracking that was high (0.42 for themes, 0.71 for
industries), stable, and completely unresponsive to market conditions** — 0.442, 0.415
and 0.416 across terciles of a variable that moves tracking by a factor of two in both
clean universes. A real signal varies with its environment. This is a diagnostic other researchers can apply: if your
result does not move with the regime, suspect your universe before believing your
model.

---

## 7. Limitations

**Overlapping windows.** The rolling window is 208 weeks stepped quarterly, so
consecutive training windows share ~94% of their data and 52-week forward windows
overlap by 75%. **Effective sample size is 3–4, not 19.** Every p-value in this
document is overstated. No block-bootstrap or other overlap-robust test has yet been
run; §4 and §5 rest on replication across universes, horizons and theme sets rather
than on significance.

**Multiple testing.** 21 groups × several metrics. One or two groups at p ≈ 0.05 are
expected by chance. No FDR correction applied. This matters most for §4.4, where
Precious Metals Miners is presented as a single case: its placebo p-values are strong
enough (median 0.048 over 19 periods, 79% of periods below 0.10) that selection alone
is an implausible explanation, but the claim rests on one group.

**Group selection look-ahead.** The 14 themes were chosen in 2026 knowing which
mattered, and §2.3 shows no external classifier could have chosen them instead. The
7 industry controls were chosen by the authors too, and a reader can reasonably ask
whether a different seven would have narrowed the retention gap in §4.2. The controls
were specified before their results were seen, and their factor profiles (§5.5) span
the same range as the themes, but they are not an exhaustive or randomly drawn set.

**ETF-side survivorship.** The ETF set contains only survivors, and thematic ETFs
typically launch after a theme has already run. This is measured (§2.3) but not
corrected — the backtests still use surviving ETFs only. **CRSP fixes survivorship on
the stock side; the ETF side is quantified but open.**

> **Known defect in the §2.3 closure count.** The 273-of-1,509 closure figure is
> inflated. The scan groups by PERMNO, and a ticker that changes registrant gets a new
> PERMNO span, so the end of the old span is read as a closure. TAN (Claymore →
> Invesco, 2018), SILJ and MJ are each flagged closed while still trading, and HACK
> and IPAY (ETF Managers → Amplify, 2024) have the same structure. The fix is to group
> by ticker and treat a gap followed by a new span as continuation. The direction of
> the error is known — 273 is an upper bound — but the corrected figure is not yet
> computed, so the number should not be published as it stands.

**Per-group estimates are unreliable.** Under Run A, Defense moved from −0.01
(weekly) to +0.17 (daily) and Fintech from +0.11 to −0.06 — same stocks, same
periods. The engine's weekly tracking metric and the daily measurement layer also
rank groups differently (§4.1 metric note). Only signs that replicate across
universes *and* measurements should be reported.

**Microstructure noise in daily returns.** Thinly traded small caps have stale prices
and bid-ask bounce, both biasing daily correlations with an ETF downward. The daily
results are therefore conservative. A Dimson lead-lag correction has not been applied.

**Dispersion is measured on the wrong universe.** §5 computes cross-sectional
dispersion on the Yahoo large-cap panel as a market-wide proxy, not on the CRSP
target universe where selection actually happens. The effect should be re-measured
where it is claimed to operate.

**Membership staleness.** Up to one quarter, by construction.

**Return floor.** Delisting total losses floored at −99% (1 observation).

**ADR exclusion** narrows the universe relative to a Yahoo-style pull; defensible but
a deviation worth stating.

**Factor identity across periods.** Not comparable quarter to quarter (§1).

**Degrees of freedom.** `corr_ex_sector` fits 15 parameters, so it is undefined at 13
weeks and inflated at 26 under weekly measurement. This is one reason the measurement
layer moved to daily data, where 65+ observations make it well behaved throughout.
The reported sector-removal results use `corr_ex_top`, a single control, which is
safe at every window.

---

## 8. Status of every claim

| Claim | Status | Evidence |
|---|---|---|
| Universe construction cost ~13× more than survivorship | Established | §4.1 — 0.245 vs 0.019 on 21 groups; 0.242 vs 0.015 on 11 |
| Free data reverses the sign of three independent results | Established | §6 — rank IC, within-group dispersion and tercile gap all flip, same 21 groups |
| The two clean universes agree group by group; Yahoo does not | Established | §5.2 — ρ +0.61 between them, +0.42 and −0.10 against Yahoo |
| Free data manufactures a theme-vs-industry gap | Established | §4.1 — 0.705/0.418 on Yahoo, 0.187/0.154 on both clean runs |
| **Themes retain their content after sector removal; industries do not** | **Established** | **§4.2 — retention 0.78 vs 0.53, equal raw tracking** |
| Thematic ETFs are ~38% sector by construction | Established | §4.2 — R²_adj 0.37 themes, 0.44 industries |
| US Infrastructure is effectively an industrials fund | Established | §4.2 — R²_adj 0.71 |
| No standard classifier can represent a theme | Established | §2.3 — 3 classifiers, merge and split in both directions |
| Stock-level ranking carries no usable signal | Established | §4.3 — reliability 0.51, corrected IC negative in both clean runs |
| The null is not a measurement artefact | Established | §4.3 — 6 measurements, R from 0.16 to 0.66, corrected IC flat at 0.05 |
| Industries do not rank better than themes | Established | §4.3 — median IC −0.105 vs −0.075; hypothesis rejected |
| The group set is not a single crowded trade | Established | §5.5 — mean pairwise residual corr 0.07, 9 of 210 fingerprint pairs > 0.40 |
| Robotics & AI is not separable from semiconductors | Established | §4.4 — 0.51 blend corr and 0.52 fingerprint cosine, two independent measures |
| Precious Metals Miners is a genuine exception | Established | §4.4 — tracking 0.87, retention 0.97, IC +0.195, placebo p 0.048 in 79% of periods |
| Prior dispersion predicts tracking | Supported | §5.2 — within-group +0.27/+0.33, 16 of 21 groups |
| Tracking nearly doubles in the most dispersed third | Supported | §5.2 — +0.091/+0.080, monotonic |
| **Regime conditionality is not thematic** | **Supported** | **§5.2 — two of the five largest gaps are industry controls** |
| Tracking rises with cross-sectional dispersion | Supported | §5.1 — ρ +0.74/+0.72, first differences do not confirm, not re-run on 21 groups |
| Water is the one conventional theme positive on both dimensions | Supported | §4.4 — retention 0.89, IC +0.181 |
| Cybersecurity/Robotics reverse on dispersion | Open | §5.3 — replicates across 2 universes, no mechanism tested |
| Tracking improves through the sample | Open | §5.4 — maturation rejected; not re-run on 21 groups |
| Errors-in-variables explains the negative pool IC | Open | §4.3 — divergence is robust, cause untested |
| Thematic ETFs mostly liquidate rather than merge | Open | §2.3 — 258 of 273, but the closure count is inflated (§7) |
| Small-cap pure-play availability drives theme success | Conjecture | §4.4 — one clean case; needs independent composition data |
| Provider agreement predicts ranking quality | Supported | §4.3 — ρ +0.45 all groups, +0.55 themes only; does not predict tracking |

---

## 9. Outstanding work

**Blocking for submission**

1. **Overlap-robust significance.** Block bootstrap over non-overlapping periods plus
   FDR across the 21 groups, conditioned on regime rather than pooled across it. This
   is the one methodological gap a referee will find on page one. It bears hardest on
   §4.2, the central result, which is currently a comparison of two means with an
   effective N of 3–4 per side.
2. **Fix the ETF closure count** (§7) — group by ticker, treat a PERMNO gap followed by
   a new span as continuation, and recompute the 273 figure before it is published.

**Strengthens the paper**

3. **Dispersion on the CRSP target universe** rather than the Yahoo large-cap proxy.
4. **Re-run §5.1 and §5.4** on the 21-group configuration; both currently carry
   11-theme numbers.
5. **Errors-in-variables test** for the pool-versus-basket IC divergence. The cleanest
   version: split the beta estimate in half, rank on one half and evaluate on the
   other, and see whether the negative pool IC survives.
6. **Basket size.** Ranking is negative across the pool and positive within the top
   30; locating where the sign flips bears on whether 30 is the right construction and
   is a direct test of the errors-in-variables story.
7. **Theme composition data** to test the small-cap availability conjecture properly —
   the one thing that would turn §4.4 from a single case into a mechanism.

**Later**

8. **ETF-side survivorship correction.** Requires identifying what the closed funds
   were, which no classifier supplies (§2.3) and fund names do not reliably carry.
9. **EDGAR filing dates** extended to the full universe.
10. **Dimson lead-lag correction** on the daily measurement layer.
