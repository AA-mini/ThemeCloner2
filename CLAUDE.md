# ThemeCloner2 — instructions for Claude Code

Read this file, then `HANDOFF.md` (current state and next steps), then `FINDINGS.md`
(every result, with evidence). `README.md` and `IMPLEMENTATION_NOTES.md` describe an
older V2 stage and are out of date.

## What the project is

A holdings-free thematic equity engine. Thematic ETFs are defined by their **return
series, never their holdings**. Each quarter the engine residualises returns on FF5 +
momentum, extracts 15 latent factors (RP-PCA, which reduces to PCA on residuals) from
a ≥$1bn covariance universe, fingerprints each group from its ETFs' factor loadings,
and selects the 30 closest US small caps ($50m–$1bn) as a basket. 32 groups: 14 themes
+ 18 industry controls (`INDUSTRY:` prefix). The 11 GICS sector SPDRs are yardsticks
only. We are **categorising already-defined thematic ETFs, not defining themes.**

## Rules from the user — follow without being reminded

1. **Never paste, print or ask for tokens or credentials.** Git uses the user's own
   local credentials. (A token was exposed once and had to be revoked.)
2. **CRSP data is licensed and the repo is PUBLIC.** Never commit `data/crsp*` or any
   file holding stock-level CRSP rows (returns, prices, PERMNO panels, period scores
   with per-stock values beyond what is already tracked). Group-level result tables
   are fine. Run `git status` and check every staged file before committing.
3. **Keep the engine clean, and keep bolt-on tests separate from it.**
   - Engine = `src/walkforward_v3.py`, `src/matching_v3.py`, `src/evaluation_v3.py`
     and the main notebook `ThemeCloner_V2_WalkForward_revised.ipynb`.
   - Diagnostics are D-cells in `Diagnostics.ipynb`. They read saved artifacts in
     `outputs/` and data in `data/`; they never modify the engine. Drafts not yet in the
     notebook live in `dev/`.
   - Any engine change goes behind a switch in cell `1a` (or `MatchingConfig`), marked
     `# [HAS SWITCH]`, with a default that reproduces current results exactly.
4. **Do not turn this into a taxonomy project.** No hand re-classification of funds or
   stocks. Any screen must be a rule on data, with its threshold fixed before results
   are seen, and recorded as such.
5. **Yahoo data is not publishable.** Run A (`yahoo`) is a methodological exhibit only.
6. **`N_PLACEBOS = 20`.** A run at 100 took hours. Ask before raising it.
7. **Full engine runs take ~35 minutes each.** Don't start one without asking. Give the
   user the exact switch settings, or run it in the background only when told to.
8. **Don't push without asking.** The user reviews and pushes.

## How the user likes to work

- Plain language. Brief when asked to be brief. No recaps of what was done.
- Exact file names, paths and commands; step-by-step instructions.
- The user's shell is **Windows PowerShell in the Anaconda base env**
  (`(base) PS C:\Users\aamin\ThemeCloner2>`). Give PowerShell syntax, not cmd.
- Check every number against a saved output before stating it. If something said
  earlier was wrong, say so directly and correct it.
- Explain what a test is for and why it matters, not just its result.

## Repo map

| Path | What |
|---|---|
| `ThemeCloner_V2_WalkForward_revised.ipynb` | Main engine notebook. Cell `1a` holds every switch. `4b2` exports artifacts, `4d0` measurement setup, `4d` Test 1 (rank IC + reliability), `4e` Test 2 (sector removal). |
| `Diagnostics.ipynb` | D0 setup (loads `runs` dict from artifacts), D1–D3 regime/crowding, D5–D7 ETF construction test, D8 ill-fitting funds, D9 theme volatility. |
| `CRSP_build.ipynb` | Builds CRSP panels and point-in-time membership; C10–C11 industry-control screen. |
| `dev/` | Diagnostic drafts not yet in `Diagnostics.ipynb` (currently the D4 draft), and one-off scripts (`oneoff_*.py`). |
| `src/` | Engine modules (`*_v3.py` are current; others are V1/V2, reused for data pull, residualisation, RP-PCA). |
| `config/etfs.csv` | 106 ETFs: `theme` type rows define the 32 groups; `sector` = 11 GICS yardsticks; `factor` = style ETFs. |
| `config/etf_construction.csv` | Weighting and index universe for the 88 scored ETFs, with source/basis. |
| `outputs/artifacts/<RUN_TAG>/` | Per-run engine artifacts (evaluation, baskets, manifest, `period_scores_eligible.parquet`; the full `period_scores.parquet` is git-ignored). |
| `outputs/test1_*_daily_<RUN_TAG>.csv`, `test2_*` | Measurement-layer results per run. |
| `outputs/d*_*.csv` | Diagnostic outputs. |
| `data/` | Frozen panels. `data/crsp*` are local only (licensed). |

## The three universes (cell 1a)

| Run | `UNIVERSE_SOURCE` | `CRSP_SURVIVORS_ONLY` | `RUN_TAG` | Role |
|---|---|---|---|---|
| A | `"yahoo"` | `False` | `yahoo` | exhibit only |
| B | `"crsp"` | `True` | `crsp_survivors` | control for survivorship |
| C | `"crsp"` | `False` | `crsp` | **result universe** |

`RUN_TAG` decides where outputs go, so a variant run (e.g. a new switch value)
**overwrites** the base run's outputs unless the tag changes. Before any variant run,
add a `RUN_LABEL` switch appended to `RUN_TAG` (default `""`).

## Measurement conventions

- Model weekly; measurement daily (`MEASURE_FREQ = "daily"`, from `DAILY_START
  2021-01-01`). Horizons 13 / 26 / 52 weeks; 13-week windows don't overlap, 52-week
  ones overlap 75% (~4 independent years).
- Residuals for measurement are fitted inside each forward window
  (`fit_factor_residualizer(..., keep_alpha=False, min_obs=30)`).
- Group-level inference: permutation of group labels, Freedman–Lane for covariates,
  cluster bootstrap over groups. Within-group statistics treat groups as the units.
- Factor *k* in one quarter is not factor *k* in the next; never treat loadings as
  stable features without alignment.

## Technical notes

- Notebook edits: keep `outputs: []`, `execution_count`, unique cell `id`; validate with
  `nbformat.validate` after editing JSON.
- Module names can't start with digits.
- `outputs/artifacts/*/period_scores.parquet` is git-ignored because Yahoo's exceeded
  100 MB. `period_scores_eligible.parquet` (eligible rows, exact, zstd) is tracked
  instead, and Diagnostics D0 falls back to it when the full file is missing.
