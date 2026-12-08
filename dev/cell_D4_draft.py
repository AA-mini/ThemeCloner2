# -------------------- D4 (DRAFT, PARKED). Is the theme-vs-industry gap real? --------------------
# STATUS 8 Dec 2026: written for the 21-group set (7 controls, exact enumeration of C(21,7)).
# Needs updating for 32 groups (Monte Carlo permutation) and a closeness covariate before use.
# Paper robustness item, parked with the paper. Never pasted into Diagnostics.ipynb.
# FINDINGS section 4.2 compares 14 themes with 7 industry control groups on how much
# tracking survives removal of each group's dominant sector. This cell tests that
# comparison properly. It reads only the committed test2 CSVs; the engine is untouched.
#
# THREE WAYS TO MEASURE "HOW MUCH SURVIVES" -- they do not behave the same:
#   corr_raw      tracking before sector removal (should NOT differ; it is the baseline)
#   loss          corr_raw - corr_ex_top: how much tracking the sector takes away.
#                 A within-group difference, defined for every group-period. PRIMARY.
#   corr_ex_top   tracking left after removal (a level)
#   retention_top corr_ex_top / corr_raw, the ratio section 4.2 originally reported.
#                 Undefined (NaN) whenever either correlation is <= 0, which drops ~1/3
#                 of group-periods, and unstable when corr_raw is near zero. SHOWN FOR
#                 COMPARISON ONLY.
#
# PRIMARY TEST -- exact permutation on group labels.
#   If "theme" vs "industry" made no difference, any 7 of the 21 groups could equally
#   have been the industry controls. Every possible choice is enumerated and the gap
#   recomputed. The p-value is the share of relabellings that produce a gap at least
#   as large as the real one.
#   - exact at any sample size; no normality assumption;
#   - each group keeps its own full time series, so serial correlation, overlapping
#     windows and market regimes are held fixed rather than modelled.
#   Limit: it says whether the label matters IN THESE YEARS, not in other regimes.
#
# SECONDARY -- two-level block bootstrap (groups, then 4-quarter period blocks).
#   Asks the harder question: would the gap hold if both the groups AND the years
#   were redrawn? With ~4 independent years this is expected to be wide.
#
# Also: where the uncertainty comes from (groups vs time), a power estimate for
# adding control groups, and BH-FDR across the 21 per-group tests.
import os
import itertools
import numpy as np
import pandas as pd

RUNS     = ["crsp", "crsp_survivors", "yahoo"]
HORIZONS = [13, 26, 52]
STATS    = [("corr_raw", +1), ("loss", -1), ("corr_ex_top", +1), ("retention_top", +1)]
# sign: +1 = themes expected HIGHER than industries, -1 = themes expected LOWER
B_BOOT, BLOCK_L, MAX_EXACT = 2000, 4, 300_000
rng = np.random.default_rng(7)


def _load(tag):
    path = os.path.join(ROOT, "outputs", f"test2_sector_decomposition_daily_{tag}.csv")
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path)
    d["loss"] = d["corr_raw"] - d["corr_ex_top"]
    return d


def _matrix(d, hz, stat):
    m = d[d["horizon"] == hz].pivot_table(index="theme", columns="rebalance_date", values=stat)
    return m.values, np.asarray(m.index.str.startswith("INDUSTRY:")), list(m.index)


def _label_masks(n, k):
    """every way to mark k of n groups as 'industry' (random sample if too many)"""
    from math import comb
    if comb(n, k) <= MAX_EXACT:
        idx = np.array(list(itertools.combinations(range(n), k)))
    else:
        idx = np.array([rng.choice(n, k, replace=False) for _ in range(MAX_EXACT)])
    mask = np.zeros((len(idx), n), bool)
    mask[np.arange(len(idx))[:, None], idx] = True
    return mask


def _perm(v, is_ind, sign, masks):
    """exact permutation p for mean gap and median gap (themes minus industries)"""
    V = np.broadcast_to(v, masks.shape)
    null_mean = np.nanmean(np.where(~masks, V, np.nan), 1) - np.nanmean(np.where(masks, V, np.nan), 1)
    null_med  = np.nanmedian(np.where(~masks, V, np.nan), 1) - np.nanmedian(np.where(masks, V, np.nan), 1)
    g_mean = np.nanmean(v[~is_ind]) - np.nanmean(v[is_ind])
    g_med  = np.nanmedian(v[~is_ind]) - np.nanmedian(v[is_ind])
    p_mean = np.mean(null_mean * sign >= g_mean * sign - 1e-12)
    p_med  = np.mean(null_med * sign >= g_med * sign - 1e-12)
    return g_mean, p_mean, g_med, p_med


def _blocks(nP):
    nb = int(np.ceil(nP / BLOCK_L))
    s = rng.integers(0, nP, nb)
    return ((s[:, None] + np.arange(BLOCK_L)) % nP).ravel()[:nP]


def _boot(M, is_ind, mode="both"):
    T, I = np.where(~is_ind)[0], np.where(is_ind)[0]
    nP, out = M.shape[1], []
    with np.errstate(invalid="ignore"):
        for _ in range(B_BOOT):
            ti = rng.choice(T, len(T)) if mode != "periods" else T
            ii = rng.choice(I, len(I)) if mode != "periods" else I
            c  = _blocks(nP) if mode != "groups" else np.arange(nP)
            out.append(np.nanmean(np.nanmean(M[np.ix_(ti, c)], 1))
                       - np.nanmean(np.nanmean(M[np.ix_(ii, c)], 1)))
    out = np.array(out)
    return out[np.isfinite(out)]


import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------------- D4.1 exact permutation test ----------------
print("=" * 84)
print("D4.1  EXACT PERMUTATION TEST -- themes minus industries, per group averages")
print("=" * 84)
rows = []
for tag in RUNS:
    d = _load(tag)
    if d is None:
        print(f"({tag}: csv not found)"); continue
    for hz in HORIZONS:
        for stat, sign in STATS:
            M, is_ind, _ = _matrix(d, hz, stat)
            v = np.nanmean(M, 1)
            masks = _label_masks(len(v), int(is_ind.sum()))
            gm, pm, gd, pd_ = _perm(v, is_ind, sign, masks)
            rows.append(dict(run=tag, horizon=hz, stat=stat,
                             themes=np.nanmean(v[~is_ind]), industry=np.nanmean(v[is_ind]),
                             gap_mean=gm, p_mean=pm, gap_median=gd, p_median=pd_,
                             n_perms=len(masks)))
perm = pd.DataFrame(rows)
for tag in perm["run"].unique():
    print(f"\n----- {tag} -----   ({perm.loc[perm.run == tag, 'n_perms'].iloc[0]:,} relabellings)")
    print(f"{'hz':>4} {'statistic':14s} {'themes':>8s} {'industry':>9s} {'gap':>8s} {'p':>7s}"
          f"   {'median gap':>10s} {'p':>7s}")
    for _, r in perm[perm.run == tag].iterrows():
        print(f"{r.horizon:>4} {r.stat:14s} {r.themes:+8.3f} {r.industry:+9.3f} {r.gap_mean:+8.3f} "
              f"{r.p_mean:7.3f}   {r.gap_median:+10.3f} {r.p_median:7.3f}")
perm.to_csv(os.path.join(ROOT, "outputs", "d4_permutation.csv"), index=False)

# ---------------- D4.2 bootstrap + where the uncertainty comes from ----------------
print("\n\n" + "=" * 84)
print("D4.2  DOES IT GENERALISE ACROSS YEARS? block bootstrap, 52w")
print("      width of the 95% interval when resampling groups only / years only / both")
print("=" * 84)
print(f"{'run':15s} {'stat':14s} {'gap':>7s} {'95% CI (both)':>20s}   "
      f"{'width: groups':>13s} {'years':>6s} {'both':>6s}")
for tag in ["crsp", "crsp_survivors"]:
    d = _load(tag)
    if d is None:
        continue
    for stat in ["loss", "retention_top"]:
        M, is_ind, _ = _matrix(d, 52, stat)
        v = np.nanmean(M, 1)
        g = np.nanmean(v[~is_ind]) - np.nanmean(v[is_ind])
        w = {}
        for mode in ["groups", "periods", "both"]:
            b = _boot(M, is_ind, mode)
            lo, hi = np.percentile(b, [2.5, 97.5])
            w[mode] = (lo, hi)
        lo, hi = w["both"]
        print(f"{tag:15s} {stat:14s} {g:+7.3f}  [{lo:+.3f}, {hi:+.3f}]   "
              f"{w['groups'][1]-w['groups'][0]:13.3f} {w['periods'][1]-w['periods'][0]:6.3f} "
              f"{hi-lo:6.3f}")
print("\nIf 'groups' is much wider than 'years', more days or more months of data cannot")
print("narrow the interval much. Only more groups can.")

# ---------------- D4.3 power for adding control groups ----------------
print("\n\n" + "=" * 84)
print("D4.3  PLANNING: chance of detecting a 'loss' gap of the observed size, crsp 52w")
print("      (assumes the observed gap is the true one -- a planning figure, not evidence)")
print("=" * 84)
d = _load("crsp")
M, is_ind, _ = _matrix(d, 52, "loss")
v = np.nanmean(M, 1)
th, iv = v[~is_ind], v[is_ind]
print(f"observed gap {th.mean()-iv.mean():+.3f}   group SD: themes {th.std(ddof=1):.3f}, "
      f"industries {iv.std(ddof=1):.3f}")
for n_ind in [7, 10, 15, 20, 30]:
    R, P, hits = 1000, 500, 0
    for _ in range(R):
        a, b = rng.choice(th, len(th)), rng.choice(iv, n_ind)
        pool = np.r_[a, b]
        obs = a.mean() - b.mean()
        sh = np.array([rng.permutation(pool) for _ in range(P)])
        null = sh[:, :len(a)].mean(1) - sh[:, len(a):].mean(1)
        hits += np.mean(null <= obs) < 0.05
    print(f"  {n_ind:>3} industry control groups -> detected {hits/R:.0%} of the time")

# ---------------- D4.4 per-group BH-FDR ----------------
print("\n\n" + "=" * 84)
print("D4.4  WHICH GROUPS KEEP TRACKING AFTER SECTOR REMOVAL? per group, BH-FDR, 52w")
print("      H0: mean corr_ex_top <= 0. Block bootstrap over each group's own periods.")
print("=" * 84)


def _bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    adj = np.empty(n)
    adj[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.clip(adj, 0, 1)


for tag in RUNS:
    d = _load(tag)
    if d is None:
        continue
    M, is_ind, names = _matrix(d, 52, "corr_ex_top")
    recs = []
    for k, nm in enumerate(names):
        x = M[k]
        bs = np.array([np.nanmean(x[_blocks(len(x))]) for _ in range(B_BOOT)])
        recs.append(dict(group=nm, kind="industry" if is_ind[k] else "theme",
                         mean=np.nanmean(x), p_raw=np.mean(bs <= 0)))
    t = pd.DataFrame(recs)
    t["p_fdr"] = _bh(t["p_raw"])
    t = t.sort_values("p_raw")
    surv = t[t.p_fdr < 0.05]
    print(f"\n----- {tag} -----  survive FDR: {len(surv)} of {len(t)}  "
          f"(themes {int((surv.kind == 'theme').sum())} of {int((t.kind == 'theme').sum())}, "
          f"industries {int((surv.kind == 'industry').sum())} of {int((t.kind == 'industry').sum())})")
    print(t.round(3).to_string(index=False))
    t.to_csv(os.path.join(ROOT, "outputs", f"d4_group_fdr_{tag}.csv"), index=False)
