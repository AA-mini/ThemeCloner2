# -------------------- D9. Does theme volatility tell us WHEN tracking works? --------------------
# D1-D2 used cross-sectional dispersion of the eligible pool. This cell uses the theme
# itself: the volatility of the group's ETF blend AFTER removing FF5 + momentum, i.e.
# how much the theme-specific component is moving. Candes et al. (FAJ 2025) define a
# theme as a transient correlation among residual returns; when that component is
# loud, a returns-based basket should find it more easily.
#
# Per (group, rebalance date):
#   theme_vol_pre13   residual vol of the blend over the 63 trading days BEFORE the date
#   theme_vol_pre52   ... over the 252 days before (the theme's recent norm)
#   pickup            theme_vol_pre13 / theme_vol_pre52 -- "vol is picking up"
#   resid_share_pre13 share of the blend's variance NOT explained by FF6, 63 days before
#   mkt_vol_pre13     market volatility over the same 63 days (to separate theme from market)
#   theme_vol_post    residual vol inside the forward window (descriptive, not usable ex ante)
#   pure_vol_pre13    as theme_vol_pre13, but after ALSO removing the 11 sector ETFs and the
#                     industry groups (for an industry: the other 17) -- the part of the theme
#                     that is neither style, sector nor industry (links angle 3 to angle 4)
#   distinct_pre52    share of the blend's FF6-residual variance NOT explained by sectors and
#                     industries over the 252 days before: how distinct the theme is right now
# Outcome: forward tracking corr_raw from Test 2 (13w windows do not overlap; 52w do).
#
# Statistics are WITHIN group over time (each group is its own control), then averaged
# across the 32 groups; the t-stat treats groups as the independent units.
# Reads saved artifacts only. Writes outputs/d9_theme_vol.csv.
import os, sys
import numpy as np, pandas as pd
from scipy import stats

ROOT = globals().get("ROOT", os.getcwd())
DATA_DIR = globals().get("DATA_DIR", os.path.join(ROOT, "data"))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from src.walkforward_v3 import fit_factor_residualizer

D9_RUNS = [r for r in ["crsp", "crsp_survivors", "yahoo"]
           if os.path.exists(os.path.join(ROOT, "outputs", f"test2_sector_decomposition_daily_{r}.csv"))]
FF_COLS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]
OBS_PER_WEEK, MIN_OBS = 5, 30

etf_cfg = pd.read_csv(os.path.join(ROOT, "config", "etfs.csv"))
group_etfs = etf_cfg[etf_cfg["type"] == "theme"].groupby("theme")["ticker"].apply(list).to_dict()
etf_daily = pd.read_parquet(os.path.join(DATA_DIR, "etf_returns_daily.parquet"))
ff_daily = pd.read_parquet(os.path.join(DATA_DIR, "ff_factors_daily.parquet"))
days = ff_daily.index.intersection(etf_daily.index)


def blend_resid(dates, tickers):
    tickers = [t for t in tickers if t in etf_daily.columns and etf_daily.loc[dates, t].notna().mean() > 0.85]
    if not tickers:
        return None, None
    res = fit_factor_residualizer(etf_daily.loc[dates, tickers], ff_daily.loc[dates, FF_COLS + ["RF"]],
                                  keep_alpha=False, min_obs=MIN_OBS, n_jobs=1)["residuals"]
    raw = etf_daily.loc[dates, tickers].sub(ff_daily.loc[dates, "RF"], axis=0)
    return res.mean(axis=1), raw.mean(axis=1)


t2_dates = sorted(pd.read_csv(os.path.join(ROOT, "outputs", f"test2_sector_decomposition_daily_{D9_RUNS[0]}.csv"),
                              parse_dates=["rebalance_date"])["rebalance_date"].unique())
sector_etfs = etf_cfg.loc[etf_cfg["type"] == "sector", "ticker"].tolist()
all_needed = sorted({t for v in group_etfs.values() for t in v} | set(sector_etfs))


def pure_component(pre, group):
    """FF6 residual of the group blend, then residual on sectors + industry blends (fit on `pre`)."""
    ok = [t for t in all_needed if t in etf_daily.columns and etf_daily.loc[pre, t].notna().mean() > 0.85]
    res = fit_factor_residualizer(etf_daily.loc[pre, ok], ff_daily.loc[pre, FF_COLS + ["RF"]],
                                  keep_alpha=False, min_obs=MIN_OBS, n_jobs=1)["residuals"]
    blends = {g: res[[t for t in v if t in res.columns]].mean(axis=1)
              for g, v in group_etfs.items() if any(t in res.columns for t in v)}
    y = blends[group]
    X = pd.concat([res[[s for s in sector_etfs if s in res.columns]]] +
                  [blends[g].rename(g) for g in blends if g.startswith("INDUSTRY:") and g != group], axis=1)
    d = pd.concat([y.rename("y"), X], axis=1).dropna()
    A = np.column_stack([np.ones(len(d)), d.drop(columns="y").to_numpy()])
    u = d["y"].to_numpy() - A @ np.linalg.lstsq(A, d["y"].to_numpy(), rcond=None)[0]
    return pd.Series(u, index=d.index), d["y"]


rows = []
for date in t2_dates:
    pre = days[days <= date][-252:]
    if len(pre) < 200:
        continue
    for group, tickers in group_etfs.items():
        r_pre, raw_pre = blend_resid(pre, tickers)
        if r_pre is None:
            continue
        row = {"rebalance_date": pd.Timestamp(date), "group": group,
               "theme_vol_pre13": r_pre.iloc[-63:].std() * np.sqrt(252),
               "theme_vol_pre52": r_pre.std() * np.sqrt(252),
               "resid_share_pre13": r_pre.iloc[-63:].var() / raw_pre.iloc[-63:].var(),
               "mkt_vol_pre13": ff_daily.loc[pre[-63:], "Mkt-RF"].std() * np.sqrt(252)}
        row["pickup"] = row["theme_vol_pre13"] / row["theme_vol_pre52"]
        u, y_ff = pure_component(pre, group)
        row["pure_vol_pre13"] = u.iloc[-63:].std() * np.sqrt(252)
        row["distinct_pre52"] = u.var() / y_ff.var()
        for h in (13, 52):
            post = days[days > date][: h * OBS_PER_WEEK]
            if len(post) == h * OBS_PER_WEEK:
                r_post, _ = blend_resid(post, tickers)
                row[f"theme_vol_post{h}"] = r_post.std() * np.sqrt(252)
        rows.append(row)
vol = pd.DataFrame(rows)
vol.to_csv(os.path.join(ROOT, "outputs", "d9_theme_vol.csv"), index=False)


def within(df, x, y, control=None):
    """per-group Spearman (partial on `control` if given); returns Series by group"""
    out = {}
    for g, s in df.groupby("group"):
        s = s.dropna(subset=[x, y] + ([control] if control else []))
        if len(s) < 8:
            continue
        rx, ry = s[x].rank(), s[y].rank()
        if control:
            rc = np.column_stack([np.ones(len(s)), s[control].rank()])
            rx = rx - rc @ np.linalg.lstsq(rc, rx, rcond=None)[0]
            ry = ry - rc @ np.linalg.lstsq(rc, ry, rcond=None)[0]
        out[g] = np.corrcoef(rx, ry)[0, 1]
    return pd.Series(out)


def summarise(r):
    t = r.mean() / r.std(ddof=1) * np.sqrt(len(r))
    return f"{r.mean():+.2f}  ({int((r > 0).sum()):2d}/{len(r)} positive, t {t:+.1f})"


print("Persistence: does theme vol before the date predict theme vol after it?")
print(f"   within-group rho, 13w: {summarise(within(vol, 'theme_vol_pre13', 'theme_vol_post13'))}")
print(f"   market vol vs theme vol (both before): {summarise(within(vol, 'mkt_vol_pre13', 'theme_vol_pre13'))}")
dist = vol.groupby("group")["distinct_pre52"].agg(["mean", "std", "min", "max"])
dist["is_theme"] = ~dist.index.str.startswith("INDUSTRY:")
print("\nDistinctness from sectors + industries (1 - R2, trailing 252d), how much it moves over time:")
print(dist.sort_values("mean").round(2).to_string())
print(f"   mean level: themes {dist[dist.is_theme]['mean'].mean():.2f}, industries {dist[~dist.is_theme]['mean'].mean():.2f}; "
      f"mean within-group SD: themes {dist[dist.is_theme]['std'].mean():.2f}, industries {dist[~dist.is_theme]['std'].mean():.2f}")

for run_tag in D9_RUNS:
    t2 = pd.read_csv(os.path.join(ROOT, "outputs", f"test2_sector_decomposition_daily_{run_tag}.csv"),
                     parse_dates=["rebalance_date"])
    for h in (13, 52):
        d = (t2[t2["horizon"] == h].rename(columns={"theme": "group"})
             .merge(vol, on=["rebalance_date", "group"]))
        d["is_theme"] = ~d["group"].str.startswith("INDUSTRY:")
        print("\n" + "=" * 90)
        print(f"{run_tag}, {h}-week forward tracking: {d['group'].nunique()} groups, "
              f"{d['rebalance_date'].nunique()} dates")
        print("=" * 90)
        print("within-group Spearman with forward tracking, mean over groups:")
        for x, lab in [("theme_vol_pre13", "theme vol, 63d before (ex ante)"),
                       ("theme_vol_pre52", "theme vol, 252d before (ex ante)"),
                       ("pickup", "vol pickup 63d/252d (ex ante)"),
                       ("resid_share_pre13", "theme share of variance (ex ante)"),
                       ("pure_vol_pre13", "pure theme vol ex sector+industry (ex ante)"),
                       ("distinct_pre52", "distinctness from sector+industry (ex ante)"),
                       ("mkt_vol_pre13", "market vol, 63d before (ex ante)"),
                       (f"theme_vol_post{h}", "theme vol in the window (descriptive)")]:
            print(f"   {lab:40s} {summarise(within(d, x, 'corr_raw'))}")
        print(f"   {'theme vol before | market vol held fixed':40s} "
              f"{summarise(within(d, 'theme_vol_pre13', 'corr_raw', control='mkt_vol_pre13'))}")
        r_th = within(d, "theme_vol_pre13", "corr_raw")
        is_t = ~r_th.index.str.startswith("INDUSTRY:")
        print(f"   themes {r_th[is_t].mean():+.2f} ({int((r_th[is_t] > 0).sum())}/{is_t.sum()}), "
              f"industries {r_th[~is_t].mean():+.2f} ({int((r_th[~is_t] > 0).sum())}/{(~is_t).sum()})")
        d["tercile"] = d.groupby("group")["theme_vol_pre13"].transform(
            lambda s: pd.qcut(s.rank(method="first"), 3, labels=["low", "mid", "high"]))
        t = d.groupby("tercile", observed=True)["corr_raw"].agg(["mean", "median", lambda s: (s > 0.1).mean()])
        t.columns = ["mean", "median", "share>0.1"]
        print("   tracking by tercile of ex-ante theme vol (within group):")
        print("   " + t.round(3).to_string().replace("\n", "\n   "))
        per_g = d.pivot_table(index="group", columns="tercile", values="corr_raw", aggfunc="mean", observed=True)
        gap = per_g["high"] - per_g["low"]
        print(f"   high - low {t.loc['high', 'mean'] - t.loc['low', 'mean']:+.3f}; "
              f"positive in {int((gap > 0).sum())} of {gap.notna().sum()} groups")
print("\nREADING IT: an ex-ante measure that is positive in most groups, in both CRSP runs, and")
print("survives holding market vol fixed is a usable timing signal. The descriptive line shows how")
print("much of that is available in principle (vol in the window itself).")
