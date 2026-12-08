# -------------------- D8. Do poorly fitting ETFs add noise to a theme? --------------------
# A group's target is the equal-weight blend of its ETFs. If one fund is a poor
# representative of the theme, it pulls the blend away from what the other funds agree
# on. This cell asks four questions, using only saved artifacts (engine untouched):
#
#  1. WHICH FUNDS FIT THEIR GROUP BADLY? peer_fit = correlation of each fund's FF6
#     residual with the average of the OTHER funds in its group, measured over the 252
#     trading days BEFORE each rebalance date (ex ante: usable as a filter).
#  2. IS BAD FIT PERSISTENT? Does a fund's peer fit before a date predict its fit after?
#  3. WOULD DROPPING THE WORST FUND HELP? For groups with 3+ funds, drop the fund with
#     the lowest ex-ante peer fit and recompute (a) agreement among the remaining funds
#     and (b) the basket's tracking against the pruned blend. Exact: basket-vs-fund
#     correlations come from D6, fund covariances from the same forward window.
#     EVALUATION ONLY -- the basket was still built from all funds. The real test
#     re-fingerprints without the dropped fund (an engine run).
#  4. ACROSS GROUPS: does a group's agreement predict its tracking and ranking?
#
# Needs D6 output (outputs/d6_per_etf_<run>.csv). Writes outputs/d8_etf_fit_<run>.csv.
import os, sys
import numpy as np, pandas as pd
from scipy import stats

ROOT = globals().get("ROOT", os.getcwd())
DATA_DIR = globals().get("DATA_DIR", os.path.join(ROOT, "data"))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from src.walkforward_v3 import fit_factor_residualizer

D8_RUNS = [r for r in ["crsp", "crsp_survivors"]
           if os.path.exists(os.path.join(ROOT, "outputs", f"d6_per_etf_{r}.csv"))]
OBS_PER_WEEK, MIN_OBS, PRE_DAYS = 5, 30, 252
FF_COLS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]
rng8 = np.random.default_rng(8)

etf_cfg = pd.read_csv(os.path.join(ROOT, "config", "etfs.csv"))
group_etfs = etf_cfg[etf_cfg["type"] == "theme"].groupby("theme")["ticker"].apply(list).to_dict()
construction = pd.read_csv(os.path.join(ROOT, "config", "etf_construction.csv")).set_index("ticker")
etf_daily = pd.read_parquet(os.path.join(DATA_DIR, "etf_returns_daily.parquet"))
ff_daily = pd.read_parquet(os.path.join(DATA_DIR, "ff_factors_daily.parquet"))
days = ff_daily.index.intersection(etf_daily.index)


def residuals(dates, tickers):
    tickers = [t for t in tickers if t in etf_daily.columns]
    return fit_factor_residualizer(etf_daily.loc[dates, tickers], ff_daily.loc[dates, FF_COLS + ["RF"]],
                                   keep_alpha=False, min_obs=MIN_OBS, n_jobs=1)["residuals"]


def loo_fit(res):
    """corr of each fund with the mean of the others"""
    out = {}
    for e in res.columns:
        others = res.drop(columns=e).mean(axis=1)
        out[e] = res[e].corr(others)
    return pd.Series(out)


def agreement(res):
    c = res.corr().to_numpy()
    return np.nan if c.shape[0] < 2 else c[np.triu_indices_from(c, 1)].mean()


def corr_with_blend(rho_b, res, members):
    """corr(basket, equal-weight blend of `members`) from corr(basket, each fund)."""
    S = res[members].cov().to_numpy()
    sd = np.sqrt(np.diag(S))
    w = np.full(len(members), 1 / len(members))
    return float((w * sd * rho_b[members].to_numpy()).sum() / np.sqrt(w @ S @ w))


d8_tables = {}
for run_tag in D8_RUNS:
    d6 = pd.read_csv(os.path.join(ROOT, "outputs", f"d6_per_etf_{run_tag}.csv"), parse_dates=["rebalance_date"])
    rows, cells = [], []
    for (date, horizon), sub in d6.groupby(["rebalance_date", "horizon"]):
        pre = days[days <= date][-PRE_DAYS:]
        post = days[days > date][: horizon * OBS_PER_WEEK]
        if len(post) < horizon * OBS_PER_WEEK or len(pre) < 120:
            continue
        for group, g in sub.groupby("group"):
            etfs = g["etf"].tolist()
            if len(etfs) < 2:
                continue
            r_pre, r_post = residuals(pre, etfs), residuals(post, etfs)
            etfs = [e for e in etfs if e in r_pre.columns and e in r_post.columns]
            if len(etfs) < 2:
                continue
            r_pre, r_post = r_pre[etfs], r_post[etfs]
            fit_pre, fit_post = loo_fit(r_pre), loo_fit(r_post)
            rho_b = g.set_index("etf")["track_etf"]
            for e in etfs:
                rows.append({"rebalance_date": date, "horizon": horizon, "group": group, "etf": e,
                             "n_etfs": len(etfs), "peer_fit_pre": fit_pre[e], "peer_fit_post": fit_post[e],
                             "track_etf": rho_b[e]})
            cell = {"rebalance_date": date, "horizon": horizon, "group": group, "n_etfs": len(etfs),
                    "track_blend": g["track_blend"].iloc[0],
                    "track_blend_check": corr_with_blend(rho_b, r_post, etfs),
                    "ic_blend": g["ic_blend"].iloc[0],
                    "agree_pre": agreement(r_pre), "agree_post": agreement(r_post)}
            if len(etfs) >= 3:
                worst = fit_pre.idxmin()
                keep = [e for e in etfs if e != worst]
                cell.update({"dropped": worst, "dropped_fit_pre": fit_pre[worst],
                             "agree_post_pruned": agreement(r_post[keep]),
                             "track_pruned": corr_with_blend(rho_b, r_post, keep)})
            cells.append(cell)
    per_etf, per_cell = pd.DataFrame(rows), pd.DataFrame(cells)
    per_etf.to_csv(os.path.join(ROOT, "outputs", f"d8_etf_fit_{run_tag}.csv"), index=False)
    d8_tables[run_tag] = (per_etf, per_cell)
    gap = (per_cell["track_blend"] - per_cell["track_blend_check"]).abs().max()
    print("=" * 90)
    print(f"{run_tag}: reconstruction check, max |track_blend - rebuilt| = {gap:.2e} (should be ~0)")
    print("=" * 90)

    for horizon in sorted(per_cell["horizon"].unique()):
        pe = per_etf[per_etf["horizon"] == horizon]
        pc = per_cell[per_cell["horizon"] == horizon].copy()
        pc["is_theme"] = ~pc["group"].str.startswith("INDUSTRY:")
        print(f"\n---- {run_tag}, {horizon}-week forward windows ----")

        # 1. worst-fitting funds, averaged over periods
        fit = (pe.groupby(["group", "etf"])["peer_fit_pre"].mean().rename("peer_fit").reset_index())
        fit["rank_in_group"] = fit.groupby("group")["peer_fit"].rank()
        worst = fit[fit["rank_in_group"] == 1].set_index("etf")
        worst = worst.join(construction[["weighting", "universe"]], how="left")
        worst["group_n"] = fit.groupby("group")["etf"].transform("size").groupby(fit["etf"]).first().reindex(worst.index)
        print("\n1. Worst-fitting fund in each group (mean ex-ante peer fit), lowest first:")
        print(worst.sort_values("peer_fit")[["group", "group_n", "peer_fit", "weighting", "universe"]]
              .round(2).head(16).to_string())

        # 2. persistence of fit
        rho_p = pe.groupby("group").apply(
            lambda x: stats.spearmanr(x["peer_fit_pre"], x["peer_fit_post"])[0] if len(x) > 5 else np.nan)
        print(f"\n2. Persistence: within-group Spearman(fit before, fit after), mean over groups "
              f"{rho_p.mean():+.2f}; positive in {int((rho_p > 0).sum())} of {rho_p.notna().sum()} groups")

        # 3. pruning the worst fund (groups with 3+ funds)
        pr = pc.dropna(subset=["track_pruned"]).copy()
        pr["d_track"] = pr["track_pruned"] - pr["track_blend"]
        pr["d_agree"] = pr["agree_post_pruned"] - pr["agree_post"]
        by_g = pr.groupby("group").agg(is_theme=("is_theme", "first"), d_track=("d_track", "mean"),
                                       d_agree=("d_agree", "mean"), dropped=("dropped", lambda s: s.mode().iat[0]),
                                       share_same=("dropped", lambda s: s.value_counts(normalize=True).iat[0]))
        print(f"\n3. Drop the worst-fitting fund (ex ante), {len(by_g)} groups with 3+ funds:")
        print(by_g.sort_values("d_track", ascending=False).round(3).to_string())
        for lab, s in [("themes", by_g[by_g.is_theme]), ("industries", by_g[~by_g.is_theme])]:
            if len(s):
                print(f"   {lab:10s}: tracking change {s.d_track.mean():+.3f} (up in {int((s.d_track > 0).sum())} of {len(s)}), "
                      f"agreement change {s.d_agree.mean():+.3f}")
        boots = [by_g["d_track"].sample(len(by_g), replace=True, random_state=int(rng8.integers(1e9))).mean()
                 for _ in range(2000)]
        print(f"   all: {by_g.d_track.mean():+.3f}, 95% CI over groups [{np.percentile(boots, 2.5):+.3f}, "
              f"{np.percentile(boots, 97.5):+.3f}]")

        # 4. agreement vs tracking, across groups and within groups over time
        gm = pc.groupby("group").agg(is_theme=("is_theme", "first"), agree=("agree_pre", "mean"),
                                     track=("track_blend", "median"), ic=("ic_blend", "mean"))
        print("\n4. Agreement among a group's funds (ex ante) vs tracking and ranking:")
        for lab, s in [("all 32", gm), ("themes", gm[gm.is_theme]), ("industries", gm[~gm.is_theme])]:
            r1, p1 = stats.spearmanr(s.agree, s.track)
            r2, p2 = stats.spearmanr(s.agree, s.ic)
            print(f"   across {lab:10s}: tracking rho {r1:+.2f} (p {p1:.3f})   rank IC rho {r2:+.2f} (p {p2:.3f})")
        within = pc.groupby("group").apply(
            lambda x: stats.spearmanr(x["agree_pre"], x["track_blend"])[0] if len(x) > 5 else np.nan)
        print(f"   within groups over time (agreement before -> tracking after): mean rho {within.mean():+.2f}, "
              f"positive in {int((within > 0).sum())} of {within.notna().sum()}; "
              f"t across groups {within.mean() / within.std(ddof=1) * np.sqrt(within.notna().sum()):+.2f}")
print("\nREADING IT: (3) is the direct question. If dropping the worst fund raises tracking and")
print("agreement consistently, ETF selection is adding noise and a screen is worth building into")
print("the engine. If not, the theme blends are not being damaged by their weakest member.")
