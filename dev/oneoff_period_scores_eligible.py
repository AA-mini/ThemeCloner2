# One-off (9 Dec 2026): create period_scores_eligible.parquet for runs exported before
# cell 4b2 wrote it. Reads each run's local period_scores.parquet (git-ignored), keeps
# the eligible rows with every column at full precision, writes them with the same call
# as cell 4b2, and checks the result reads back identical. Engine untouched.
#
# Run from the repo root:  python dev/oneoff_period_scores_eligible.py
import os
import pandas as pd

ROOT = os.getcwd()
for run_tag in ["crsp", "crsp_survivors", "yahoo"]:
    art = os.path.join(ROOT, "outputs", "artifacts", run_tag)
    full = pd.read_parquet(os.path.join(art, "period_scores.parquet"))
    eligible = full.loc[full["eligible"]]
    out = os.path.join(art, "period_scores_eligible.parquet")
    eligible.to_parquet(out, index=False, compression="zstd", compression_level=9)

    back = pd.read_parquet(out)
    pd.testing.assert_frame_equal(back, eligible.reset_index(drop=True), check_exact=True)
    print(f"{run_tag:15s} {len(full):>9,} rows -> {len(back):>8,} eligible   "
          f"{os.path.getsize(os.path.join(art, 'period_scores.parquet')) / 1e6:6.1f} MB -> "
          f"{os.path.getsize(out) / 1e6:5.1f} MB   identical on read-back")
