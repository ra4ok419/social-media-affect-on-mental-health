"""Reference group "never use social media" (sm_grp=1) in the full-model samples: n, events, weighted share, Kish n_eff.
Usage: python src/review_refgroup.py [ROOT] > outputs/review_refgroup_out.txt  (ROOT defaults to the repo root)
"""
import sys
from pathlib import Path
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from analysis import load_and_prepare
df = load_and_prepare()
cols = ["sm_grp", "sex_f", "sleep", "cyberbullied", "grade", "active_d", "WEIGHT", "stratum_id", "cluster"]
expect = {(2023, "sad_hopeless"): 13351, (2023, "pmh_high"): 10958}
print(f"{'year':4} {'outcome':12} {'model_n':>7} {'n_L1':>5} {'events':>6} {'wPrev%':>6} {'row%':>5} {'w%':>5} {'Kish_n':>7}")
for yr in (2023, 2025):
    for out in ("sad_hopeless", "pmh_high"):
        d = df[df["year"] == yr][[out] + cols].dropna()  # same selection as fit_weighted_cluster_logit
        if (yr, out) in expect:
            assert len(d) == expect[(yr, out)], (yr, out, len(d))
        g = d[d["sm_grp"] == "1"]; w = g["WEIGHT"]
        print(f"{yr:4} {out:12} {len(d):7} {len(g):5} {int(g[out].sum()):6} {100*(w*g[out]).sum()/w.sum():6.1f} "
              f"{100*len(g)/len(d):5.1f} {100*w.sum()/d['WEIGHT'].sum():5.1f} {w.sum()**2/(w**2).sum():7.0f}")
print("asserts OK")
