"""Read the R `survey` primary intervals (outputs/r_primary/*.csv, from src/r_primary/primary_intervals.R).

R is the primary source of the main-result intervals; statsmodels fits are kept only as a check:
`apply_r` swaps a statsmodels fit table's CI/p for R's (primary df = G - H) after asserting that the
point estimates agree, and keeps the statsmodels values in *_sm columns plus SE ratio R/statsmodels.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R_DIR = ROOT / "outputs" / "r_primary"
TOL_LOGOR = 1e-6


@lru_cache(maxsize=None)
def table(name: str) -> pd.DataFrame:
    path = R_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run Rscript src/r_primary/primary_intervals.R first")
    return pd.read_csv(path)


def _sel(name: str, wave: int, outcome: str, model: str) -> pd.DataFrame:
    t = table(name)
    r = t[(t.wave == wave) & (t.outcome == outcome) & (t.model == model)]
    assert len(r), (name, wave, outcome, model)
    return r


def apply_r(fit: dict, wave: int, outcome: str, model: str) -> dict:
    """Replace CI/p of a statsmodels fit by R's; assert identical n and |d log OR| < 1e-6."""
    r = _sel("coefs", wave, outcome, model).set_index("term")
    t = fit["table"]
    assert set(r.index) == set(t.index), (set(r.index) ^ set(t.index))
    r = r.loc[t.index]
    assert int(r["n"].iloc[0]) == fit["n"] and int(r["df_primary"].iloc[0]) == fit["df_design"], (wave, outcome, model)
    d = float(np.max(np.abs(r["coef"].to_numpy() - t["coef"].to_numpy())))
    assert d < TOL_LOGOR, f"{wave} {outcome} {model}: |d log OR| = {d:.2e}"
    for c in ("CI_lo", "CI_hi", "p", "se"):
        t[c + "_sm"] = t[c]
    t["se_ratio"] = r["se"].to_numpy() / t["se_sm"].to_numpy()
    t["CI_lo"], t["CI_hi"], t["p"], t["se"] = r["lo"].to_numpy(), r["hi"].to_numpy(), r["p"].to_numpy(), r["se"].to_numpy()
    t["CI_lo_resid"], t["CI_hi_resid"], t["p_resid"] = r["lo_resid"].to_numpy(), r["hi_resid"].to_numpy(), r["p_resid"].to_numpy()
    fit["max_dlogor"] = d
    fit["source"] = "R survey"
    return fit


def block(wave: int, outcome: str, model: str, name: str) -> tuple[float, int, int, float, float]:
    """(F, q, df_primary, p, p at df.residual) of the R Wald block test."""
    r = _sel("blocks", wave, outcome, model)
    r = r[r.block == name]
    assert len(r) == 1, (wave, outcome, model, name)
    r = r.iloc[0]
    return float(r.F), int(r.ndf), int(r.df_primary), float(r.p), float(r.p_resid)


def contrast(wave: int, outcome: str, label: str) -> dict:
    r = _sel("contrasts", wave, outcome, "full")
    r = r[r.contrast == label].iloc[0]
    return {"ratio": float(r.ratio), "CI_lo": float(r.lo), "CI_hi": float(r.hi), "p": float(r.p),
            "df": int(r.df_primary), "t": float(np.log(r.ratio) / r.se)}


def std(wave: int, outcome: str, model: str, name: str) -> dict:
    """Standardised contrast in the format of review_main.std_contrast (P as fractions, RD in p.p.)."""
    r = _sel("standardized", wave, outcome, model)
    r = r[r.contrast == name].set_index("measure")
    pr, rd = r.loc["PR"], r.loc["RD"]
    out = {"P0": pr.P0 / 100, "P1": pr.P1 / 100, "n": int(pr.n)}
    for m, row in (("pr", pr), ("rd", rd)):
        out[f"{m}_lin"] = (row.est, row.lo_lin, row.hi_lin)
        out[f"{m}_delta"] = (row.est, row.lo_delta, row.hi_delta)
        out[f"{m}_lin_resid"] = (row.est, row.lo_lin_resid, row.hi_lin_resid)
        out[f"{m}_p"] = row.p_lin
    return out


def check_std(r: dict, s: dict) -> None:
    """Assert R and statsmodels standardised point estimates agree."""
    assert r["n"] == s["n"] and abs(r["P0"] - s["P0"]) < 1e-6 and abs(r["P1"] - s["P1"]) < 1e-6, (r, s)
