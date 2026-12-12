"""Before/after table: statsmodels intervals (before) vs R `survey` intervals (after) for every interval in scope.

Refits each in-scope statsmodels model, joins it with outputs/r_primary/*.csv, asserts identical point estimates
(|d log OR| < 1e-6, standardised shares < 1e-6) and writes outputs/r_primary/intervals_before_after.md.
Run after Rscript src/r_primary/primary_intervals.R:  python src/r_primary/before_after.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")
import r_primary_io as rio  # noqa: E402
from analysis import fit_weighted_cluster_logit, linear_contrast_t_test, wald_block_f_test  # noqa: E402
from review_main import GR, RC, ROOT, SL, SM, SX, cdc_hi, load_with_race_sexid, std_contrast  # noqa: E402

COV = {
    "project": (f"sex_f + {SL} + cyberbullied + {GR} + active_d", ["sex_f", "sleep", "cyberbullied", "grade", "active_d"]),
    "demo": (f"sex_f + {GR} + {RC} + {SX}", ["sex_f", "grade", "race", "sexid"]),
    "ext": (f"sex_f + {GR} + {RC} + {SX} + {SL} + cyberbullied + active_d",
            ["sex_f", "grade", "race", "sexid", "sleep", "cyberbullied", "active_d"]),
}
ALL_COV = ["sex_f", "grade", "race", "sexid", "sleep", "cyberbullied", "active_d"]
SM8, SM8F = f"{SM}[T.8]", f"{SM}[T.8]:sex_f"
OUT_LAB = {"sad_hopeless": "sad", "pmh_high": "pmh", "considered_suicide": "suicide"}


def design_ci_pct(wave_df, domain, indicator):
    """Former eda.py CI for figure 01 (kept here only as the 'before' value): stratified Taylor SE of a
    weighted domain share, symmetric t-CI with df = #PSU - #strata of the wave, clipped to [0, 100]."""
    wd = wave_df[wave_df["WEIGHT"].notna() & (wave_df["WEIGHT"] > 0)]
    d = (domain.loc[wd.index] & indicator.loc[wd.index].notna()).to_numpy()
    w = wd["WEIGHT"].to_numpy(float) * d
    y = indicator.loc[wd.index].fillna(0).to_numpy(float)
    p = float(np.sum(w * y) / w.sum())
    z = pd.Series(w * (y - p) / w.sum(), index=wd.index)
    tot = z.groupby([wd["STRATUM"], wd["PSU"]]).sum()
    by_h = tot.groupby(level=0)
    n_h = by_h.transform("size")
    var = float((n_h / (n_h - 1)).where(n_h > 1, 0.0).mul((tot - by_h.transform("mean")) ** 2).sum())
    t = stats.t.ppf(0.975, len(tot) - tot.index.get_level_values(0).nunique())
    se = np.sqrt(var)
    return p * 100, max(0.0, p - t * se) * 100, min(1.0, p + t * se) * 100


def fmt(lo, hi, nd=2):
    return f"[{lo:.{nd}f}, {hi:.{nd}f}]"


def fp(p):
    return "—" if p is None or np.isnan(p) else ("<0.0001" if p < 1e-4 else f"{p:.4f}")


def flag(null, b, a, pb=None, pa=None):
    """'да' if significance at 0.05 flips or the CI starts/stops covering the null."""
    if null is None:
        return "—"
    cov = lambda lo, hi: lo <= null <= hi  # noqa: E731
    flip = cov(*b) != cov(*a)
    if pb is not None and pa is not None:
        flip = flip or ((pb < 0.05) != (pa < 0.05))
    return "**да**" if flip else "нет"


def main():
    df = load_with_race_sexid()
    df["sm_hi"] = cdc_hi(df)
    rows, se_ratios, dmax = [], [], 0.0

    def add(group, qty, est, before, pb, r_ci, pa, dfp, sens_ci, ps, dfr, null, nd=2):
        rows.append([group, qty, f"{est:.{nd}f}", fmt(*before, nd=nd), fp(pb), fmt(*r_ci, nd=nd), fp(pa), dfp,
                     fmt(*sens_ci, nd=nd), fp(ps), dfr, flag(null, before, r_ci, pb, pa)])

    def fit(d, outcome, expo, covkey, model, wave):
        cov, cols = COV[covkey]
        rhs = {"sm": f"{SM} + {cov}", "hi": f"sm_hi + {cov}",
               "smxsex": f"{SM} * sex_f + {SL} + cyberbullied + {GR} + active_d"}[expo]
        f = fit_weighted_cluster_logit(d, f"{outcome} ~ {rhs}", [outcome, "sm_hi" if expo == "hi" else "sm_grp"] + cols)
        sm = f["table"].copy()
        rio.apply_r(f, wave, outcome, model)
        return f, sm

    def coef_row(group, label, f, sm, term, wave, outcome, model):
        nonlocal dmax
        r = f["table"].loc[term]
        dmax = max(dmax, f["max_dlogor"])
        se_ratios.append(r["se_ratio"])
        kr = rio.table("coefs")
        k = kr[(kr.wave == wave) & (kr.outcome == outcome) & (kr.model == model)].iloc[0]
        add(group, label, r["OR"], (sm.loc[term, "CI_lo"], sm.loc[term, "CI_hi"]), sm.loc[term, "p"],
            (r["CI_lo"], r["CI_hi"]), r["p"], int(k.df_primary), (r["CI_lo_resid"], r["CI_hi_resid"]), r["p_resid"],
            int(k.df_resid), 1.0)

    def block_row(group, label, f, substr, wave, outcome, model, name):
        _, _, _, pb = wald_block_f_test(f, substr)
        F, q, dfp, pa, pr_ = rio.block(wave, outcome, model, name)
        dfr = int(rio.table("coefs").query("wave == @wave and outcome == @outcome and model == @model").df_resid.iloc[0])
        rows.append([group, label, f"F={F:.2f}", "—", fp(pb), "—", fp(pa), dfp, "—", fp(pr_), dfr,
                     "**да**" if (pb < 0.05) != (pa < 0.05) else "нет"])

    def std_rows(group, label, f, d, wave, outcome, model, name, ref, exp):
        s = std_contrast(f, d, ref, exp)
        r = rio.std(wave, outcome, model, name)
        rio.check_std(r, s)
        k = rio.table("standardized")
        k = k[(k.wave == wave) & (k.outcome == outcome) & (k.model == model) & (k.contrast == name)].set_index("measure")
        for m, null, mlab in (("pr", 1.0, "PR"), ("rd", 0.0, "RD п.п.")):
            row = k.loc["PR" if m == "pr" else "RD"]
            add(group, f"{label}: {mlab}", r[f"{m}_lin"][0], s[f"{m}_lin"][1:], None, r[f"{m}_lin"][1:], row.p_lin,
                int(row.df_primary), r[f"{m}_lin_resid"][1:], row.p_lin_resid, int(row.df_resid), null)

    for wave in (2023, 2025):
        dw = df[df.year == wave]
        for out in ("sad_hopeless", "pmh_high"):
            o = f"{OUT_LAB[out]} {wave}"
            f, sm = fit(dw, out, "sm", "project", "full", wave)
            for term in [t for t in sm.index if t != "Intercept"]:
                coef_row("(a) Полная модель", f"{o}: ОШ {term}", f, sm, term, wave, out, "full")
            block_row("(a) Полная модель", f"{o}: блок sm_grp", f, "sm_grp", wave, out, "full", "sm_grp")
            for lab, a, b in (("cyber_minus_sm8", "cyberbullied", SM8), ("sleep4_minus_sm8", f"{SL}[T.1.0]", SM8)):
                c_sm = linear_contrast_t_test({"res": f["res"], "df_design": f["df_design"]}, a, b)
                c = rio.contrast(wave, out, lab)
                k = rio.table("contrasts").query("wave == @wave and outcome == @out and contrast == @lab").iloc[0]
                add("(a) Q4 контраст", f"{o}: {lab} (ROR)", c["ratio"], (c_sm["CI_lo"], c_sm["CI_hi"]), c_sm["p"],
                    (c["CI_lo"], c["CI_hi"]), c["p"], c["df"], (k.lo_resid, k.hi_resid), k.p_resid, int(k.df_resid), 1.0)
            for name, lab, ref, exp in (("sm8v1", "8 vs 1", {"sm_grp": "1"}, {"sm_grp": "8"}),
                                        ("cyber", "кибербуллинг", {"cyberbullied": 0.0}, {"cyberbullied": 1.0}),
                                        ("sleep4v8", "сон ≤4 vs 8 ч", {"sleep": 5.0}, {"sleep": 1.0})):
                std_rows("(c) Стандартизация", f"{o} {lab}", f, dw, wave, out, "full", name, ref, exp)
            f, sm = fit(dw, out, "hi", "project", "cdc", wave)
            coef_row("(b) Контраст CDC", f"{o}: ОШ 6–8 vs 1–5", f, sm, "sm_hi", wave, out, "cdc")
            std_rows("(b) Контраст CDC", f"{o} 6–8 vs 1–5", f, dw, wave, out, "cdc", "hi", {"sm_hi": 0.0}, {"sm_hi": 1.0})
            f, sm = fit(dw, out, "smxsex", "project", "interact", wave)
            block_row("(d) Пол × соцсети", f"{o}: блок sm_grp × пол", f, ":sex_f", wave, out, "interact", "sm_grp:sex")
            coef_row("(d) Пол × соцсети", f"{o}: ROR SM8 × девушки", f, sm, SM8F, wave, out, "interact")
        for out in ("sad_hopeless", "pmh_high", "considered_suicide"):
            o = f"{OUT_LAB[out]} {wave}"
            common = dw.dropna(subset=[out, "sm_grp"] + ALL_COV)
            for st, lab in (("project", "проектный, общие строки"), ("demo", "демографический"), ("ext", "расширенный")):
                f, sm = fit(common, out, "sm", st, f"set_{st}", wave)
                coef_row("(e) Наборы поправок", f"{o} {lab}: ОШ 8 vs 1", f, sm, SM8, wave, out, f"set_{st}")
                block_row("(e) Наборы поправок", f"{o} {lab}: блок sm_grp", f, "sm_grp", wave, out, f"set_{st}", "sm_grp")
                std_rows("(e) Наборы поправок", f"{o} {lab} 8 vs 1", f, common, wave, out, f"set_{st}", "sm8v1",
                         {"sm_grp": "1"}, {"sm_grp": "8"})
                f, sm = fit(common, out, "hi", st, f"set_{st}_hi", wave)
                coef_row("(e) Наборы поправок", f"{o} {lab}: ОШ 6–8 vs 1–5", f, sm, "sm_hi", wave, out, f"set_{st}_hi")
                std_rows("(e) Наборы поправок", f"{o} {lab} 6–8 vs 1–5", f, common, wave, out, f"set_{st}_hi", "hi",
                         {"sm_hi": 0.0}, {"sm_hi": 1.0})
            own = dw  # project set on its own complete cases (suicide only: sad/pmh are the Full model above)
            if out == "considered_suicide":
                f, sm = fit(own, out, "hi", "project", "set_own_hi", wave)
                coef_row("(e) Наборы поправок", f"{o} проектный, свои строки: ОШ 6–8 vs 1–5", f, sm, "sm_hi", wave, out, "set_own_hi")
        # (f) figure 01 shares
        sh = rio.table("shares_fig01")
        for out in ("sad_hopeless", "pmh_high"):
            ind = dw[out]
            for lv in range(1, 9):
                r = sh[(sh.wave == wave) & (sh.outcome == out) & (sh.level == lv)].iloc[0]
                p, lo, hi = design_ci_pct(dw, dw["social_media"] == lv, ind)
                assert abs(p - r.pct) < 1e-8, (wave, out, lv, p, r.pct)
                rows.append(["(f) Доли, рис. 01", f"{OUT_LAB[out]} {wave}: уровень {lv}, %", f"{r.pct:.2f}",
                             fmt(lo, hi), "—", fmt(r.lo, r.hi), "—", int(r.df), "—", "—", "—", "—"])

    hdr = ["Группа", "Величина", "Оценка", "До: statsmodels ДИ", "До: p", "После: R ДИ", "После: p", "df (осн.)",
           "R ДИ, df.residual", "p, df.residual", "df.residual", "вывод меняется"]
    flips = [r for r in rows if r[-1] == "**да**"]
    sr = np.array(se_ratios)
    md = [
        "# Интервалы до (statsmodels) и после (R `survey`)",
        "",
        "Сгенерировано `python src/r_primary/before_after.py` из `outputs/r_primary/*.csv` (R, `src/r_primary/primary_intervals.R`) и "
        "повторной подгонки statsmodels. Вручную не правится.",
        "",
        "- До: statsmodels GLM с весами, кластерно-робастная SE по (год, STRATUM, PSU), t с df = G − H; стандартизация — полная линеаризация `review_main.py`; доли рис. 01 — симметричный t-ДИ `eda.py`.",
        "- После: R `survey` 4.5, `svydesign(ids=~PSU, strata=~STRATUM, weights=~WEIGHT, nest=TRUE)` на всей волне, модели и доли — домены (`subset`), линеаризация Тейлора; основной df = `degf(домен)` = #PSU − #страт в домене (равен G − H statsmodels); чувствительность — `df.residual` svyglm (= degf − (#коэф. − 1), значение по умолчанию у `confint`/`regTermTest`/`summary`). PR/RD — полная линеаризация (влияние средних по ковариатам + оценки β) через `svyrecvar`; доли рис. 01 — `svyciprop(method = \"beta\")` (Корн–Граубард), df = degf(домен).",
        "- «вывод меняется» = значимость при 0.05 меняется или ДИ начинает/перестаёт накрывать 1 (0 для RD). Для блочных F-тестов сравниваются p. Для долей рис. 01 нулевого значения нет («—»).",
        "",
        f"Итого интервалов и тестов: {len(rows)}; смен вывода: **{len(flips)}**. "
        f"Точечные оценки совпадают: max |Δ log OR| = {dmax:.1e}. SE R / statsmodels по коэффициентам: {sr.min():.3f}–{sr.max():.3f} "
        f"(медиана {np.median(sr):.3f}).",
        "",
        "## Смены вывода",
        "",
        "\n".join(f"- {r[0]} — {r[1]}: до {r[3]} p {r[4]} → после {r[5]} p {r[6]} (df {r[7]}); при df.residual {r[8]} p {r[9]}"
                  for r in flips) or "- нет",
        "",
        "## Все интервалы",
        "",
        "| " + " | ".join(hdr) + " |",
        "|" + "---|" * len(hdr),
    ] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    out_p = ROOT / "outputs" / "r_primary" / "intervals_before_after.md"
    out_p.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"rows={len(rows)} flips={len(flips)} max|dlogOR|={dmax:.2e} "
          f"SE ratio R/sm: {sr.min():.4f}-{sr.max():.4f} median {np.median(sr):.4f}")
    for r in flips:
        print("FLIP:", r[0], r[1], r[3], r[4], "->", r[5], r[6], "| resid", r[8], r[9])
    print(f"wrote {out_p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
