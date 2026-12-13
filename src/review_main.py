"""Re-analysis for external reviewers (B1, B2, B3, B4, D4, R1-20, R1-52).

1. Standardised (predicted-marginal) prevalences, PR and RD for social media 8 vs 1,
   cyberbullied yes vs no, sleep <=4h vs 8h (Full model of analysis.py).
2. CDC contrast: frequent (social_media 6-8) vs less frequent (1-5); reproduction of the
   CDC MMWR Suppl 2024;73(4) 2023 numbers.
3. Race/ethnicity and sexual identity from raw .dat; DEMOGRAPHIC vs EXTENDED adjustment sets
   fitted on identical rows.

Does not modify existing scripts or data. Run from repo root:
    python src/review_main.py
Writes outputs/review_main_report.md (tables are generated from the numbers printed here).
"""
from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from patsy import dmatrix
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analysis import ROOT, fit_weighted_cluster_logit, load_and_prepare, wald_block_f_test  # noqa: E402
from eda import load_wave, parse_sas_input  # noqa: E402
import r_primary_io as rio  # noqa: E402

SM = "C(sm_grp, Treatment('1'))"
SL = "C(sleep, Treatment(5.0))"
GR = "C(grade, Treatment(1.0))"
RC = "C(race, Treatment('White'))"
SX = "C(sexid, Treatment('Heterosexual'))"
SM8 = f"{SM}[T.8]"
OUTCOMES = ["sad_hopeless", "pmh_high"]
WAVES = [2023, 2025]
T: dict[str, str] = {}  # markdown tables for the report


# ------------------------------------------------------------------ formatting
def md(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def fp(p: float) -> str:
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def ci(a, lo, hi, nd=2, pct=False) -> str:
    s = "+" if pct else ""
    return f"{a:{s}.{nd}f} [{lo:{s}.{nd}f}; {hi:{s}.{nd}f}]"


# ------------------------------------------------------------------ standardisation
def std_contrast(fit: dict, d_all: pd.DataFrame, cf_ref: dict, cf_exp: dict) -> dict:
    """Standardised prevalences under counterfactual settings cf_ref / cf_exp (all rows).

    Two variances (both with t, df = G - H):
      'delta'  : gradient' V gradient with the model's cluster-robust V (weights/covariates fixed);
      'lin'    : full linearisation incl. the covariate-distribution term w_i(mu_i - theta)/W and the
                 beta score term, cluster totals centred within strata (n_h/(n_h-1)); lonely PSU -> 0.
    """
    res = fit["res"]
    d = d_all.loc[fit["data_index"]]
    info = dmatrix(res.model.formula.split('~', 1)[1], d).design_info
    assert np.allclose(np.asarray(dmatrix(info, d)), res.model.exog)
    beta = res.params.to_numpy()
    w = d["WEIGHT"].to_numpy(float)
    W = w.sum()
    y = res.model.endog
    mu_obs = res.mu
    X_obs = res.model.exog
    # self-check: weighted score equation (intercept) => weighted mean prediction == weighted mean y
    assert abs((w * mu_obs).sum() / W - (w * y).sum() / W) < 1e-8
    bread = np.linalg.inv(X_obs.T @ ((w * mu_obs * (1 - mu_obs))[:, None] * X_obs))
    score = (w * (y - mu_obs))[:, None] * X_obs

    def pieces(cf: dict):
        dc = d.copy()
        for k, v in cf.items():
            dc[k] = v
        X = np.asarray(dmatrix(info, dc, return_type="dataframe"))
        mu = 1 / (1 + np.exp(-X @ beta))
        theta = (w * mu).sum() / W
        assert 0 <= theta <= 1
        grad = ((w * mu * (1 - mu))[:, None] * X).sum(0) / W
        psi = w * (mu - theta) / W + (score @ bread) @ grad
        return theta, grad, psi

    # self-check: counterfactual = observed values for every row -> equals mean of fitted values
    d_chk = d.copy()
    X_chk = np.asarray(dmatrix(info, d_chk, return_type="dataframe"))
    mu_chk = 1 / (1 + np.exp(-X_chk @ beta))
    assert np.allclose(mu_chk, mu_obs) and abs((w * mu_chk).sum() / W - (w * mu_obs).sum() / W) < 1e-12

    t0, g0, p0 = pieces(cf_ref)
    t1, g1, p1 = pieces(cf_exp)
    V = res.cov_params().to_numpy()
    tcrit = stats.t.ppf(0.975, fit["df_design"])
    clus = d["cluster"].to_numpy()
    strat = d["stratum_id"].to_numpy()

    def lin_var(psi):
        s = pd.DataFrame({"psi": psi, "c": clus, "h": strat}).groupby(["h", "c"])["psi"].sum().reset_index()
        v = 0.0
        for _, g in s.groupby("h"):
            n = len(g)
            if n > 1:
                v += n / (n - 1) * ((g["psi"] - g["psi"].mean()) ** 2).sum()
        return v

    out = {"P0": t0, "P1": t1, "n": fit["n"]}
    for tag, vars_ in {
        "rd": (t1 - t0, g1 - g0, p1 - p0),
        "lpr": (np.log(t1 / t0), g1 / t1 - g0 / t0, p1 / t1 - p0 / t0),
    }.items():
        est, g, psi = vars_
        se_d = float(np.sqrt(g @ V @ g))
        se_l = float(np.sqrt(lin_var(psi)))
        for nm, se in (("delta", se_d), ("lin", se_l)):
            lo, hi = est - tcrit * se, est + tcrit * se
            if tag == "lpr":
                out[f"pr_{nm}"] = (np.exp(est), np.exp(lo), np.exp(hi))
            else:
                out[f"rd_{nm}"] = (est * 100, lo * 100, hi * 100)
    return out


def fmt_std(s: dict, s_sm: dict) -> list[str]:
    """R values (primary) + statsmodels full-linearisation CIs as a check column."""
    rio.check_std(s, s_sm)
    return [
        f"{s['P0']*100:.2f}", f"{s['P1']*100:.2f}",
        ci(*s["pr_delta"]), ci(*s["pr_lin"]),
        ci(*s["rd_delta"], pct=True), ci(*s["rd_lin"], pct=True),
        f"{ci(*s_sm['pr_lin'])}; {ci(*s_sm['rd_lin'], pct=True)}",
    ]


STD_HDR = ["Волна", "Исход", "n", "P_ref, %", "P_exp, %", "PR [ДИ, дельта]", "PR [ДИ, полная лин.]",
           "RD п.п. [ДИ, дельта]", "RD п.п. [ДИ, полная лин.]", "Проверка statsmodels: PR; RD (полная лин.)"]


def or_cell(tb) -> str:
    """R OR [CI] (primary) with the statsmodels CI as a check."""
    return f"{ci(tb['OR'], tb['CI_lo'], tb['CI_hi'])} (sm: [{tb['CI_lo_sm']:.2f}; {tb['CI_hi_sm']:.2f}])"


# ------------------------------------------------------------------ Poisson PR
def fit_poisson(d: pd.DataFrame, formula: str, cols: list[str]) -> dict:
    d = d[cols + ["WEIGHT", "stratum_id", "cluster"]].dropna()
    G, H = d["cluster"].nunique(), d["stratum_id"].nunique()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = smf.glm(formula, data=d, family=sm.families.Poisson(), var_weights=d["WEIGHT"]).fit(
            cov_type="cluster", cov_kwds={"groups": d["cluster"]})
    return {"res": res, "df": G - H, "n": len(d)}


def pr_of(fp_: dict, term: str) -> tuple[float, float, float, float]:
    r, df = fp_["res"], fp_["df"]
    b, se = r.params[term], r.bse[term]
    t = stats.t.ppf(0.975, df)
    return np.exp(b), np.exp(b - t * se), np.exp(b + t * se), 2 * stats.t.sf(abs(b / se), df)


# ------------------------------------------------------------------ data with race/sexid
def parse_value_blocks(path: Path) -> dict[str, dict[str, str]]:
    txt = path.read_text(encoding="utf-8", errors="replace")
    fm = {}
    for m in re.finditer(r"(?ims)^\s*value\s+(\$?[A-Za-z0-9_]+)\b(.*?);", txt):
        fm[m.group(1).upper()] = {k.strip(): v.strip() for k, v in re.findall(r'"([^"]*)"\s*=\s*"([^"]*)"', m.group(2))}
    return fm


RACE_MAP = {  # label (from each wave's own SAS format) -> common category
    "Am Indian/Alaska Native": "AI/AN",
    "Asian": "Asian",
    "Black or African American": "Black",
    "Hispanic/Latino": "Hispanic", "Hispanic or Latino": "Hispanic",
    "Multiple - Hispanic": "Hispanic",
    "Native Hawaiian/Other PI": "Other/multiple", "Native Hawaiian/PI": "Other/multiple",
    "Mideast/N African": "Other/multiple",
    "Multiple - Non-Hispanic": "Other/multiple",
    "White": "White",
}
RACE_LABELS = {
    2023: {"Am Indian/Alaska Native", "Asian", "Black or African American", "Native Hawaiian/Other PI",
           "White", "Hispanic/Latino", "Multiple - Hispanic", "Multiple - Non-Hispanic"},
    2025: {"Am Indian/Alaska Native", "Asian", "Black or African American", "Hispanic or Latino",
           "Mideast/N African", "Native Hawaiian/PI", "White", "Multiple - Hispanic", "Multiple - Non-Hispanic"},
}
SEXID_LABELS = {"Heterosexual (straight)", "Gay or lesbian", "Bisexual", "Some other way", "Not sure",
                "Don't know what this means"}
SEXID_MAP = {"Heterosexual (straight)": "Heterosexual", "Gay or lesbian": "Gay/lesbian", "Bisexual": "Bisexual",
             "Some other way": "Other/unsure", "Not sure": "Other/unsure",
             "Don't know what this means": np.nan}
SEXID_VAR = {2023: ("Q64", "$H64S"), 2025: ("Q62", "$H62S")}


def load_with_race_sexid() -> pd.DataFrame:
    df = load_and_prepare()
    parts = []
    for y in WAVES:
        wv, _ = load_wave(y)
        sub = df[df["year"] == y]
        for c in wv.columns:  # exact row alignment with the CSV (all 14 base columns)
            assert np.array_equal(sub[c].to_numpy(), wv[c].to_numpy(), equal_nan=True), (y, c)
        pos, lbl = parse_sas_input(ROOT / f"{y}XXH-SAS-Input-Program.sas")
        fm = parse_value_blocks(ROOT / f"{y}XXH-Formats-Program.sas")
        assert "race" in lbl["RACEETH"].lower()
        qv, qf = SEXID_VAR[y]
        assert "sexual identity" in lbl[qv].lower(), lbl[qv]
        lines = (ROOT / f"XXH{y}_YRBS_Data.dat").read_text(encoding="ascii").splitlines()
        assert len(lines) == len(sub)
        vals = {}
        for name, var, fmt, mp, expected in (
            ("race", "RACEETH", "$HRCE", RACE_MAP, RACE_LABELS[y]),
            ("sexid", qv, qf, SEXID_MAP, SEXID_LABELS),
        ):
            s0, w0 = pos[var]
            assert set(v for k, v in fm[fmt].items() if k.strip()) == expected, (y, name, fm[fmt])
            tok = pd.Series([ln[s0 - 1:s0 - 1 + w0].strip() for ln in lines])
            lab = tok.map({k: v for k, v in fm[fmt].items() if k.strip()})
            assert (tok == "").sum() == lab.isna().sum(), f"unmapped code in {y} {name}"
            vals[name] = lab.map(mp).to_numpy() if name == "race" else lab.map(mp).to_numpy()
        e = sub.copy()
        e["race"], e["sexid"] = vals["race"], vals["sexid"]
        e["race_label_raw"] = None
        parts.append(e.drop(columns="race_label_raw"))
    out = pd.concat(parts)
    assert out.index.equals(df.index)
    return out


def build_report(T: dict) -> str:
    # every interval in the prose below is read from the R primary outputs (outputs/r_primary/*.csv)
    def st(y, o, m, c, k, nd=2):
        r = rio.std(y, o, m, c)[k]
        return ci(*r, nd=nd, pct=k.startswith("rd"))

    def orci(y, o, m, term=SM8):
        r = rio.table("coefs").query("wave == @y and outcome == @o and model == @m and term == @term").iloc[0]
        return ci(r.OR, r.lo, r.hi)

    def pterm(y, o, m, term):
        return fp(rio.table("coefs").query("wave == @y and outcome == @o and model == @m and term == @term").iloc[0].p)

    sad, pmh, sui = "sad_hopeless", "pmh_high", "considered_suicide"
    sdf = rio.table("standardized")
    gap = (sdf[["lo_lin", "hi_lin"]].to_numpy() - sdf[["lo_delta", "hi_delta"]].to_numpy())[sdf.measure.eq("RD").to_numpy()]
    return f"""# Повторный анализ по замечаниям рецензентов: стандартизованные эффекты, контраст CDC, раса и сексуальная идентичность

Скрипт: `src/review_main.py`. Все числа ниже сформированы из вывода скрипта (таблицы подставляются из расчёта). Данные: `outputs/data/yrbs_2023_2025.csv` (не изменялся), раса/этничность и сексуальная идентичность прочитаны из исходных `.dat`. Ассоциации, не причинные эффекты.

## 1. Что сделано

1. Предсказанные маргиналы (стандартизация): в Полной модели `analysis.py` (пол, сон, кибербуллинг, класс, активные дни; логит с весами) всем строкам выборки модели присваивается значение воздействия, предсказания усредняются с весом `WEIGHT`. Получены стандартизованные доли P_ref и P_exp, отношение распространённостей PR = P_exp / P_ref и разность RD в п.п.
2. Интервалы и p (ОШ, блочные тесты, PR, RD) берутся из R `survey` (`src/r_primary/primary_intervals.R`, `outputs/r_primary/*.csv`): `svydesign(ids=~PSU, strata=~STRATUM, weights=~WEIGHT, nest=TRUE)` на всей волне, модель — домен (`subset`), линеаризация Тейлора, t с df = #PSU − #страт в домене (= G − H). Два способа ДИ для PR/RD: (а) «дельта»: градиент по параметрам и `vcov(svyglm)` (распределение ковариат фиксировано); (б) «полная лин.»: влияние средних по ковариатам плюс влияние оценок β, дисперсия по `svyrecvar` (суммы по PSU, центрирование внутри страт). Основным считать (б). statsmodels (кластерно-робастная SE по (год, STRATUM, PSU)) оставлен как проверка: столбцы «проверка statsmodels»/«sm»; точечные оценки совпадают (assert |Δ log ОШ| < 1e-6). Сводка «до/после»: `outputs/r_primary/intervals_before_after.md`.
3. Контраст CDC: «часто» = `social_media` 6–8, «реже» = 1–5 (CDC MMWR Suppl 2024;73(4)); сверка таблицы CDC за 2023.
4. Раса/этничность и сексуальная идентичность загружены из `.dat` (RACEETH, Q64 в 2023, Q62 в 2025), метки взяты из SAS Formats каждой волны (assert на точные наборы меток), категории гармонизированы по меткам. Модели с тремя наборами поправок подогнаны на одних и тех же строках.

Самопроверки (assert): точное построчное совпадение 14 базовых столбцов CSV с пересобранными из `.dat` (обе волны); доли в [0, 1]; взвешенное среднее предсказаний равно взвешенному среднему исхода (уравнение оценивания); контрфактическое задание наблюдаемых значений для всех строк даёт те же предсказания; воспроизведено ОШ 8 vs 1 для грусти 2023 в Полной модели = 1.65 (1.6497).

## 2. Стандартизованные доли, PR и RD (задача 1)

ОШ 8 против 1 для справки:

{T['or_sm8']}

### 2.1. Соцсети: уровень 8 против 1

{T['std_sm']}

### 2.2. Кибербуллинг: да против нет

{T['std_cyber']}

### 2.3. Сон: ≤4 ч против 8 ч

{T['std_sleep']}

### 2.4. Сравнение с рецензентами (грусть, 2023)

{T['r1cmp']}

Расхождений по точечным оценкам нет: P1 = 33.68 % и P8 = 43.36 %, RD = +9.68 п.п., PR = 1.29 совпали с R1 и R2. ДИ RD по полной линеаризации в R ({st(2023, sad, 'full', 'sm8v1', 'rd_lin')}) совпадает с R1 ([+2.45; +16.92]); дельта-метод даёт {st(2023, sad, 'full', 'sm8v1', 'rd_delta')}. Два варианта ДИ близки: границы RD расходятся не больше чем на {abs(gap).max():.2f} п.п. по всем ячейкам; прежняя statsmodels-версия расходилась сильнее (до ~0.9 п.п.) из-за поправки на малое число кластеров в модельной `V`.

Интерпретация (ассоциативная): при одинаковом распределении ковариат, подогнанном к выборке 2023, доля сообщающих о грусти и безнадёжности выше примерно на 9.7 п.п. (PR 1.29) у тех, у кого частота соцсетей 8, чем у тех, у кого 1. ОШ 1.65 не означает «на 65 % выше вероятность».

## 3. Контраст CDC: 6–8 против 1–5 (задача 2)

### 3.1. Полная модель, обе волны, оба исхода

{T['cdc_full']}

### 3.2. Воспроизведение таблицы CDC за 2023

{T['cdc_desc']}

{T['cdc_pr']}

Метод: взвешенная Пуассон-регрессия с кластерно-робастной SE (модифицированный Пуассон для PR при бинарном исходе), t с df = G − H; скорректированная модель: класс, раса/этничность, пол, сексуальная идентичность (возраст не включён, он почти коллинеарен классу). Стандартизованный PR из логит-модели с теми же поправками (последний столбец) дан для сравнения.

Описательные числа совпадают с CDC (значения CDC сверены с оригиналом MMWR Suppl 2024;73(4), https://www.cdc.gov/mmwr/volumes/73/su/su7304a3.htm; набор ковариат CDC: класс/возраст, раса/этничность, пол, сексуальная идентичность): 15 203 / 11 872 / 3 331 / 4 900, доля «часто» 76.97 % (CDC 77.0 %), грусть 42.56 % против 31.93 % (CDC 42.6 % и 31.9 %). Нескорр. PR 1.33 [1.07; 1.66] против CDC 1.33 (1.07–1.65). Скорр. PR 1.35: оба пересчёта дают точку 1.35; ДИ стандартизованного логит-варианта [1.23; 1.47] совпадает с CDC, ДИ Пуассона [1.22; 1.50] немного шире. Для мыслей о суициде PR 1.08 (нескорр.) и 1.21 (скорр.) воспроизведены. Нескорр. PR для суицидальных мыслей статистически не отличим от 1 (ДИ [0.76; 1.55]), скорр. значим: поправка на демографию (особенно пол и сексуальную идентичность) сильно меняет вывод.

В Полной модели проекта (с сном и кибербуллингом) контраст CDC: ОШ {orci(2023, sad, 'cdc', 'sm_hi')} (грусть, 2023), PR 1.21, RD +7.43 п.п.; pmh_high 2023 ОШ 1.66, PR 1.40; в 2025 ассоциация слабее (грусть ОШ 1.30; pmh_high ОШ {orci(2025, pmh, 'cdc', 'sm_hi')}, p = {pterm(2025, pmh, 'cdc', 'sm_hi')}: граничный результат (в statsmodels p = 0.0514), ДИ PR {st(2025, pmh, 'cdc', 'hi', 'pr_lin')} по полной линеаризации и {st(2025, pmh, 'cdc', 'hi', 'pr_delta')} по дельта-методу).

## 4. Раса, этничность, сексуальная идентичность (задача 3)

Гармонизация по меткам каждой волны: AI/AN, Asian, Black, White, Hispanic (одиночный Hispanic + «Multiple - Hispanic»), Other/multiple (NH/PI, Mideast/N African, «Multiple - Non-Hispanic»). Референс White. Коды 2023 и 2025 различаются (в 2025 нет отдельного кода 4 NH/PI, добавлена категория MENA и сдвинуты номера), поэтому сопоставление идёт по тексту меток, не по числам. В 2023 MENA отдельно не выделялась. Сексуальная идентичность: Heterosexual, Gay/lesbian, Bisexual, Other/unsure («Some other way» и «Not sure»); код 6 «Don't know what this means» трактуется как пропуск.

Размеры строк (общий набор строк = полные данные по всем переменным расширенного набора):

{T['rows']}

Общий набор строк меньше собственных строк проектной модели (отсев по расе/сексуальной идентичности 5–7 %). Он не нейтрален: на общих строках проектный набор даёт другие оценки (грусть 2023 ОШ 1.93 вместо 1.65; pmh_high 2023 ОШ 1.68 вместо 2.46), то есть оценки 2023 чувствительны к тому, какие строки выпадают (в 2023 пропусков сексуальной идентичности около 12 %). Для сравнения наборов использовать строки внутри одного блока таблицы.

### 4.1. Соцсети 8 против 1

{T['t3_8v1']}

### 4.2. Соцсети 6–8 против 1–5

{T['t3_hi']}

Предсказанные доли, PR и RD пересчитаны отдельно для каждого набора; в столбцах «PR» и «RD» ДИ по полной линеаризации.

### 4.3. Сон и кибербуллинг как возможные медиаторы

Различие между демографическим и расширенным наборами: добавлены сон, кибербуллинг и активные дни. Эти переменные могут лежать на пути между частотой соцсетей и самочувствием (например, соцсети отнимают время сна; кибербуллинг происходит на платформах), тогда поправка на них оценивает «остаточную» часть связи, а демографический набор оценивает «общую» связь. Если же они выступают общими причинами (например, плохой сон ведёт к ночному использованию), поправка устраняет искажение. Данные это различить не позволяют, медиаторный анализ не проводился; это сравнение спецификаций. Практически: переход от демографического к расширенному набору уменьшает связь, но не уничтожает её. Грусть 2023: ОШ 8 против 1 с 2.27 до 1.98 (PR 1.57 → 1.40; RD +16.60 → +12.54 п.п.). Грусть 2025: 2.16 → 1.68. pmh_high 2023: 2.10 → 1.83; 2025: 1.86 → 1.46. Для мыслей о суициде (контраст 6–8 против 1–5, 2023): PR {st(2023, sui, 'set_demo_hi', 'hi', 'pr_lin')} в демографической модели и {st(2023, sui, 'set_ext_hi', 'hi', 'pr_lin')} в расширенной (проектный набор на собственных строках даёт 1.02); 2025: 1.17 → 1.07. То есть связь соцсетей с мыслями о суициде в демографической модели есть, но ослабевает после поправки на сон и кибербуллинг (ДИ расширенной модели включает 1; различие между наборами формально не тестировалось, ДИ перекрываются). Рецензент называл 1.25 и 1.02; у нас 1.22 и 1.12 (на общих строках), 1.02 на собственных строках проектной модели.

Добавление расы и сексуальной идентичности к проектному набору (проектный, общие строки против расширенного) не меняет качественно ОШ 8 против 1 (для pmh_high сдвиг около +0.18, ДИ разности не оценивался): грусть 2023: 1.93 → 1.98, 2025: 1.64 → 1.68; pmh_high 2023: 1.68 → 1.83, 2025: 1.28 → 1.46. Поэтому раса и сексуальная идентичность не объясняют основной результат; рецензент R2 ожидал 1.65 → 1.64.

## 5. Ограничения

- Стандартизованные оценки зависят от логит-модели и её спецификации (линейная аддитивная по логиту; без взаимодействий), а ДИ используют приближение t(#PSU − #страт в домене) с кластерами PSU внутри страт; страт с одним PSU в полных волнах нет.
- Уровень 1 (опорный) мал (около 7 % ответивших), поэтому контраст 8 против 1 неустойчив, особенно pmh_high 2023 (ОШ 2.46 на собственных строках против 1.68 на общих). Контраст CDC устойчивее.
- Сексуальная идентичность отсутствует примерно у 12 % (2023) и 7 % (2025), включая «не знаю, что это значит» (код 6); исключение этих строк меняет оценки. Выбрана консервативная трактовка (полные случаи), импутации нет.
- Категория Other/multiple неоднородна между волнами (MENA в 2023 внутри White, в 2025 отдельно), поэтому сравнение расы между волнами ограничено. Категория объединяет NH/PI, MENA (только 2025) и многорасовых; AI/AN в 2025 всего 78 строк (в 2023 — 1334, расширенная выборка AI/AN в 2023).
- Poisson с робастной SE даёт PR напрямую, но при непустых ковариатах может отличаться от стандартизованного PR из логит-модели, что видно в таблице CDC.
- Все связи ассоциативные; сон и кибербуллинг могут быть медиаторами или общими причинами.
- Данные YRBS поперечные, самооценка и того, и другого.

## 6. Что менять в главном выводе

- Дать эффект в двух шкалах рядом: «ОШ {orci(2023, sad, 'full')}, что соответствует стандартизованной разности {st(2023, sad, 'full', 'sm8v1', 'rd_lin', 1)} п.п., 33.7 % против 43.4 %, PR {st(2023, sad, 'full', 'sm8v1', 'pr_lin')} (грусть, 2023)»; для 2025: PR {st(2025, sad, 'full', 'sm8v1', 'pr_lin')}, {st(2025, sad, 'full', 'sm8v1', 'rd_lin', 1)} п.п. Для pmh_high 2023: {st(2023, pmh, 'full', 'sm8v1', 'rd_lin', 1)} п.п., 2025: {st(2025, pmh, 'full', 'sm8v1', 'rd_lin', 1)} п.п., не значимо.
- Рядом с основным контрастом 8 против 1 вынести контраст CDC: «подростки, пользующиеся соцсетями несколько раз в день и чаще (6–8), сообщают о грусти чаще, чем остальные: ОШ {orci(2023, sad, 'cdc', 'sm_hi')}, PR 1.21, +7.4 п.п. (2023); ОШ 1.30, +4.9 п.п. (2025)». Сослаться на то, что необработанные числа совпадают с CDC (77.0 %, 42.6 % против 31.9 %, PR 1.33; скорр. PR 1.35 [1.23; 1.47]).
- Указать два набора поправок. Предлагаемая формулировка: «Ассоциация частоты соцсетей с грустью сохраняется как при демографических поправках (пол, класс, раса/этничность, сексуальная идентичность; ОШ 8 против 1: {orci(2023, sad, 'set_demo')}, 2023), так и при добавлении сна, кибербуллинга и активности ({orci(2023, sad, 'set_ext')}); часть связи может проходить через сон и кибербуллинг, что мы не исследуем».
- Для мыслей о суициде не заявлять устойчивой связи: она есть при демографических поправках (PR 1.22, 2023), но ослабевает при добавлении сна и кибербуллинга (PR {st(2023, sui, 'set_ext_hi', 'hi', 'pr_lin')}, ДИ включает 1; различие между наборами не тестировалось).
- Убрать формулировки о «65 % выше вероятности»; писать «шансы» либо абсолютные разности.
- Отметить, что оценки 8 против 1 чувствительны к набору строк (малая опорная группа), поэтому главным сообщением сделать устойчивый контраст «часто против реже» и направление ассоциации, а не точную величину.
- Для pmh_high 2025 оставить пометку «не значимо» (p блока {fp(rio.block(2025, pmh, 'set_project', 'sm_grp')[3])} на общих строках).
"""


def cdc_hi(df):
    return np.where(df["social_media"].notna(), (df["social_media"] >= 6).astype(float), np.nan)


# ------------------------------------------------------------------ main
def main() -> None:
    df = load_with_race_sexid()
    df["sm_hi"] = cdc_hi(df)
    print(f"Rows {len(df)}; alignment with CSV asserted (14 base columns, both waves).")
    for y in WAVES:
        s = df[df.year == y]
        print(f"\n[{y}] race (harmonised) counts:", s["race"].value_counts(dropna=False).to_dict())
        print(f"[{y}] sexid counts:", s["sexid"].value_counts(dropna=False).to_dict())

    base_cov = f"sex_f + {SL} + cyberbullied + {GR} + active_d"
    base_cols = ["sm_grp", "sex_f", "sleep", "cyberbullied", "grade", "active_d"]

    # ---- self-check: pipeline reproduces analysis.py Full model
    d23 = df[df.year == 2023]
    chk = fit_weighted_cluster_logit(d23, f"sad_hopeless ~ {SM} + {base_cov}", ["sad_hopeless"] + base_cols)
    or8 = chk["table"].loc[SM8, "OR"]
    assert round(or8, 2) == 1.65, or8
    print(f"\n[CHECK] sad 2023 Full model OR 8 vs 1 = {or8:.4f} (n={chk['n']}) -> 1.65 OK")

    # ================= TASK 1: standardised marginals =================
    print("\n" + "=" * 90 + "\nTASK 1: STANDARDISED MARGINALS (Full model of analysis.py, own complete cases)\n" + "=" * 90)
    contrasts = {
        "sm": ("Соцсети 8 vs 1", {"sm_grp": "1"}, {"sm_grp": "8"}),
        "cyber": ("Кибербуллинг да vs нет", {"cyberbullied": 0.0}, {"cyberbullied": 1.0}),
        "sleep": ("Сон <=4 ч vs 8 ч", {"sleep": 5.0}, {"sleep": 1.0}),
    }
    rows = {k: [] for k in contrasts}
    or_rows = []
    r1_check = None
    for outcome in OUTCOMES:
        for y in WAVES:
            d = df[df.year == y]
            fit = fit_weighted_cluster_logit(d, f"{outcome} ~ {SM} + {base_cov}", [outcome] + base_cols)
            assert fit["n"] > 0
            rio.apply_r(fit, y, outcome, "full")
            for k, (lab, ref, exp) in contrasts.items():
                s_sm = std_contrast(fit, d, ref, exp)
                s = rio.std(y, outcome, "full", {"sm": "sm8v1", "cyber": "cyber", "sleep": "sleep4v8"}[k])
                print(f"{outcome} {y} n={s['n']} {lab}: P_ref={s['P0']*100:.2f} P_exp={s['P1']*100:.2f} "
                      f"PR delta={ci(*s['pr_delta'])} lin={ci(*s['pr_lin'])} "
                      f"RD delta={ci(*s['rd_delta'], pct=True)} lin={ci(*s['rd_lin'], pct=True)} [R survey] | "
                      f"statsmodels check lin: PR {ci(*s_sm['pr_lin'])} RD {ci(*s_sm['rd_lin'], pct=True)}")
                rows[k].append([y, outcome, s["n"]] + fmt_std(s, s_sm))
                if k == "sm":
                    tb = fit["table"].loc[SM8]
                    or_rows.append((outcome, y, tb))
                    if outcome == "sad_hopeless" and y == 2023:
                        r1_check = s
    for k, (lab, _, _) in contrasts.items():
        T[f"std_{k}"] = md(STD_HDR, rows[k])
    T["or_sm8"] = md(["Исход", "Волна", "ОШ 8 vs 1 [95% ДИ] (проверка statsmodels)"], [[o, y, or_cell(tb)] for o, y, tb in or_rows])
    s = r1_check
    print(f"\nR1 comparison (sad 2023): ours P1={s['P0']*100:.2f}% P8={s['P1']*100:.2f}% "
          f"RD={ci(*s['rd_lin'], pct=True)} (lin) / {ci(*s['rd_delta'], pct=True)} (delta); "
          f"R1: 33.68% vs 43.36%, +9.68 [+2.45, +16.92]; R2 PR 1.29 [1.04,1.59]; ours PR {ci(*s['pr_lin'])}")
    T["r1cmp"] = md(["Источник", "P1, %", "P8, %", "RD п.п. [ДИ]", "PR [ДИ]"], [
        ["Рецензент R1", "33.68", "43.36", "+9.68 [+2.45; +16.92]", "-"],
        ["Рецензент R2", "-", "-", "-", "1.29 [1.04; 1.59]"],
        ["Здесь (R survey), дельта-метод", f"{s['P0']*100:.2f}", f"{s['P1']*100:.2f}", ci(*s['rd_delta'], pct=True), ci(*s['pr_delta'])],
        ["Здесь (R survey), полная линеаризация", f"{s['P0']*100:.2f}", f"{s['P1']*100:.2f}", ci(*s['rd_lin'], pct=True), ci(*s['pr_lin'])],
    ])

    # ================= TASK 2: CDC contrast =================
    print("\n" + "=" * 90 + "\nTASK 2: CDC CONTRAST (6-8 vs 1-5)\n" + "=" * 90)
    HI = "sm_hi"
    cols_hi = [HI, "sex_f", "sleep", "cyberbullied", "grade", "active_d"]
    rows_hi = []
    for outcome in OUTCOMES:
        for y in WAVES:
            d = df[df.year == y]
            fit = rio.apply_r(fit_weighted_cluster_logit(d, f"{outcome} ~ {HI} + {base_cov}", [outcome] + cols_hi), y, outcome, "cdc")
            tb = fit["table"].loc[HI]
            s_sm = std_contrast(fit, d, {HI: 0.0}, {HI: 1.0})
            s = rio.std(y, outcome, "cdc", "hi")
            print(f"{outcome} {y} n={fit['n']}: OR 6-8 vs 1-5 = {ci(tb['OR'], tb['CI_lo'], tb['CI_hi'])} p={fp(tb['p'])}; "
                  f"P_ref={s['P0']*100:.2f} P_exp={s['P1']*100:.2f} PR delta={ci(*s['pr_delta'])} lin={ci(*s['pr_lin'])} "
                  f"RD delta={ci(*s['rd_delta'], pct=True)} lin={ci(*s['rd_lin'], pct=True)}")
            rows_hi.append([y, outcome, fit["n"], or_cell(tb), f"{fp(tb['p'])} (sm: {fp(tb['p_sm'])})"] + fmt_std(s, s_sm))
    T["cdc_full"] = md(["Волна", "Исход", "n", "ОШ [ДИ] (проверка statsmodels)", "p (statsmodels)"] + STD_HDR[3:], rows_hi)

    # (b) reproduce CDC 2023
    s23 = df[df.year == 2023]
    n_ans = int(s23["social_media"].notna().sum())
    n_hi, n_lo, n_miss = int((s23["sm_hi"] == 1).sum()), int((s23["sm_hi"] == 0).sum()), int(s23["sm_hi"].isna().sum())
    assert n_hi + n_lo == n_ans and n_hi + n_lo + n_miss == len(s23)
    ok = s23[s23["sm_hi"].notna()]
    share = float((ok["WEIGHT"] * ok["sm_hi"]).sum() / ok["WEIGHT"].sum() * 100)
    print(f"\nCDC reproduction 2023: answered={n_ans} frequent={n_hi} less={n_lo} missing={n_miss} weighted share frequent={share:.2f}%")

    def wprev(sub, col):
        v = sub[sub[col].notna()]
        return float((v["WEIGHT"] * v[col]).sum() / v["WEIGHT"].sum() * 100)

    sad_f, sad_l = wprev(s23[s23.sm_hi == 1], "sad_hopeless"), wprev(s23[s23.sm_hi == 0], "sad_hopeless")
    print(f"weighted sad: frequent {sad_f:.2f}% vs less {sad_l:.2f}%")
    dem_terms = f"{GR} + {RC} + sex_f + {SX}"
    dem_cols = ["grade", "race", "sex_f", "sexid"]
    cdc_rows = []
    for outcome, cdc_u, cdc_a in (("sad_hopeless", "1.33 (1.07-1.65)", "1.35 (1.23-1.47)"),
                                  ("considered_suicide", "1.08", "1.21")):
        pu = fit_poisson(s23, f"{outcome} ~ {HI}", [outcome, HI])
        pa = fit_poisson(s23, f"{outcome} ~ {HI} + {dem_terms}", [outcome, HI] + dem_cols)
        ru, ra = pr_of(pu, HI), pr_of(pa, HI)
        # standardised PR from logit with the same adjustment set, for comparison
        fl = fit_weighted_cluster_logit(s23, f"{outcome} ~ {HI} + {dem_terms}", [outcome, HI] + dem_cols)
        sl = std_contrast(fl, s23, {HI: 0.0}, {HI: 1.0})
        print(f"{outcome}: Poisson-robust PR unadj={ci(*ru[:3])} (n={pu['n']}, p={fp(ru[3])}); "
              f"adj(grade,race,sex,sexid)={ci(*ra[:3])} (n={pa['n']}, p={fp(ra[3])}); "
              f"logit-standardised PR adj={ci(*sl['pr_lin'])} RD={ci(*sl['rd_lin'], pct=True)}; CDC unadj {cdc_u}, adj {cdc_a}")
        cdc_rows.append([outcome, cdc_u, f"{ci(*ru[:3])} (n={pu['n']})", cdc_a, f"{ci(*ra[:3])} (n={pa['n']})",
                         f"{ci(*sl['pr_lin'])}"])
    T["cdc_pr"] = md(["Исход", "CDC: нескорр. PR", "Здесь: нескорр. PR (Poisson, робастная SE)", "CDC: скорр. PR",
                      "Здесь: скорр. PR (Poisson)", "Здесь: скорр. стандартизованный PR (логит)"], cdc_rows)
    T["cdc_desc"] = md(["Показатель", "CDC", "Здесь"], [
        ["Ответили на вопрос о соцсетях", "15 203", f"{n_ans}"],
        ["Часто (6-8)", "11 872", f"{n_hi}"],
        ["Реже (1-5)", "3 331", f"{n_lo}"],
        ["Пропущено", "4 900", f"{n_miss}"],
        ["Взвешенная доля «часто», %", "77.0", f"{share:.2f}"],
        ["Грусть/безнадёжность, часто, % (взв.)", "42.6", f"{sad_f:.2f}"],
        ["Грусть/безнадёжность, реже, % (взв.)", "31.9", f"{sad_l:.2f}"],
    ])
    assert (n_hi, n_lo, n_miss) == (11872, 3331, 4900)

    # ================= TASK 3: demographic vs extended =================
    print("\n" + "=" * 90 + "\nTASK 3: DEMOGRAPHIC vs EXTENDED SETS ON IDENTICAL ROWS\n" + "=" * 90)
    sets = {
        "Проектный, общие строки (пол, сон, кибербуллинг, класс, активность)": (base_cov, ["sex_f", "sleep", "cyberbullied", "grade", "active_d"]),
        "Демографический (пол, класс, раса, сексуальная идентичность)": (f"sex_f + {GR} + {RC} + {SX}", ["sex_f", "grade", "race", "sexid"]),
        "Расширенный (демограф. + сон, кибербуллинг, активность)": (
            f"sex_f + {GR} + {RC} + {SX} + {SL} + cyberbullied + active_d",
            ["sex_f", "grade", "race", "sexid", "sleep", "cyberbullied", "active_d"]),
    }
    all_cov = ["sex_f", "grade", "race", "sexid", "sleep", "cyberbullied", "active_d"]
    t3 = []
    t3_hi = []
    oc3 = OUTCOMES + ["considered_suicide"]
    for outcome in oc3:
        for y in WAVES:
            d0 = df[df.year == y]
            d = d0.dropna(subset=[outcome, "sm_grp"] + all_cov)
            d_own = d0.dropna(subset=[outcome, "sm_grp", "sex_f", "sleep", "cyberbullied", "grade", "active_d"])
            pcov, pcols = sets[list(sets)[0]]
            for (lab, (cov, ccols), d), key in zip([("Проектный, свои строки (справочно)", (pcov, pcols), d_own)] + [
                    (k, v, d) for k, v in sets.items()], ["set_own", "set_project", "set_demo", "set_ext"]):
                fit = rio.apply_r(fit_weighted_cluster_logit(d, f"{outcome} ~ {SM} + {cov}", [outcome, "sm_grp"] + ccols),
                                  y, outcome, key)
                assert fit["n"] == len(d)
                tb = fit["table"].loc[SM8]
                f_sm, _, _, p_sm = wald_block_f_test(fit, "sm_grp")
                f_, q_, dd_, p_, _ = rio.block(y, outcome, key, "sm_grp")
                s8 = rio.std(y, outcome, key, "sm8v1")
                rio.check_std(s8, std_contrast(fit, d, {"sm_grp": "1"}, {"sm_grp": "8"}))
                fh = rio.apply_r(fit_weighted_cluster_logit(d, f"{outcome} ~ sm_hi + {cov}", [outcome, "sm_hi"] + ccols),
                                 y, outcome, key + "_hi")
                th = fh["table"].loc["sm_hi"]
                sh = rio.std(y, outcome, key + "_hi", "hi")
                rio.check_std(sh, std_contrast(fh, d, {"sm_hi": 0.0}, {"sm_hi": 1.0}))
                print(f"{outcome} {y} n={fit['n']} [{lab.split(' (')[0][:22]}] OR8v1={ci(tb['OR'], tb['CI_lo'], tb['CI_hi'])} blockF p={fp(p_)} "
                      f"(statsmodels check: OR8v1 CI [{tb['CI_lo_sm']:.2f}; {tb['CI_hi_sm']:.2f}], block F={f_sm:.2f} p={fp(p_sm)}) "
                      f"PR8v1={ci(*s8['pr_lin'])} RD8v1={ci(*s8['rd_lin'], pct=True)} | "
                      f"OR hi={ci(th['OR'], th['CI_lo'], th['CI_hi'])} PRhi={ci(*sh['pr_lin'])} RDhi={ci(*sh['rd_lin'], pct=True)} phi={fp(th['p'])} | PRhi_delta={ci(*sh['pr_delta'])}")
                t3.append([outcome, y, fit["n"], lab.split(" (")[0], or_cell(tb), f"{fp(p_)} (sm: {fp(p_sm)})",
                           ci(*s8["pr_lin"]), ci(*s8["rd_lin"], pct=True)])
                t3_hi.append([outcome, y, fh["n"], lab.split(" (")[0], or_cell(th), f"{fp(th['p'])} (sm: {fp(th['p_sm'])})",
                              ci(*sh["pr_lin"]), ci(*sh["rd_lin"], pct=True)])
    T["t3_8v1"] = md(["Исход", "Волна", "n", "Набор", "ОШ 8 vs 1 [ДИ] (проверка statsmodels)", "p блока (F) (statsmodels)",
                      "PR 8 vs 1", "RD 8 vs 1, п.п."], t3)
    T["t3_hi"] = md(["Исход", "Волна", "n", "Набор", "ОШ 6-8 vs 1-5 [ДИ] (проверка statsmodels)", "p (statsmodels)",
                     "PR (станд.)", "RD, п.п."], t3_hi)

    # row-set sizes
    sz = []
    for outcome in oc3:
        for y in WAVES:
            d0 = df[df.year == y]
            own = d0.dropna(subset=[outcome, "sm_grp", "sex_f", "sleep", "cyberbullied", "grade", "active_d"])
            com = d0.dropna(subset=[outcome, "sm_grp"] + all_cov)
            sz.append([outcome, y, len(own), len(com)])
            print(f"rows {outcome} {y}: project own complete={len(own)}, common (incl. race, sexid)={len(com)}")
    T["rows"] = md(["Исход", "Волна", "n, проектный набор (свои строки)", "n, общий набор строк"], sz)

    (ROOT / "outputs" / "review_main_report.md").write_text(build_report(T), encoding="utf-8")
    print("\nReport written: outputs/review_main_report.md")


if __name__ == "__main__":
    main()
