"""Check that headline numbers agree across README.md, outputs/report.md and outputs/report.html.

Usage:
    python src/check_doc_numbers.py            # check the real docs, exit 1 on MISSING/CONFLICT
    python src/check_doc_numbers.py --self-test

Each fact has a canonical value taken from a script output (`src`). A value may hold several
numbers ("1.65 [1.11, 2.44]"); a doc contains the fact if it has the same numbers in a row,
separated only by short non-digit text ("[", ", ", "; ", " против ", " → ").
`dec` lets a doc round the canonical value to fewer decimals (e.g. +9.68 shown as +9.7).
`ctx` is a regex: every number found within `win` characters after a ctx match must include
the canonical value, otherwise the doc says something else there (CONFLICT).
`docs` lists which documents are expected to contain the fact: R=README, M=report.md, H=report.html.
"""
import html
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = {"R": ROOT / "README.md", "M": ROOT / "outputs/report.md", "H": ROOT / "outputs/report.html"}

RM = "outputs/review_main_report.md (stdout review_main.py)"
RR = "outputs/review_robust_out.txt"
RE = "outputs/review_extra_report.md (stdout review_extra.py)"

FACTS = [
    # id, label, canonical value, src, optional: dec, ctx, win, docs
    dict(id="n_total", label="rows 2023+2025", value="30 813", src=RM + ": Rows 30813"),
    dict(id="n_2023", label="students 2023", value="20 103", src=RR + ": TASK 6 all rows"),
    dict(id="n_2025", label="students 2025", value="10 710", src=RR + ": TASK 6 all rows"),
    dict(id="n_sad23", docs="MH", label="model n, sad 2023", value="13 351", src=RM + ": n=13351"),
    dict(id="block_F", docs="MH", label="SM block F(4,60), sad 2023", value="5.62", src="outputs/r_primary/blocks.csv: 2023 sad full sm_grp F",
         ctx=r"Блок соцсетей целиком\W*F\(4, 60\) =", win=10),
    dict(id="block_p", label="SM block p, sad 2023", value="0.0007", src="outputs/r_primary/blocks.csv: 2023 sad full sm_grp p",
         ctx=r"блочный тест (значим )?\(?p =", win=12),
    dict(id="or_sad23", label="OR 8v1 sad 2023", value="1.65 [1.12, 2.42]", src="outputs/r_primary/coefs.csv: 2023 sad full T.8"),
    dict(id="pr_sad23", label="PR 8v1 sad 2023", value="1.29 [1.04, 1.59]", src="outputs/r_primary/standardized.csv (lin)"),
    dict(id="rd_sad23", label="RD 8v1 sad 2023, pp", value="+9.68 [+2.45, +16.92]", dec=1, src="outputs/r_primary/standardized.csv (lin)"),
    dict(id="share_sad23", label="std. shares 1 vs 8, sad 2023, %", value="33.68 43.36", dec=1, src=RM + ": P_ref/P_exp"),
    dict(id="or_sad25", docs="MH", label="OR 8v1 sad 2025", value="1.64 [1.14, 2.36]", src="outputs/r_primary/coefs.csv: 2025 sad full T.8"),
    dict(id="pr_sad25", label="PR 8v1 sad 2025", value="1.34 [1.07, 1.66]", src="outputs/r_primary/standardized.csv (lin)"),
    dict(id="rd_sad25", label="RD 8v1 sad 2025, pp", value="+9.32 [+2.89, +15.76]", dec=1, src="outputs/r_primary/standardized.csv (lin)"),
    dict(id="or_pmh23", docs="MH", label="OR 8v1 pmh 2023", value="2.46 [1.31, 4.61]", src="outputs/r_primary/coefs.csv: 2023 pmh full T.8"),
    dict(id="pr_pmh23", label="PR 8v1 pmh 2023", value="1.86 [1.15, 3.02]", src="outputs/r_primary/standardized.csv (lin)"),
    dict(id="rd_pmh23", docs="MH", label="RD 8v1 pmh 2023, pp", value="+14.09 [+5.72, +22.45]", dec=1, src="outputs/r_primary/standardized.csv (lin)"),
    dict(id="or_pmh25", label="OR 8v1 pmh 2025", value="1.34 [0.93, 1.93]", src="outputs/r_primary/coefs.csv: 2025 pmh full T.8"),
    dict(id="pr_pmh25", label="PR 8v1 pmh 2025", value="1.23 [0.94, 1.60]", src="outputs/r_primary/standardized.csv (lin)"),
    dict(id="rd_pmh25", label="RD 8v1 pmh 2025, pp", value="+4.52 [-0.67, +9.72]", dec=1, src="outputs/r_primary/standardized.csv (lin)"),
    dict(id="or_cdc_sad23", label="OR CDC 6-8 v 1-5 sad 2023", value="1.47 [1.21, 1.78]", src="outputs/r_primary/coefs.csv: 2023 sad cdc sm_hi"),
    dict(id="pr_cdc_sad23", label="PR CDC sad 2023", value="1.21 [1.09, 1.35]", src="outputs/r_primary/standardized.csv (lin)"),
    dict(id="cdc_loco", label="leave-one-cluster-out CDC OR range, sad 2023", value="1.40 1.57", src=RR + ": TASK 5"),
    dict(id="rd_cdc_sad23", label="RD CDC sad 2023, pp", value="+7.43 [+3.78, +11.09]", dec=1, src="outputs/r_primary/standardized.csv (lin)"),
    dict(id="or_cdc_sad25", label="OR CDC sad 2025", value="1.30 [1.09, 1.54]", src="outputs/r_primary/coefs.csv: 2025 sad cdc sm_hi"),
    dict(id="rd_cdc_sad25", label="RD CDC sad 2025, pp", value="+4.85 [+1.72, +7.97]", dec=1, src="outputs/r_primary/standardized.csv (lin)"),
    dict(id="or_cdc_pmh23", label="OR CDC pmh 2023", value="1.66 [1.15, 2.40]", src="outputs/r_primary/coefs.csv: 2023 pmh cdc sm_hi"),
    dict(id="or_cdc_pmh25", label="OR CDC pmh 2025", value="1.20 [1.01, 1.43]", src="outputs/r_primary/coefs.csv: 2025 pmh cdc sm_hi"),
    dict(id="cdc_counts", label="CDC table: answered / frequent / less", value="15 203 / 11 872 / 3 331",
         src=RM + ": CDC reproduction 2023"),
    dict(id="cdc_frequent", label="CDC share 'frequent', %", value="76.97", dec=1, src=RM + ": share frequent=76.97%"),
    dict(id="cdc_sad", label="CDC sad: frequent vs less, %", value="42.56 31.93", dec=1, src=RM + ": weighted sad"),
    dict(id="cdc_pr", label="CDC PR unadj / adj", value="1.33 1.35", src=RM + ": Poisson-robust PR"),
    dict(id="or_cyber", docs="MH", label="OR cyberbullying sad 2023", value="4.52 [3.53, 5.78]",
         src="outputs/r_primary/coefs.csv: 2023 sad full cyberbullied"),
    dict(id="rd_cyber", label="RD cyberbullying sad 2023, pp", value="+32.14", dec=1, src="outputs/r_primary/standardized.csv (lin)"),
    dict(id="or_sleep", docs="MH", label="OR sleep <=4h v 8h sad 2023", value="3.93 [3.04, 5.09]",
         src="outputs/r_primary/coefs.csv: 2023 sad full sleep T.1.0"),
    dict(id="rd_sleep", label="RD sleep sad 2023, pp", value="+28.07", dec=1, src="outputs/r_primary/standardized.csv (lin)"),
    dict(id="int_p", label="SM x sex interaction block p, sad 2023", value="0.2819", dec=3,
         src="outputs/r_primary/blocks.csv: 2023 sad interact sm_grp:sex p"),
    dict(id="ror_sex", label="ROR SM8 x female, sad 2023", value="0.89 [0.56, 1.41]",
         src="outputs/r_primary/coefs.csv: 2023 sad interact T.8:sex_f"),
    dict(id="pr_sui_ext", label="PR CDC suicide 2023, extended set", value="1.12 [0.97, 1.29]", docs="MH",
         src="outputs/r_primary/standardized.csv: 2023 considered_suicide set_ext_hi PR (lin)"),
    dict(id="q4_p", label="Q4 contrasts cyber/sleep vs SM, p", value="0.0004",
         src="outputs/r_primary/contrasts.csv: 2023 sad cyber/sleep4 minus sm8 p", ctx=r"контраст\w* (с соцсетями значимы )?\(?p =", win=12),
    dict(id="holm", label="Holm p, 8v1 sad 2023", value="0.0526", src="outputs/extra_tests_report.md: p_Holm=0.0526",
         ctx=r"p_Holm =", win=10),
    dict(id="demo_ext", docs="MH", label="OR 8v1 sad 2023: demographic -> extended", value="2.27 1.98",
         src=RM + ": TASK 3 Демографический / Расширенный"),
    dict(id="evalue", label="E-value sad 2023 8v1 (point, CI)", value="1.90 1.24",
         src=RE + ": C3 E(point)=1.90, E(CI)=1.24"),
    dict(id="mnar_p", label="MNAR k1=-1 block p median over 5 seeds, sad 2023", value="0.0680", dec=3,
         src=RR + ": TASK 7c (iii) sad -1 +0 block p med", ctx=r"медиана p блока", win=10),
    dict(id="mnar_range", label="MNAR k1=-1 block p min-max over seeds, sad 2023", value="[0.0569, 0.0738]", dec=3,
         src=RR + ": TASK 7c (iii) sad -1 +0 [min-max]"),
    dict(id="mnar_or8", label="MNAR k1=-1/-2 OR 8v1 range over seeds, sad 2023", value="1.54 1.61",
         src=RR + ": TASK 7c (iii) per seed OR8, k1=-1 and -2"),
    dict(id="mnar_cdc", label="MNAR k1=-1/-2 CDC OR range over seeds, sad 2023", value="1.24 1.29",
         src=RR + ": TASK 7c (iii) per seed CDC, k1=-1 and -2"),
    dict(id="mnar_pmh", docs="MH", label="MNAR k0=+1 block p range over seeds, pmh 2023", value="0.0650 0.0681", dec=3,
         src=RR + ": TASK 7c (iii) pmh +0 +1 [min-max]"),
    dict(id="mnar_pmh_cdc7", docs="MH", label="MNAR k1=-7 CDC OR, pmh 2023", value="1.51 [1.04, 2.18]",
         src=RR + ": TASK 7c (iii) pmh -7 +0 CDC [CI], seed 42"),
    dict(id="n_tests", label="post-review tests: total / excl. LOCO", value="808, 312", gap=40,
         src=RR + ": NUMBER OF TESTS TOTAL: 808 (excl. LOCO refits: 312)"),
    dict(id="ipw_sad23", docs="MH", label="IPW OR 8v1 sad 2023: complete / spec A / spec B", value="1.65 1.59 1.61",
         src=RR + ": TASK 7b sad 2023 table"),
    dict(id="adj_set", docs="MH", label="OR 8v1 sad 2023 common rows: demographic vs project set", value="2.27 1.93",
         src=RM + ": TASK 3 Демографический / Проектный, общие строки"),
    dict(id="loco", docs="MH", label="leave-one-cluster-out OR 8v1 range, sad 2023", value="1.54 1.98", src=RR + ": TASK 5"),
    dict(id="ror_pmh", label="ratio of ORs 2025/2023, pmh 8v1", value="0.526", dec=2, src=RE + ": C1 ROR=0.526",
         ctx=r"отношени\w* ОШ( 2025/2023)?( равно)? (?=\d)", win=8),
    dict(id="ror_ci90", label="ROR pmh 90% CI", value="[0.29, 0.95]", src=RE + ": C1 90% CI"),
    dict(id="pmh25_df", label="pmh 2025 block p, df=G-H vs df.residual", value="0.042811 0.061135", dec=3,
         src="outputs/r_primary/blocks.csv: 2025 pmh full sm_grp p / p_resid"),
    dict(id="impute", label="MI OR 8v1 sad 2023: 1.65 -> 1.72", value="1.65 1.72",
         src="outputs/robustness_report.md: table row 1", docs="M"),
    dict(id="eda_share_1", docs="MH", label="EDA sad share, 'do not use' 2023, %", value="31.61", dec=1,
         src=RR + ": TASK 4 w.prev% level 1"),
    dict(id="eda_share_8", docs="MH", label="EDA sad share, '>1/hr' 2023, %", value="46.80", dec=1,
         src=RR + ": TASK 4 w.prev% level 8"),
    dict(id="prev_drop", label="sad prevalence 2023 -> 2025, %", value="39.72 33.29", dec=1, gap=50,
         src=RR + ": TASK 6 all rows w.outcome %"),
    dict(id="slope", docs="MH", label="calibration slope sad 2025", value="0.8685 [0.8096, 0.9274]", dec=2,
         src="outputs/temporal_report.md: Slope = 0.8685 [0.8096, 0.9274]"),
    dict(id="auc_gain", label="AUC LR 6 -> 15 features, sad CV 2023", value="0.7458 0.8107", dec=2,
         src="outputs/feature_expansion_report.md: B6 / B15 CV AUC", docs="RH"),  # report.md has the table, not the phrase
    dict(id="no_use_share", label="share of 'do not use' in model sample, %", value="6.50", dec=1,
         src="outputs/extra_tests_report.md: 6.50% (868/13351)", ctx=r"мала \(", win=6),
    dict(id="o_e", docs="MH", label="O/E of 2023 model on 2025, sad", value="0.8431", dec=2,
         src="outputs/temporal_report.md: O/E=0.8431", ctx=r"O/E(?= \d)", win=8),
    dict(id="dauc_sad", docs="MH", label="bootstrap CI dAUC LightGBM-LR, sad", value="[-0.0020, +0.0019]", src=RE + ": C2"),
    dict(id="resp_rate", label="CDC response rate 2023 / 2025, %", value="35.4 30.6",
         src="CDC (not a script output): MMWR Suppl 73(4) su7304a1 = 35.4%, MMWR Suppl 75(1) su7501a1 = 30.6%"),
]


SPACES = re.compile("[" + "".join(map(chr, (0xA0, 0x202F, 0x2009, 0x2007, 0x200A))) + "]")  # nbsp, thin spaces
MINUS = chr(0x2212)
NUM = re.compile(r"(?<![\w.])[-+]?(?<![\w.])\d{1,3}(?: \d{3})+(?![\d.])|(?<![\w.])[-+]?\d+(?:\.\d+)?")
BRACKET = re.compile(r"\[[^\]\n]*\]")
YEAR = re.compile(r"\b20[0-3]\d\b")


def normalise(text, is_html=False):
    if is_html:
        text = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", text)  # Plotly JSON lives in <script>
        text = re.sub(r"(?s)<[^>]+>", " ", text)
        text = html.unescape(text)
    text = SPACES.sub(" ", text).replace(MINUS, "-")
    # shortcut: maps every digit,digit to a decimal point, so "F(4,60)" would read as 4.60; docs write "F(4, 60)"
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    return re.sub(r"[ \t]+", " ", text)


def numbers(text):
    """(Decimal, decimals, start, end) for every number in text."""
    out = []
    for m in NUM.finditer(text):
        s = m.group().replace(" ", "")
        out.append((Decimal(s), len(s.split(".")[1]) if "." in s else 0, m.start(), m.end()))
    return out


def same(canon, got, got_dec, min_dec):
    """got equals canon, possibly rounded to got_dec >= min_dec decimals."""
    return got_dec >= min_dec and canon.quantize(Decimal(1).scaleb(-got_dec), ROUND_HALF_UP) == got


def find_value(fact, nums, text):
    """True if nums holds a run matching the fact value, joined by short non-digit text.

    Years (2023) are labels, not values, so they are skipped. For a value without a CI,
    bracketed CIs in the doc are skipped too: "2.27 [1.72, 2.99] -> 1.98" matches "2.27 1.98".
    """
    canon = numbers(fact["value"])
    gap = re.compile(r"[^\d\n]{0,%d}" % fact.get("gap", 16))
    skip_ci = "[" not in fact["value"]
    spans = [m.span() for m in BRACKET.finditer(text)] if skip_ci else []
    nums = [n for n in nums if not (n[1] == 0 and YEAR.fullmatch(str(n[0])))
            and not any(a < n[2] < b for a, b in spans)]

    def between(a, b):
        t = YEAR.sub("", text[a[3]:b[2]])
        return BRACKET.sub("", t) if skip_ci else t

    for i in range(len(nums) - len(canon) + 1):
        run = nums[i:i + len(canon)]
        if all(same(c, d, k, min(fact.get("dec", kc), kc)) for (c, kc, *_), (d, k, *_) in zip(canon, run)) \
                and all(gap.fullmatch(between(a, b)) for a, b in zip(run, run[1:])):
            return True
    return False


def check(fact, text, nums=None):
    """Return (status, snippet) for one fact in one normalised doc."""
    nums = numbers(text) if nums is None else nums
    # a reworded context would silently turn the CONFLICT guard off, so flag it
    if fact.get("ctx") and find_value(fact, nums, text) and not re.search(fact["ctx"], text):
        return "NO-CTX", ""
    for m in re.finditer(fact["ctx"], text) if fact.get("ctx") else []:
        window_end = m.end() + fact.get("win", 40)
        near = [n for n in nums if m.end() <= n[2] < window_end]
        if near and not find_value(fact, near, text):
            return "CONFLICT", text[max(0, m.start() - 60):window_end + 30].replace("\n", " ")
    return ("PRESENT", "") if find_value(fact, nums, text) else ("MISSING", "")


def self_test():
    raw = ('<p>ОШ&nbsp;1,65&thinsp;[1,11;&nbsp;2,44]</p><script>{"x": [9.99]}</script>'
           '<b>RD</b> &minus;0,73 п.п., n = 15&nbsp;203, p_Holm = 0,0526; 2,27 [1,72, 2,99] → 1,98')
    t = normalise(raw, is_html=True)
    assert "9.99" not in t and "<" not in t, t
    assert "1.65 [1.11; 2.44]" in t and "-0.73" in t and "15 203" in t, t
    assert check(dict(value="1.65 [1.11, 2.44]"), t)[0] == "PRESENT"
    assert check(dict(value="1.66 [1.11, 2.44]"), t)[0] == "MISSING"
    assert check(dict(value="15 203"), t)[0] == "PRESENT"
    assert check(dict(value="-0.729", dec=2), t)[0] == "PRESENT"  # doc may round
    assert check(dict(value="-0.729"), t)[0] == "MISSING"         # ...only if dec allows it
    assert check(dict(value="2.27 1.98"), t)[0] == "PRESENT"      # CI in between is skipped
    assert check(dict(value="0.0526", ctx=r"p_Holm ="), t)[0] == "PRESENT"
    assert check(dict(value="0.0530", ctx=r"p_Holm ="), t)[0] == "CONFLICT"
    assert check(dict(value="0.0526", ctx=r"p_Bonf ="), t)[0] == "NO-CTX"
    assert [d for d, *_ in numbers("2023-2025 и 1 040")] == [2023, 2025, 1040]
    print("self-test OK")


def main():
    if "--self-test" in sys.argv:
        return self_test()
    texts = {k: normalise(p.read_text(encoding="utf-8"), p.suffix == ".html") for k, p in DOCS.items()}
    nums = {k: numbers(t) for k, t in texts.items()}
    problems = []
    print(f"{'fact':14} {'value':26} {'README':8} {'report.md':9} {'html':8} src")
    for f in FACTS:
        cells = []
        for k in DOCS:
            status, snip = check(f, texts[k], nums[k])
            if status == "MISSING" and k not in f.get("docs", "RMH"):
                status = "-"
            elif status != "PRESENT":
                problems.append((f, k, status, snip))
            cells.append(status)
        print(f"{f['id']:14} {f['value']:26} {cells[0]:8} {cells[1]:9} {cells[2]:8} {f['src']}")
    for f, k, status, snip in problems:
        print(f"\n{status}: {f['id']} ({f['label']}) in {DOCS[k].relative_to(ROOT)}" + (f"\n  ...{snip}..." if snip else ""))
    print(f"\n{len(FACTS)} facts, {len(problems)} problems")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
