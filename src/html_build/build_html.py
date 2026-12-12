"""Rebuild outputs/report.html with interactive Plotly charts.

Text of sections is reused from the existing report.html; every static PNG figure is
replaced by a Plotly chart built in the browser from DATA (computed here from the CSV
and from the stdout of the analysis scripts).

Usage (any working directory; all paths are taken from the repo root):
    python src/html_build/build_html.py
If outputs/html_build/analysis_stdout.txt is missing, it is created by running src/analysis.py.
Inputs: outputs/data/yrbs_2023_2025.csv, outputs/html_build/analysis_stdout.txt and
src/html_build/{page.css,page.js,report_src.html}. Text edits go into report_src.html;
the generated page is outputs/report.html.
"""
import io, json, os, re, subprocess, sys
from pathlib import Path
import plotly
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'src' / 'html_build'
AN_OUT = ROOT / 'outputs' / 'html_build' / 'analysis_stdout.txt'
if not AN_OUT.exists():  # generated input: rerun the analysis once and keep its stdout
    AN_OUT.parent.mkdir(parents=True, exist_ok=True)
    out = subprocess.run([sys.executable, str(ROOT / 'src' / 'analysis.py')], check=True, capture_output=True,
                         env={**os.environ, 'PYTHONIOENCODING': 'utf-8'}).stdout
    AN_OUT.write_bytes(out)
OLD = io.open(HERE / 'report_src.html', encoding='utf-8').read()  # pre-rebuild page with the reviewed text
d = pd.read_csv(f'{ROOT}/outputs/data/yrbs_2023_2025.csv')
d['pmh_high'] = np.where(d.poor_mental_health.isna(), np.nan, (d.poor_mental_health >= 4).astype(float))
d['sm5'] = d.social_media.map(lambda v: np.nan if pd.isna(v) else 1 if v == 1 else 2 if v <= 5 else v - 3)  # 1,2(2-5),3,4,5

LAB = {
    'social_media': ['Не пользуюсь', 'Несколько раз в месяц', 'Раз в неделю', 'Несколько раз в неделю',
                     'Раз в день', 'Несколько раз в день', 'Примерно раз в час', 'Чаще раза в час'],
    'sm5': ['Не пользуюсь', 'От раза в месяц до раза в день', 'Несколько раз в день', 'Примерно раз в час', 'Чаще раза в час'],
    'sleep': ['≤ 4 ч', '5 ч', '6 ч', '7 ч', '8 ч', '9 ч', '≥ 10 ч'],
    'sex': ['Девушки', 'Юноши'],
    'cyberbullied': ['Нет', 'Да'],
    'grade': ['9 класс', '10 класс', '11 класс', '12 класс', 'Без класса'],
    'active_days': [f'{i} дн.' for i in range(8)],
    'poor_mental_health': ['Никогда', 'Редко', 'Иногда', 'Чаще всего', 'Всегда'],
    'sad_hopeless': ['Нет', 'Да'],
    'pmh_high': ['Нет', 'Да'],
}
NAME = {'social_media': 'Частота соцсетей (8 уровней)', 'sm5': 'Частота соцсетей (5 групп модели)',
        'sleep': 'Сон в школьную ночь', 'sex': 'Пол', 'cyberbullied': 'Кибербуллинг за год',
        'grade': 'Класс', 'active_days': 'Дни физической активности ≥ 60 мин',
        'poor_mental_health': 'Психическое здоровье плохое…', 'sad_hopeless': 'Грусть ≥ 2 недель',
        'pmh_high': 'Плохое психздоровье «чаще всего / всегда»'}
CODES0 = {'cyberbullied', 'sad_hopeless', 'pmh_high'}  # coded 0/1


def codes(var):
    n = len(LAB[var]);  return list(range(n)) if var in CODES0 else list(range(1, n + 1))


def wpct(t, col):
    return float(np.average(t[col], weights=t.WEIGHT) * 100)


# ---- prevalence of outcome by factor, split by wave (and by sex in 2023) ----
prev = {}
for out in ['sad_hopeless', 'pmh_high']:
    prev[out] = {}
    for f in ['social_media', 'sm5', 'sleep', 'sex', 'cyberbullied', 'grade', 'active_days']:
        res = {}
        for key, sub in [('2023', d[d.year == 2023]), ('2025', d[d.year == 2025]),
                         ('Девушки 2023', d[(d.year == 2023) & (d.sex == 1)]), ('Юноши 2023', d[(d.year == 2023) & (d.sex == 2)])]:
            s = sub.dropna(subset=[f, out]); pct, ns = [], []
            for c in codes(f):
                t = s[s[f] == c]
                pct.append(round(wpct(t, out), 2) if len(t) >= 30 else None); ns.append(int(len(t)))
            res[key] = {'pct': pct, 'n': ns}
        prev[out][f] = res

# ---- distributions ----
dist = {}
for v in ['social_media', 'sleep', 'sex', 'cyberbullied', 'grade', 'active_days', 'poor_mental_health', 'sad_hopeless']:
    dist[v] = {}
    for y in (2023, 2025):
        s = d[(d.year == y)].dropna(subset=[v]); W = s.WEIGHT.sum()
        dist[v][str(y)] = {'w': [round(float(s.loc[s[v] == c, 'WEIGHT'].sum() / W * 100), 2) for c in codes(v)],
                           'u': [round(float((s[v] == c).mean() * 100), 2) for c in codes(v)],
                           'n': [int((s[v] == c).sum()) for c in codes(v)], 'N': int(len(s))}

MISSV = ['social_media', 'sleep', 'sad_hopeless', 'poor_mental_health', 'cyberbullied', 'active_days', 'grade', 'sex']
missing = {str(y): [round(float(d.loc[d.year == y, v].isna().mean() * 100), 2) for v in MISSV] for y in (2023, 2025)}
weights = {str(y): np.round(d.loc[d.year == y, 'WEIGHT'].values, 3).tolist() for y in (2023, 2025)}
kish = {}
for y in (2023, 2025):
    w = d.loc[d.year == y, 'WEIGHT'];  kish[str(y)] = round(float(w.sum() ** 2 / (w ** 2).sum()), 1)

SPV = ['social_media', 'sleep', 'active_days', 'grade', 'sex', 'cyberbullied', 'sad_hopeless', 'poor_mental_health']
spear = {str(y): d.loc[d.year == y, SPV].corr(method='spearman').round(3).values.tolist() for y in (2023, 2025)}

# ---- self-checks against the reviewed report numbers ----
assert prev['sad_hopeless']['sm5']['2023']['pct'][0] == 31.61 and prev['sad_hopeless']['sm5']['2023']['pct'][4] == 46.80
assert prev['pmh_high']['sm5']['2023']['pct'][0] == 15.50 and prev['pmh_high']['sm5']['2023']['pct'][4] == 33.10
assert prev['sad_hopeless']['sex']['2023']['pct'] == [52.58, 27.69]
assert prev['sad_hopeless']['cyberbullied']['2023']['pct'] == [33.47, 71.52]
assert round(wpct(d[d.year == 2023].dropna(subset=['sad_hopeless']), 'sad_hopeless'), 2) == 39.72
assert round(wpct(d[d.year == 2025].dropna(subset=['sad_hopeless']), 'sad_hopeless'), 2) == 33.29
assert missing['2023'][0] == 24.37 and kish['2023'] == 7689.2, (missing['2023'][0], kish)

# ---- adjusted ORs 2023 vs 2025, parsed from analysis.py stdout ----
txt = io.open(AN_OUT, encoding='utf-8', errors='replace').read()
TERM_RU = {'SM: 2-5 vs 1 (Do not use)': 'Соцсети: от раза в месяц до раза в день', 'SM: 6 (Several/day) vs 1': 'Соцсети: несколько раз в день',
           'SM: 7 (~Once/hr) vs 1': 'Соцсети: примерно раз в час', 'SM: 8 (>Once/hr) vs 1': 'Соцсети: чаще раза в час',
           'Sleep: <=4h vs 8h': 'Сон ≤ 4 ч', 'Sleep: 5h vs 8h': 'Сон 5 ч', 'Sleep: 6h vs 8h': 'Сон 6 ч', 'Sleep: 7h vs 8h': 'Сон 7 ч',
           'Sleep: 9h vs 8h': 'Сон 9 ч', 'Sleep: >=10h vs 8h': 'Сон ≥ 10 ч', 'Cyberbullied: Yes vs No': 'Кибербуллинг',
           'Sex: Female vs Male': 'Пол: девушки', 'Active days: per +1 day/wk': 'Активность: +1 день в неделю'}
forest = {}
for key, hdr in [('sad_hopeless', 'Side-by-side 2023 vs 2025 Adjusted ORs (sad_hopeless'), ('pmh_high', 'Side-by-side 2023 vs 2025 Adjusted ORs (pmh_high')]:
    block = txt[txt.index(hdr):].split('\n')[3:16]
    rows = []
    for ln in block:
        m = re.match(r'\s*(.+?)\s*\|\s*([\d.]+) \[([\d.]+), ([\d.]+)\]\s*\|\s*([\d.]+) \[([\d.]+), ([\d.]+)\]', ln)
        assert m, ln
        rows.append([TERM_RU[m.group(1)]] + [float(x) for x in m.groups()[1:]])
    forest[key] = rows
# intervals come from R survey (outputs/r_primary/coefs.csv); the analysis.py stdout parse above is only a cross-check
co = pd.read_csv(ROOT / 'outputs' / 'r_primary' / 'coefs.csv')
co = co[co.model == 'full'].set_index(['outcome', 'wave', 'term'])
SMT, SLT = "C(sm_grp, Treatment('1'))[T.%s]", 'C(sleep, Treatment(5.0))[T.%d.0]'
FOREST_TERMS = [SMT % k for k in ('2-5', '6', '7', '8')] + [SLT % k for k in (1, 2, 3, 4, 6, 7)] + ['cyberbullied', 'sex_f', 'active_d']
for key in forest:
    r_rows = [[lab] + [round(float(co.loc[(key, y, t), c]), 2) for y in (2023, 2025) for c in ('OR', 'lo', 'hi')]
              for lab, t in zip([r[0] for r in forest[key]], FOREST_TERMS)]
    assert r_rows == forest[key], (key, r_rows, forest[key])  # analysis.py stdout already prints the R intervals
    forest[key] = r_rows

# ---- numbers from the reviewed stage reports (copied verbatim from outputs/report.md) ----
static = {
  'temporal': {'share': [0, 10, 20, 30], 'sad': [[0.8433, 0.0164], [0.9945, 0.0981], [0.9967, 0.0687], [1.0021, 0.0653]],
               'pmh': [[0.8122, 0.0171], [1.0286, 0.1380], [0.9971, 0.0814], [0.9917, 0.0707]]},
  'robust': [  # check, outcome-year, before, after
    ['Импутация (m = 20)', 'Грусть 2023', 1.65, 1.72], ['Импутация (m = 20)', 'Психздоровье 2023', 2.46, 2.55],
    ['Усечение весов 99%', 'Грусть 2023', 1.65, 1.63], ['Усечение весов 99%', 'Психздоровье 2023', 2.46, 2.42],
    ['Без поправки на сон', 'Грусть 2023', 1.65, 1.76], ['Без поправки на сон', 'Психздоровье 2023', 2.46, 2.51],
    ['Без поправки на сон', 'Грусть 2025', 1.64, 1.81], ['Без поправки на сон', 'Психздоровье 2025', 1.34, 1.51]],
  'models': {  # name, sad CV, pmh CV, sad 2025, pmh 2025
    'rows': [['Логистическая регрессия', 0.7458, 0.7053, 0.7201, 0.7002], ['Ridge (L2)', 0.7458, 0.7059, 0.7197, 0.7002],
             ['Lasso (L1)', 0.7461, 0.7052, 0.7200, 0.7002], ['ЛР + взаимодействия', 0.7370, 0.7002, 0.7146, 0.6903],
             ['Random Forest', 0.7443, 0.7043, 0.7190, 0.7008], ['HistGradientBoosting', 0.7415, 0.7077, 0.7175, 0.6969],
             ['XGBoost', 0.7465, 0.7089, 0.7184, 0.6965], ['LightGBM', 0.7465, 0.7089, 0.7201, 0.6957],
             ['Нейросеть (2 слоя, LeakyReLU)', 0.7429, 0.7016, 0.7185, 0.6966]]},
  'features': [['ЛР, 6 признаков', 0.7458, 0.7201, 0.7053, 0.7002], ['ЛР, 15 признаков', 0.8107, 0.7963, 0.7721, 0.7760],
               ['Ridge, 15', 0.8115, 0.7961, 0.7702, 0.7761], ['LightGBM, 15', 0.8125, 0.7970, 0.7733, 0.7782],
               ['Нейросеть, 15', 0.8092, 0.7937, 0.7661, 0.7743]],
  'importance': {  # B15 (LR, 15 features), 2025 permutation importance, mean and SD of AUC drop
    'sad': [['Эмоц. насилие родителей', .0479, .0028], ['Пол (девушки)', .0160, .0024], ['Сексуальная ориентация', .0159, .0022],
            ['Близость со школой', .0154, .0017], ['Сон', .0150, .0023], ['Кибербуллинг', .0101, .0017], ['Вейпинг', .0100, .0015],
            ['Травля в школе', .0069, .0011], ['Физ. насилие родителей', .0030, .0009], ['Класс', .0021, .0007],
            ['Дни активности', .0021, .0005], ['Соцсети', .0020, .0007], ['Нестабильное жильё', .0017, .0009],
            ['Родительский контроль', .0010, .0008], ['Алкоголь', .0010, .0008]],
    'pmh': [['Эмоц. насилие родителей', .0477, .0041], ['Сон', .0260, .0026], ['Сексуальная ориентация', .0210, .0034],
            ['Близость со школой', .0193, .0024], ['Пол (девушки)', .0154, .0028], ['Травля в школе', .0065, .0013],
            ['Вейпинг', .0047, .0013], ['Физ. насилие родителей', .0029, .0017], ['Класс', .0027, .0007], ['Соцсети', .0023, .0012],
            ['Кибербуллинг', .0022, .0009], ['Алкоголь', .0015, .0011], ['Нестабильное жильё', .0005, .0008],
            ['Родительский контроль', .0002, .0008], ['Дни активности', -.0001, .0000]]},
  'adjusted': [['Грусть 2023', 1.65, 1.88, 1.84], ['Психздоровье 2023', 2.46, 1.45, 1.42],
               ['Грусть 2025', 1.64, 1.59, 1.68], ['Психздоровье 2025', 1.34, 1.22, 1.26]],
}

DATA = dict(prev=prev, dist=dist, missing=missing, missv=[NAME[v] for v in MISSV], weights=weights, kish=kish,
            spear=spear, spv=[NAME[v] for v in SPV], forest=forest, lab=LAB, name=NAME, **static)

# ---------------- reuse section bodies from the old page ----------------
sections = dict(re.findall(r'<section id="(\w+)">\s*<h2>.*?</h2>\s*(.*?)</section>', OLD, flags=re.S))
assert {'summary', 'guide', 'data', 'eda', 'model', 'tests', 'transfer', 'robust', 'rcheck', 'models', 'adjsub', 'review', 'q', 'history', 'reviews', 'limits'} <= set(sections)


def fig(cid, title, note, controls=''):
    return (f'<figure class="chart"><figcaption><b>{title}</b>{controls}</figcaption>'
            f'<div class="plot" id="{cid}" role="img" aria-label="{title}"></div><p class="note">{note}</p></figure>')


def seg(group, opts):
    return '<div class="seg" data-group="%s">%s</div>' % (group, ''.join(
        '<button type="button" data-v="%s" aria-pressed="%s">%s</button>' % (v, 'true' if i == 0 else 'false', t) for i, (v, t) in enumerate(opts)))


OUT2 = seg('{g}', [('sad_hopeless', 'Грусть'), ('pmh_high', 'Психздоровье')])

guide = sections['guide']
guide = re.sub(r'<h3>Кто что делал</h3>.*?<p class="note">Агентов запускает Orca.*?</p>\s*', '', guide, flags=re.S)
guide = guide.replace('Нейросетей, бустинга и ансамблей нет: задача — объяснить связи, а не выжать точность.',
                      'Задача — объяснить связи, а не выжать точность; бустинги, лес и нейросеть проверены отдельно только для сравнения (раздел «Другие модели»).')
assert 'Кто что делал' not in guide

eda = sections['eda'] + fig('c_eda', 'Доля учеников с исходом по фактору (взвешенно)',
    'Наведите на столбец: доля, число учеников в группе. Группы меньше 30 учеников не показаны. Невзвешенные n.',
    '<div class="ctl"><label>Фактор <select id="eda_f">' + ''.join(
        f'<option value="{f}">{NAME[f]}</option>' for f in ['sm5', 'social_media', 'sleep', 'cyberbullied', 'sex', 'grade', 'active_days'])
    + '</select></label>' + OUT2.format(g='eda_o') + seg('eda_s', [('wave', '2023 и 2025'), ('sex', 'Девушки и юноши, 2023')]) + '</div>') \
  + '<h3>Распределения переменных</h3>' + fig('c_dist', 'Как распределены ответы в 2023 и 2025 годах',
    'Доля ответивших на вопрос; пропуски исключены. Взвешенные доли оценивают всех старшеклассников США, невзвешенные описывают саму выборку.',
    '<div class="ctl"><label>Переменная <select id="dist_v">' + ''.join(
        f'<option value="{v}">{NAME[v]}</option>' for v in dist) + '</select></label>'
    + seg('dist_w', [('w', 'Взвешенно'), ('u', 'Без весов')]) + '</div>') \
  + '<div class="grid2">' + fig('c_miss', 'Пропуски по переменным', 'Доля учеников без ответа. В 2023 году в 10 из 89 кластеров PSU вопрос о соцсетях не задавали.') \
  + fig('c_w', 'Распределение весов выборки', f'Шкала логарифмическая. Эффективный размер выборки по Кишу: {kish["2023"]:,} из 20 103 (2023), {kish["2025"]:,} из 10 710 (2025).'.replace(',', ' ')) + '</div>' \
  + fig('c_sp', 'Корреляции Спирмена между переменными', 'Невзвешенные, по попарно заполненным ответам. Ранговая корреляция: знак зависит от кодировки (сон: больше кода — дольше сон; пол: 1 — девушки).',
        '<div class="ctl">' + seg('sp_y', [('2023', '2023'), ('2025', '2025')]) + '</div>')

model = sections['model'] + fig('c_forest', 'Отношения шансов с поправками: 2023 против 2025',
    'Точка — ОШ, линия — 95% ДИ из R survey (линеаризация Тейлора, t, df = кластеры PSU − страты). Шкала логарифмическая, 1 — нет связи. Опорные группы: «не пользуюсь», сон 8 ч, юноши, нет кибербуллинга. Класс в модели есть, на графике не показан.',
    '<div class="ctl">' + OUT2.format(g='fo_o') + '</div>')

transfer = re.sub(r'<figure><img src="figures/09[^>]*>.*?</figure>', fig('c_temp', 'Сколько кластеров PSU 2025 года нужно, чтобы исправить калибровку',
    'O/E: наблюдаемая доля / предсказанная, 1 — точная калибровка. Пересчёт свободного члена на доле кластеров PSU 2025, проверка на остальных кластерах PSU; среднее ± SD по 50 разбиениям.'), sections['transfer'], flags=re.S)

robust = sections['robust'] + fig('c_rob', 'ОШ соцсетей «чаще раза в час» до и после проверки',
    'Серая точка — основная модель, цветная — после проверки. Все вердикты: «устойчиво»; без поправки на сон в 2025 году ОШ растёт больше чем на 10%.')

models = sections['models']
models = re.sub(r'<figure><img src="figures/10[^>]*>.*?</figure>\s*<figure><img src="figures/11[^>]*>.*?</figure>\s*<figure><img src="figures/12[^>]*>.*?</figure>',
                fig('c_models', 'Взвешенный ROC-AUC девяти моделей на 6 признаках',
                    'Синие — кросс-валидация 2023 (среднее по 15 фолдам), оранжевые — обучение на всём 2023 и проверка на 2025. Разброс между фолдами SD ≈ 0.011 больше разницы между моделями.',
                    '<div class="ctl">' + OUT2.format(g='mo_o') + '</div>'), models, flags=re.S)
models = re.sub(r'<figure><img src="figures/13[^>]*>.*?</figure>',
                fig('c_feat', '6 признаков против 15: ROC-AUC в 2023 (CV) и в 2025',
                    'Прирост дают новые признаки (+0.065 AUC), а не сложность модели.', '<div class="ctl">' + OUT2.format(g='fe_o') + '</div>')
                + fig('c_imp', 'Перестановочная важность признаков на 2025 году (ЛР, 15 признаков)',
                      'Падение ROC-AUC при случайном перемешивании признака, среднее ± SD по 30 перестановкам. Это опора модели, а не сила причинного эффекта.',
                      '<div class="ctl">' + OUT2.format(g='im_o') + '</div>'), models, flags=re.S)

adjsub = re.sub(r'<figure><img src="figures/14[^>]*>.*?</figure>', fig('c_adj', 'ОШ соцсетей «чаще раза в час»: как меняется с поправкой',
    'Базовая модель на всех строках, она же на строках модели с поправкой, и модель с поправкой на насилие в семье, ориентацию и жильё. Блок соцсетей значим во всех четырёх случаях.'), sections['adjsub'], flags=re.S)

q = re.sub(r'<p class="note">Черновик написала локальная Qwen.*?</p>', '', sections['q'], flags=re.S)
for name, s in [('transfer', transfer), ('models', models), ('adjsub', adjsub)]:
    assert '<img' not in s, name

CONCL = '''
<p class="note">Анализы, добавленные после рецензий, поисковые: множественность сравнений не поправлялась.</p>
<ol class="concl">
  <li><b>Связь есть, но она умеренная и не причинная.</b> Главная оценка — контраст CDC «часто (6–8) против реже (1–5)»: для грусти ОШ 1.47 [1.21, 1.78], +7.43 п.п. в 2023 году и ОШ 1.30, +4.85 п.п. в 2025 году (с поправками на пол, сон, кибербуллинг, класс и активность). Наши данные воспроизводят таблицу CDC (77.0%, 42.6% против 31.9%, PR 1.33 и 1.35). Вспомогательный контраст «чаще раза в час» против «не пользуюсь»: 33.68% против 43.36%, PR 1.29 [1.04, 1.59], +9.68 п.п. [+2.45, +16.92] (2023, ОШ 1.65); PR 1.34, +9.32 п.п. (2025). Он менее надёжен: группа «не пользуюсь» мала (6.5% выборки модели), оценка меняется с набором строк, а группировку выбрали после просмотра данных. Для плохого психического здоровья ОШ 2.46 в 2023 году (+14.09 п.п.), а в 2025 году 1.34 [0.93, 1.93], p = 0.11, +4.52 п.п. [−0.67, +9.72]: не значимо. Линейный тренд по 8 уровням положителен в обоих годах, но монотонного роста по уровням нет.</li>
  <li><b>Соцсети — не самая сильная связь.</b> Кибербуллинг (ОШ 4.52) и сон 4 часа и меньше (ОШ 3.93) связаны с грустью сильнее; это подтверждено формальными контрастами (p = 0.0004), хотя конкретное «во сколько раз» зависит от шкалы. Сильнее всего предсказание опирается на эмоциональное насилие со стороны родителей.</li>
  <li><b>Оценка по грусти мало меняется при большинстве проверок, но не при всех.</b> Она мало меняется при импутации пропусков и усечении весов, без поправки на сон, после расширенной поправки на насилие в семье, ориентацию и нестабильное жильё (ОШ 1.84 и 1.68), при исключении любого одного кластера (ОШ 8 от 1.54 до 1.98) и при пересчёте в R <code>survey</code>. Демографические поправки (раса, сексуальная идентичность) дают ОШ 8 против 1 2.27, добавление сна и кибербуллинга снижает его до 1.98: они могут быть медиаторами. Главной считаем оценку при равных сне и кибербуллинге, демографическую — верхним ориентиром. При сдвиге пропущенных ответов на 1–2 категории, зависящем от исхода (MNAR), блочный тест становится пограничным (p 0.04–0.07 по пяти сидам импутации), а контраст CDC и ОШ 8 против 1 остаются значимыми; контраст CDC для грусти теряет значимость только при предельном сдвиге. E-значение 1.90 (граница ДИ 1.24) означает, что умеренное неучтённое смешение могло бы объяснить связь. Контраст «8 против 1» для грусти 2023 пограничен после поправки на множественность (p = 0.012; p_Holm = 0.0526 по statsmodels-p 0.0132), блочный тест p = 0.0007 значим.</li>
  <li><b>Для плохого психического здоровья картина слабее.</b> ОШ 2.46 в 2023 году держится на малой опорной группе: на сопоставимой выборке это около 1.45. В 2025 году ОШ 1.34 [0.93, 1.93], p = 0.11: отдельный контраст незначим; блок соцсетей граничный (p = 0.043 при df = G − H и 0.061 при <code>df.residual</code>). Для мыслей о суициде устойчивой связи нет: PR 1.22 при демографических поправках и 1.12 [0.97, 1.29] при расширенных.</li>
  <li><b>Пол меняет уровень, но не связь.</b> Девушки грустят вдвое чаще (52.58% против 27.69%), а значимого различия отношения шансов для соцсетей между полами нет (p = 0.282); равенства это не доказывает (ОШ девушек / ОШ юношей = 0.89 [0.56, 1.41]). Различия по подгруппам (ЛГБ+, пережившие насилие) между годами не повторяются.</li>
  <li><b>Между 2023 и 2025 сдвинулся прежде всего уровень.</b> Доля грусти упала с 39.72% до 33.29%. Модель 2023 года по-прежнему ранжирует учеников, но завышает долю исхода (O/E 0.84); пересчёт свободного члена по 10% кластеров PSU нового года исправляет среднюю калибровку, но не наклон (для грусти 0.87 [0.81, 0.93]). Значимого изменения связей не найдено, но эквивалентность не показана; для плохого психического здоровья «8 против 1» отношение ОШ 2025/2023 равно 0.53 (90% ДИ [0.29, 0.95] исключает 1, 95% ДИ [0.26, 1.06] включает 1): возможное ослабление.</li>
  <li><b>Для предсказания важны данные, а не модель.</b> XGBoost, LightGBM, случайный лес и нейросеть не лучше логистической регрессии (AUC около 0.75; доверительные интервалы ΔAUC LightGBM − ЛР включают 0). Девять дополнительных вопросов анкеты поднимают AUC до 0.81; явной утечки не найдено, но полностью она не исключается, поэтому эта модель описательная.</li>
  <li><b>Это связь, а не причина.</b> Опрос поперечный: возможно, что подростки, которым плохо, чаще пользуются соцсетями, а часть связи могут объяснять неучтённые факторы. Чтобы проверить причинность, нужны данные, где одних и тех же подростков опрашивают несколько лет.</li>
</ol>
<p class="note">Кибербуллинг и короткий сон — более сильные маркеры, на которые стоит обратить внимание при грусти подростка, чем самооценённая частота использования соцсетей. Это маркеры, а не причины: поможет ли какое-либо вмешательство, эти данные не позволяют судить.</p>
'''

ORDER = [('guide', 'Как читать', guide), ('data', 'Данные', sections['data']), ('eda', 'Описательный анализ', eda),
         ('model', 'Модель с поправками', model), ('tests', 'Дополнительные тесты', sections['tests']),
         ('transfer', 'Перенос 2023 → 2025', transfer), ('robust', 'Устойчивость', robust), ('rcheck', 'Сверка с R', sections['rcheck']),
         ('models', 'Другие модели и признаки', models), ('adjsub', 'Поправка и подгруппы', adjsub), ('review', 'Ответ на рецензии', sections['review']), ('q', 'Ответы на вопросы', q),
         ('history', 'История изменений', sections['history']), ('reviews', 'Ревью', sections['reviews']), ('limits', 'Ограничения', sections['limits']),
         ('conclusions', 'Выводы', CONCL)]
H2 = dict(re.findall(r'<section id="(\w+)">\s*<h2>(.*?)</h2>', OLD)); H2['conclusions'] = 'К каким выводам мы пришли'; H2['eda'] = 'Описательный анализ'

kpis = re.search(r'<div class="kpis">(.*?)</div>\s*<ul>', sections['summary'], re.S).group(1)
bullets = re.search(r'(<ul>.*?</ul>)', sections['summary'], re.S).group(1)

body = ''.join(f'<section id="{sid}"><h2>{H2[sid]}</h2>\n{html}\n</section>\n' for sid, _, html in ORDER)
toc = ''.join(f'<a href="#{sid}">{t}</a>' for sid, t, _ in [('top', 'Главное', '')] + ORDER)

CSS = io.open(HERE / 'page.css', encoding='utf-8').read()
JS = io.open(HERE / 'page.js', encoding='utf-8').read()
# Inline plotly.js from the installed python package so the page works offline (no CDN)
PLOTLY_JS = (Path(plotly.__file__).parent / 'package_data' / 'plotly.min.js').read_text(encoding='utf-8')
page = f'''<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Соцсети и психическое здоровье подростков — CDC YRBS 2023 и 2025</title>
<script>{PLOTLY_JS}</script>
<style>{CSS}</style>
</head>
<body>
<div class="layout">
<aside class="toc" aria-label="Содержание"><p class="toc-h">Содержание</p>{toc}</aside>
<main>
<header id="top">
<p class="kicker">CDC Youth Risk Behavior Survey, старшеклассники США, 2023 и 2025</p>
<h1>Частые пользователи соцсетей чаще сообщают о грусти, но кибербуллинг и короткий сон связаны с ней сильнее</h1>
<p class="lead">Взвешенный анализ 30 813 анкет: оценки в ОШ и в процентных пунктах, логистическая регрессия с учётом дизайна опроса, проверки устойчивости, повторный анализ по замечаниям рецензентов, сверка с R и сравнение девяти предсказательных моделей.</p>
</header>
{fig('c_hero', 'Доля учеников с исходом по частоте соцсетей (взвешенно)', 'Кривые 2023 и 2025 почти параллельны: в 2025 году ниже уровень. Рост немонотонный; это описание, а не причинная зависимость. Наведите на точку, чтобы увидеть долю и число учеников.', '<div class="ctl">' + OUT2.format(g='hero_o') + '</div>')}
<div class="kpis">{kpis}</div>
<h2 class="sub">Главное</h2>
{bullets}
{body}
<footer>Данные: CDC YRBS 2023 и 2025, Public Domain. Код: папка <code>src/</code>, отчёты этапов: папка <code>outputs/</code>. Графики интерактивные (Plotly): наведение показывает значения, двойной клик сбрасывает масштаб.</footer>
</main>
</div>
<script>const DATA = {json.dumps(DATA, ensure_ascii=False, separators=(',', ':'))};</script>
<script>{JS}</script>
</body>
</html>'''
io.open(f'{ROOT}/outputs/report.html', 'w', encoding='utf-8', newline='\n').write(page)
print('ok', len(page), 'bytes; charts:', page.count('class="plot"'))
