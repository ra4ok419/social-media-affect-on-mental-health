(function () {
  const st = {hero_o: 'sad_hopeless', eda_o: 'sad_hopeless', eda_s: 'wave', dist_w: 'w', sp_y: '2023',
              fo_o: 'sad_hopeless', mo_o: 'sad_hopeless', fe_o: 'sad_hopeless', im_o: 'sad_hopeless'};
  const OUTN = {sad_hopeless: 'Грусть ≥ 2 недель', pmh_high: 'Плохое психздоровье'};
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const T = () => ({ink: css('--ink'), muted: css('--muted'), grid: css('--grid'), rule: css('--rule'), bg: css('--bg'),
                    s1: css('--s1'), s2: css('--s2'), s3: css('--s3'), ref: css('--ref')});
  const CFG = {displaylogo: false, responsive: true, modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'],
               toImageButtonOptions: {format: 'png', scale: 2}};
  const fmt = (x, d = 2) => x.toFixed(d);

  function base(t, extra) {
    const ax = {gridcolor: t.grid, linecolor: t.rule, zerolinecolor: t.rule, tickfont: {color: t.muted, size: 12},
                title: {font: {color: t.muted, size: 13}}, automargin: true};
    return Object.assign({
      paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
      font: {family: '"Golos Text", system-ui, sans-serif', color: t.ink, size: 13},
      margin: {l: 10, r: 16, t: 16, b: 10}, hovermode: 'closest',
      hoverlabel: {bgcolor: t.bg, bordercolor: t.rule, font: {color: t.ink, family: '"Golos Text", system-ui, sans-serif'}},
      legend: {orientation: 'h', y: 1.08, x: 0, font: {color: t.ink}},
      xaxis: Object.assign({}, ax), yaxis: Object.assign({}, ax)
    }, extra || {});
  }
  const merge = (a, b) => { for (const k in b) a[k] = (typeof b[k] === 'object' && !Array.isArray(b[k]) && a[k]) ? Object.assign(a[k], b[k]) : b[k]; return a; };
  const draw = (id, data, lay) => Plotly.react(id, data, lay, CFG);

  // ---------- hero: outcome by social media (5 groups), 2023 vs 2025 ----------
  function hero() {
    const t = T(), o = st.hero_o, p = DATA.prev[o].sm5, x = DATA.lab.sm5;
    const tr = (k, c, sym) => ({x, y: p[k].pct, customdata: p[k].n, name: k, type: 'scatter', mode: 'lines+markers+text',
      line: {color: c, width: 2.5}, marker: {size: 10, color: c, symbol: sym, line: {color: t.bg, width: 2}},
      text: p[k].pct.map((v, i) => i === 0 || i === 4 ? fmt(v, 1) + '%' : ''), textposition: k === '2023' ? 'top center' : 'bottom center',
      textfont: {color: t.ink, size: 13},
      hovertemplate: `<b>${k}</b>, %{x}<br>${OUTN[o]}: %{y:.2f}%<br>учеников: %{customdata}<extra></extra>`});
    draw('c_hero', [tr('2023', t.s1, 'circle'), tr('2025', t.s2, 'diamond')],
      merge(base(t), {yaxis: {title: {text: 'Доля, %'}, rangemode: 'tozero', ticksuffix: '%'}, xaxis: {title: {text: 'Как часто пользуется соцсетями'}}}));
  }

  // ---------- EDA explorer ----------
  function eda() {
    const t = T(), f = document.getElementById('eda_f').value, o = st.eda_o, P = DATA.prev[o][f], x = DATA.lab[f];
    const keys = st.eda_s === 'wave' ? [['2023', t.s1, ''], ['2025', t.s2, '/']] : [['Девушки 2023', t.s1, ''], ['Юноши 2023', t.s2, '/']];
    const data = keys.map(([k, c, pat]) => ({type: 'bar', name: k, x, y: P[k].pct, customdata: P[k].n,
      marker: {color: c, line: {color: t.bg, width: 2}},
      hovertemplate: `<b>${k}</b>, %{x}<br>${OUTN[o]}: %{y:.2f}%<br>учеников: %{customdata}<extra></extra>`}));
    draw('c_eda', data, merge(base(t), {barmode: 'group', bargap: .25, yaxis: {title: {text: 'Доля, %'}, ticksuffix: '%'}, xaxis: {title: {text: DATA.name[f]}}}));
  }

  // ---------- distributions ----------
  function dist() {
    const t = T(), v = document.getElementById('dist_v').value, w = st.dist_w, D = DATA.dist[v], x = DATA.lab[v];
    const data = [['2023', t.s1, ''], ['2025', t.s2, '/']].map(([y, c, pat]) => ({type: 'bar', name: `${y} (n = ${D[y].N})`, x, y: D[y][w], customdata: D[y].n,
      marker: {color: c, line: {color: t.bg, width: 2}},
      hovertemplate: `<b>${y}</b>, %{x}<br>доля: %{y:.2f}%<br>ответов: %{customdata}<extra></extra>`}));
    draw('c_dist', data, merge(base(t), {barmode: 'group', bargap: .25, yaxis: {title: {text: w === 'w' ? 'Доля, % (взвешенно)' : 'Доля, % (без весов)'}, ticksuffix: '%'},
      xaxis: {title: {text: DATA.name[v]}}}));
  }

  function miss() {
    const t = T(), y = DATA.missv.slice().reverse();
    const data = [['2023', t.s1, ''], ['2025', t.s2, '/']].map(([k, c, pat]) => ({type: 'bar', orientation: 'h', name: k, y, x: DATA.missing[k].slice().reverse(),
      marker: {color: c, line: {color: t.bg, width: 2}},
      hovertemplate: `<b>${k}</b>, %{y}<br>пропуски: %{x:.2f}%<extra></extra>`}));
    draw('c_miss', data, merge(base(t), {barmode: 'group', bargap: .3, xaxis: {title: {text: 'Пропуски, %'}, ticksuffix: '%'}}));
  }

  function weights() {
    const t = T();
    const data = [['2023', t.s1], ['2025', t.s2]].map(([k, c]) => ({type: 'histogram', name: k, x: DATA.weights[k].map(Math.log10),
      opacity: .6, marker: {color: c, line: {color: t.bg, width: 1}}, xbins: {size: .05},
      hovertemplate: `<b>${k}</b><br>log10(вес): %{x}<br>учеников: %{y}<extra></extra>`}));
    const ticks = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20];
    draw('c_w', data, merge(base(t), {barmode: 'overlay', xaxis: {title: {text: 'Вес ученика (лог. шкала)'}, tickvals: ticks.map(Math.log10), ticktext: ticks.map(String)},
      yaxis: {title: {text: 'Учеников'}}}));
  }

  function spear() {
    const t = T(), z = DATA.spear[st.sp_y], lab = DATA.spv;
    const dark = matchMedia('(prefers-color-scheme: dark)').matches;
    const mid = dark ? '#383838' : '#efefef';
    draw('c_sp', [{type: 'heatmap', z, x: lab, y: lab, zmin: -1, zmax: 1,
      colorscale: [[0, '#0f4a96'], [.25, '#6aabf1'], [.5, mid], [.75, '#f08a8a'], [1, '#a32020']],
      text: z.map(r => r.map(v => v.toFixed(2))), texttemplate: '%{text}', textfont: {size: 11},
      xgap: 2, ygap: 2, colorbar: {thickness: 10, tickfont: {color: t.muted}},
      hovertemplate: '%{y}<br>%{x}<br>ρ = %{z:.3f}<extra></extra>'}],
      merge(base(t), {xaxis: {tickangle: -35, showgrid: false}, yaxis: {autorange: 'reversed', showgrid: false}}));
  }

  // ---------- forest 2023 vs 2025 ----------
  function forest() {
    const t = T(), rows = DATA.forest[st.fo_o].slice().reverse(), y = rows.map(r => r[0]);
    const tr = (name, i, c, sym, off) => ({type: 'scatter', mode: 'markers', orientation: 'h', name, y, x: rows.map(r => r[i]),
      error_x: {type: 'data', symmetric: false, array: rows.map(r => r[i + 2] - r[i]), arrayminus: rows.map(r => r[i] - r[i + 1]), color: c, thickness: 2, width: 0},
      marker: {color: c, size: 10, symbol: sym, line: {color: t.bg, width: 2}}, offsetgroup: name,
      customdata: rows.map(r => [r[i + 1], r[i + 2]]),
      hovertemplate: `<b>${name}</b>, %{y}<br>ОШ %{x:.2f} [%{customdata[0]:.2f}, %{customdata[1]:.2f}]<extra></extra>`});
    draw('c_forest', [tr('2023', 1, t.s1, 'circle'), tr('2025', 4, t.s2, 'diamond')],
      merge(base(t), {margin: {l: 250, r: 16, t: 16, b: 10}, scattermode: 'group', scattergap: .5, xaxis: {type: 'log', title: {text: 'Отношение шансов (лог. шкала)'}, tickvals: [0.3, 0.5, 1, 2, 3, 5]},
        shapes: [{type: 'line', x0: 1, x1: 1, yref: 'paper', y0: 0, y1: 1, line: {color: t.ref, width: 1.5, dash: 'dot'}}]}));
  }

  function temporal() {
    const t = T(), T_ = DATA.temporal, x = T_.share.map(s => s + '%');
    const tr = (k, name, c, sym) => ({type: 'scatter', mode: 'lines+markers', name, x, y: T_[k].map(r => r[0]),
      error_y: {type: 'data', array: T_[k].map(r => r[1]), color: c, thickness: 1.5, width: 4},
      line: {color: c, width: 2}, marker: {size: 10, color: c, symbol: sym, line: {color: t.bg, width: 2}},
      hovertemplate: `<b>${name}</b>, %{x} кластеров PSU 2025<br>O/E %{y:.4f} ± %{error_y.array:.4f}<extra></extra>`});
    draw('c_temp', [tr('sad', 'Грусть', t.s1, 'circle'), tr('pmh', 'Психздоровье', t.s2, 'diamond')],
      merge(base(t), {xaxis: {title: {text: 'Доля кластеров PSU 2025 года для пересчёта свободного члена'}, type: 'category'}, yaxis: {title: {text: 'O/E'}},
        shapes: [{type: 'line', y0: 1, y1: 1, xref: 'paper', x0: 0, x1: 1, line: {color: t.ref, width: 1.5, dash: 'dot'}}]}));
  }

  function robust() {
    const t = T(), R = DATA.robust.slice().reverse(), y = R.map(r => r[0] + ', ' + r[1].toLowerCase());
    const lines = R.map((r, i) => ({type: 'scatter', mode: 'lines', x: [r[2], r[3]], y: [y[i], y[i]], line: {color: t.rule, width: 3}, hoverinfo: 'skip', showlegend: false}));
    draw('c_rob', lines.concat([
      {type: 'scatter', mode: 'markers', name: 'Основная модель', x: R.map(r => r[2]), y, marker: {color: t.ref, size: 10, line: {color: t.bg, width: 2}},
       hovertemplate: '%{y}<br>было: ОШ %{x:.2f}<extra></extra>'},
      {type: 'scatter', mode: 'markers', name: 'После проверки', x: R.map(r => r[3]), y, marker: {color: t.s1, size: 11, line: {color: t.bg, width: 2}},
       customdata: R.map(r => ((r[3] / r[2] - 1) * 100).toFixed(1)), hovertemplate: '%{y}<br>стало: ОШ %{x:.2f} (%{customdata}%)<extra></extra>'}]),
      merge(base(t), {margin: {l: 290, r: 16, t: 30, b: 10}, xaxis: {title: {text: 'ОШ соцсетей «чаще раза в час» против «не пользуюсь»'}}}));
  }

  function models() {
    const t = T(), o = st.mo_o === 'sad_hopeless' ? 0 : 1, R = DATA.models.rows.slice().reverse(), y = R.map(r => r[0]);
    const tr = (name, i, c, sym) => ({type: 'scatter', mode: 'markers', name, y, x: R.map(r => r[i]),
      marker: {color: c, size: 12, symbol: sym, line: {color: t.bg, width: 2}}, hovertemplate: `<b>${name}</b>, %{y}<br>ROC-AUC %{x:.4f}<extra></extra>`});
    const lr = DATA.models.rows[0][1 + o];
    draw('c_models', [tr('CV 2023', 1 + o, t.s1, 'circle'), tr('Проверка на 2025', 3 + o, t.s2, 'diamond')],
      merge(base(t), {margin: {l: 230, r: 16, t: 30, b: 10}, xaxis: {title: {text: 'Взвешенный ROC-AUC'}},
        shapes: [{type: 'rect', x0: lr, x1: lr + 0.01, yref: 'paper', y0: 0, y1: 1, fillcolor: t.grid, line: {width: 0}, layer: 'below'}],
        annotations: [{x: lr + 0.005, y: 1.0, yref: 'paper', yanchor: 'bottom', text: 'порог «лучше ЛР»: +0.01', showarrow: false, font: {color: t.muted, size: 12}}]}));
  }

  function features() {
    const t = T(), o = st.fe_o === 'sad_hopeless' ? 0 : 2, R = DATA.features.slice().reverse(), y = R.map(r => r[0]);
    const tr = (name, i, c, sym) => ({type: 'scatter', mode: 'markers+text', name, y, x: R.map(r => r[i]), text: R.map(r => r[i].toFixed(3)),
      textposition: i === 1 + o ? 'top center' : 'bottom center', textfont: {size: 11, color: t.muted},
      marker: {color: c, size: 12, symbol: sym, line: {color: t.bg, width: 2}}, hovertemplate: `<b>${name}</b>, %{y}<br>ROC-AUC %{x:.4f}<extra></extra>`});
    draw('c_feat', [tr('CV 2023', 1 + o, t.s1, 'circle'), tr('Проверка на 2025', 2 + o, t.s2, 'diamond')],
      merge(base(t), {margin: {l: 150, r: 16, t: 30, b: 10}, xaxis: {title: {text: 'Взвешенный ROC-AUC'}}}));
  }

  function importance() {
    const t = T(), R = DATA.importance[st.im_o === 'sad_hopeless' ? 'sad' : 'pmh'].slice().reverse();
    const base6 = new Set(['Пол (девушки)', 'Сон', 'Кибербуллинг', 'Класс', 'Дни активности', 'Соцсети']);
    draw('c_imp', [{type: 'bar', orientation: 'h', y: R.map(r => r[0]), x: R.map(r => r[1]),
      error_x: {type: 'data', array: R.map(r => r[2]), color: t.muted, thickness: 1.2, width: 3},
      marker: {color: R.map(r => r[0] === 'Соцсети' ? t.s2 : base6.has(r[0]) ? t.s1 : t.s3), line: {color: t.bg, width: 1}},
      customdata: R.map(r => base6.has(r[0]) ? 'базовый признак' : 'новый признак'),
      hovertemplate: '%{y} (%{customdata})<br>падение AUC: %{x:.4f}<extra></extra>', showlegend: false}],
      merge(base(t), {margin: {l: 190, r: 16, t: 16, b: 10}, xaxis: {title: {text: 'Падение ROC-AUC при перемешивании'}}, bargap: .3,
        annotations: [{xref: 'paper', yref: 'paper', x: 1, y: 0, xanchor: 'right', yanchor: 'bottom', align: 'right', showarrow: false,
          font: {size: 12, color: t.muted}, text: '<span style="color:' + t.s1 + '">■</span> базовые 6 · <span style="color:' + t.s3 + '">■</span> новые 9 · <span style="color:' + t.s2 + '">■</span> соцсети'}]}));
  }

  function adjusted() {
    const t = T(), R = DATA.adjusted.slice().reverse(), y = R.map(r => r[0]);
    const tr = (name, i, c, sym) => ({type: 'scatter', mode: 'markers', name, y, x: R.map(r => r[i]),
      marker: {color: c, size: 12, symbol: sym, line: {color: t.bg, width: 2}}, hovertemplate: `<b>${name}</b><br>%{y}: ОШ %{x:.2f}<extra></extra>`});
    draw('c_adj', [tr('Базовая, все строки', 1, t.ref, 'circle-open'), tr('Базовая, те же строки', 2, t.s1, 'circle'), tr('С поправкой', 3, t.s2, 'diamond')],
      merge(base(t), {margin: {l: 150, r: 16, t: 40, b: 10}, xaxis: {type: 'log', title: {text: 'ОШ соцсетей «чаще раза в час» (лог. шкала)'}, tickvals: [1, 1.25, 1.5, 2, 2.5]},
        shapes: [{type: 'line', x0: 1, x1: 1, yref: 'paper', y0: 0, y1: 1, line: {color: t.ref, width: 1.5, dash: 'dot'}}]}));
  }

  // right-align the header of every column whose cells are all numeric (class "n")
  document.querySelectorAll('table').forEach(tb => {
    const rows = Array.from(tb.rows), head = rows.find(r => r.querySelector('th'));
    if (!head) return;
    Array.from(head.cells).forEach((th, i) => {
      const cells = rows.filter(r => r !== head && r.cells.length === head.cells.length).map(r => r.cells[i]);
      if (cells.length && cells.every(c => c.classList.contains('n'))) th.classList.add('n');
    });
  });

  const R = {hero_o: hero, eda_o: eda, eda_s: eda, dist_w: dist, sp_y: spear, fo_o: forest, mo_o: models, fe_o: features, im_o: importance};
  const ALL = [hero, eda, dist, miss, weights, spear, forest, temporal, robust, models, features, importance, adjusted];
  function renderAll() { ALL.forEach(f => { try { f(); } catch (e) { console.error(f.name, e); } }); }

  document.querySelectorAll('.seg').forEach(g => g.addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    g.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
    st[g.dataset.group] = b.dataset.v; R[g.dataset.group]();
  }));
  document.getElementById('eda_f').addEventListener('change', eda);
  document.getElementById('dist_v').addEventListener('change', dist);
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', renderAll);

  // highlight the current section in the table of contents
  const links = Array.from(document.querySelectorAll('.toc a'));
  const io = new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting) links.forEach(a => a.classList.toggle('on', a.getAttribute('href') === '#' + e.target.id));
  }), {rootMargin: '-20% 0px -70% 0px'});
  document.querySelectorAll('header[id], section[id]').forEach(s => io.observe(s));

  if (window.Plotly) { renderAll(); if (document.fonts) document.fonts.ready.then(renderAll); }  // redraw once web fonts are ready so label margins fit
  else document.querySelectorAll('.plot').forEach(p => p.innerHTML = '<p class="note">Графики не загрузились: встроенная библиотека Plotly не загрузилась.</p>');
})();
