// Results: RMPS-vs-delta-Q scatter, delta-Q table, Q-vs-power chart and their legends.
(function () {
  const NR = window.NR;
  const SHAPE = { 0: d3.symbolCircle, 3: d3.symbolTriangle, 6: d3.symbolSquare };

  const fade = (method) => {
    const a = NR.active();
    return a.size === 0 || a.has(method) ? 1 : 0.18;
  };

  // Legends: hover or focus highlights, a press keeps the pick. Both charts share the picks.
  const legendButtons = () => document.querySelectorAll('#sc-legend .nr-key, #qp-legend .nr-key');
  const syncLegends = () => {
    legendButtons().forEach((b) => {
      b.setAttribute('aria-pressed', NR.state.picked.has(b.dataset.method) ? 'true' : 'false');
      b.style.opacity = fade(b.dataset.method) < 1 ? '0.55' : '1';
    });
  };
  const redraw = () => { syncLegends(); dash.draw('scatter'); dash.draw('qpower'); };
  let mouse = false;
  document.addEventListener('pointerdown', (e) => { mouse = e.pointerType === 'mouse'; }, true);
  legendButtons().forEach((b) => {
    const m = b.dataset.method;
    b.addEventListener('pointerenter', (e) => { if (e.pointerType === 'mouse') { NR.state.hover = m; redraw(); } });
    b.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse' && NR.state.hover === m) { NR.state.hover = null; redraw(); } });
    b.addEventListener('focus', () => { if (b.matches(':focus-visible')) { NR.state.hover = m; redraw(); } });
    b.addEventListener('blur', () => { if (NR.state.hover === m) { NR.state.hover = null; redraw(); } });
    b.addEventListener('click', () => {
      if (NR.state.picked.has(m)) NR.state.picked.delete(m); else NR.state.picked.add(m);
      if (!mouse) NR.state.hover = null;
      redraw();
    });
  });
  syncLegends();

  document.querySelectorAll('#sc-mode').forEach((s) => s.addEventListener('change', () => {
    NR.state.mode = s.value; dash.draw('scatter'); dash.draw('qpower'); dash.draw('qpmode');
  }));
  document.querySelectorAll('#sc-x').forEach((s) => s.addEventListener('change', () => {
    NR.state.x = s.value; dash.draw('scatter'); dash.draw('scnote');
  }));

  const label = (r) => r.label_ja;

  dash.draw('scatter', (el) => {
    const runs = NR.rows('runs');
    if (!runs) { NR.message(el, NR.status('runs')); return; }
    const raw = NR.state.mode === 'raw';
    const xk = NR.state.x === 'ex' ? 'rmps_executed_per_pol_symbol' : 'rmps_theoretical_per_pol_symbol';
    const yk = raw ? 'delta_q_raw_db' : 'delta_q_db';
    const kk = raw ? 'delta_q_kind_raw' : 'delta_q_kind';
    const ck = raw ? 'delta_q_claim_raw' : 'delta_q_claim';
    const pts = runs
      .filter((r) => NR.POWERS.includes(Number(r.power_dbm)) && r.method !== 'dsp_only')
      .map((r) => ({ r, m: r.method, p: Number(r.power_dbm), x: NR.num(r[xk]), y: Number(r[yk]), bound: r[kk] !== 'exact', claim: r[ck], fam: r.family }))
      .filter((d) => d.x != null && d.x > 0);
    el.replaceChildren();
    const W = Math.max(280, el.clientWidth);
    const H = Math.round(Math.max(340, Math.min(520, W * 0.58)));
    const m = { t: 18, r: 16, b: 46, l: 54 };
    const xe = d3.extent(pts, (d) => d.x);
    const x = d3.scaleLog().domain([10 ** Math.floor(Math.log10(xe[0])), 10 ** Math.ceil(Math.log10(xe[1]))]).range([m.l, W - m.r]);
    const ye = d3.extent(pts, (d) => d.y);
    const y = d3.scaleLinear().domain([Math.min(-0.5, ye[0]), Math.max(1, ye[1]) + 0.3]).nice().range([H - m.b, m.t]);
    const svg = d3.select(el).append('svg').attr('width', W).attr('height', H).attr('role', 'img')
      .attr('aria-label', `乗算数（対数）と ΔQ の散布図。${pts.length} 点、${raw ? '利得補正前' : '利得補正後'}。`);
    svg.append('g').attr('transform', `translate(0,${H - m.b})`)
      .call(d3.axisBottom(x).ticks(W < 520 ? 4 : 8, '~s').tickSize(-(H - m.t - m.b)));
    svg.append('g').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(6).tickSize(-(W - m.l - m.r)));
    svg.selectAll('.tick line').style('stroke', 'var(--cds-chart-grid)');
    svg.append('rect').attr('x', m.l).attr('width', W - m.l - m.r).attr('y', y(0.1)).attr('height', Math.max(1, y(-0.1) - y(0.1)))
      .style('fill', 'var(--cds-chart-muted)').style('opacity', 0.35);
    svg.append('line').attr('x1', m.l).attr('x2', W - m.r).attr('y1', y(0)).attr('y2', y(0))
      .style('stroke', 'var(--cds-chart-reference)').style('stroke-width', 1.5);
    svg.append('text').attr('x', W - m.r).attr('y', y(0) - 5).attr('text-anchor', 'end').text('0 dB（DSP のみ）');
    svg.append('text').attr('x', (m.l + W - m.r) / 2).attr('y', H - 6).attr('text-anchor', 'middle').text('乗算数 [回／偏波シンボル]（対数）');
    svg.append('text').attr('transform', `translate(14,${(m.t + H - m.b) / 2}) rotate(-90)`).attr('text-anchor', 'middle').text('ΔQ [dB]');

    const byMethod = d3.group(pts, (d) => d.m);
    for (const [method, list] of byMethod) {
      const ys = list.map((d) => y(d.y));
      svg.append('line').attr('x1', x(list[0].x)).attr('x2', x(list[0].x)).attr('y1', d3.min(ys)).attr('y2', d3.max(ys))
        .style('stroke', NR.famColor(list[0].fam)).style('stroke-width', 1).style('opacity', 0.5 * fade(method));
    }
    const tip = NR.tip(el);
    const g = svg.append('g');
    g.selectAll('path.pt').data(pts).join('path')
      .attr('transform', (d) => `translate(${x(d.x)},${y(d.y)})`)
      .attr('d', (d) => d3.symbol().type(SHAPE[d.p]).size(NR.active().has(d.m) ? 110 : 70)())
      .style('fill', (d) => (d.bound ? 'var(--color-bg)' : NR.famColor(d.fam)))
      .style('fill-opacity', (d) => (d.bound ? 1 : 0.75))
      .style('stroke', (d) => NR.famColor(d.fam)).style('stroke-width', 1.5)
      .style('opacity', (d) => fade(d.m))
      .on('pointerenter pointerdown', (ev, d) => {
        const [px, py] = d3.pointer(ev, el);
        NR.showTip(el, tip, [
          `${label(d.r)}・${NR.signed(d.p, 0)} dBm`,
          `ΔQ ${d.bound ? '≥ ' : ''}${NR.signed(d.y, 2)} dB（${raw ? '補正前' : '補正後'}・${NR.CLAIM[d.claim] || d.claim}）`,
          `乗算 ${NR.fmt(d.r.rmps_theoretical_per_pol_symbol, 'int')}（理論）／${NR.fmt(d.r.rmps_executed_per_pol_symbol, 'int')}（実装）`,
          `テスト Q ${NR.fmt(d.r[raw ? 'test_q_db_raw' : 'test_q_db'], 'q')} dB` + (raw ? '（誤り数は補正後のみ記録）' : `・誤り ${NR.fmt(d.r.bit_errors, 'int')} bit`),
          d.r.run,
        ], px, py);
      })
      .on('pointerleave', () => NR.hideTip(tip));
    // Upward ticks on lower bounds.
    g.selectAll('path.up').data(pts.filter((d) => d.bound)).join('path')
      .attr('d', (d) => `M${x(d.x)},${y(d.y) - 7}l0,-9m-3,4l3,-4l3,4`)
      .style('fill', 'none').style('stroke', (d) => NR.famColor(d.fam)).style('opacity', (d) => fade(d.m));
    // Names of highlighted methods, at their highest point.
    const act = NR.active();
    for (const [method, list] of byMethod) {
      if (!act.has(method)) continue;
      const top = list.reduce((a, b) => (b.y > a.y ? b : a));
      const t = svg.append('text').attr('x', x(top.x) + 8).attr('y', y(top.y) - 8).text(label(top.r))
        .style('fill', 'var(--color-fg)');
      const len = t.node().getComputedTextLength();
      if (x(top.x) + 8 + len > W - m.r) t.attr('x', x(top.x) - 8).attr('text-anchor', 'end');
    }
  });

  dash.draw('scnote', (el) => {
    const s = NR.rows('summary');
    if (!s || !s[0]) { el.textContent = ''; return; }
    const r = s[0];
    const shown = NR.state.x === 'ex' ? r.n_points - r.n_points_no_executed : r.n_points;
    el.textContent = `表示 ${shown} 点／対象 ${r.n_points_expected} 点（基準 4 方式と学習型 11 方式 × 3 電力、DSP のみは 0 dB の線）。` +
      (r.n_points < r.n_points_expected ? `欠測 ${r.n_points_expected - r.n_points} 点。` : '欠測なし。') +
      (NR.state.x === 'ex' && r.n_points_no_executed ? `実装の計数がない ${r.n_points_no_executed} 点（DBP）は表示していません。` : '');
  });

  dash.draw('dqtable', (tb) => {
    const rows = NR.rows('by_method');
    if (!rows) { tb.replaceChildren(); return; }
    NR.fillTable(tb, rows, 'method', (td, r, f) => {
      if (f.startsWith('dq_')) {
        const p = f.slice(3);
        td.textContent = NR.fmt(r[f], 'dq');
        if (r['bound_' + p]) td.classList.add('nr-bound');
        if (r['claim_' + p] === 'below 0.1 dB') td.classList.add('nr-small');
      } else if (f === 'rmps_th' || f === 'params') {
        td.textContent = r[f] == null ? '—' : NR.fmt(r[f], 'int');
      } else td.textContent = r[f] == null ? '' : String(r[f]);
    });
  });

  dash.draw('qpmode', (el) => {
    el.textContent = NR.state.mode === 'raw' ? '縦軸は利得補正前の Q です（散布図の切り替えと連動）。' : '縦軸は利得補正後の Q（主指標）です。散布図の切り替えと連動します。';
  });

  dash.draw('qpower', (el) => {
    const runs = NR.rows('runs');
    const link = NR.rows('link');
    if (!runs || !link) { NR.message(el, NR.status(runs ? 'link' : 'runs')); return; }
    const raw = NR.state.mode === 'raw';
    const qk = raw ? 'test_q_db_raw' : 'test_q_db';
    const bk = raw ? 'q_is_lower_bound_raw' : 'q_is_lower_bound';
    const qmin = Number((NR.find(link, 'key=zero_error_q_db') || {}).value);
    const pts = runs.map((r) => ({ r, m: r.method, p: Number(r.power_dbm), q: Number(r[qk]), bound: String(r[bk]) === 'true', fam: r.family }));
    el.replaceChildren();
    const W = Math.max(280, el.clientWidth);
    const H = Math.round(Math.max(320, Math.min(480, W * 0.52)));
    const m = { t: 16, r: 16, b: 44, l: 50 };
    const x = d3.scaleLinear().domain(d3.extent(pts, (d) => d.p)).range([m.l, W - m.r]);
    const y = d3.scaleLinear().domain([Math.floor(d3.min(pts, (d) => d.q)) - 0.5, Math.max(qmin || 0, d3.max(pts, (d) => d.q)) + 0.6]).nice().range([H - m.b, m.t]);
    const svg = d3.select(el).append('svg').attr('width', W).attr('height', H).attr('role', 'img')
      .attr('aria-label', `入射電力とテスト Q のグラフ（${raw ? '利得補正前' : '利得補正後'}）。`);
    svg.append('g').attr('transform', `translate(0,${H - m.b})`).call(d3.axisBottom(x).ticks(W < 520 ? 5 : 11).tickFormat((d) => NR.signed(d, 0)).tickSize(-(H - m.t - m.b)));
    svg.append('g').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(6).tickSize(-(W - m.l - m.r)));
    svg.selectAll('.tick line').style('stroke', 'var(--cds-chart-grid)');
    if (Number.isFinite(qmin)) {
      svg.append('line').attr('x1', m.l).attr('x2', W - m.r).attr('y1', y(qmin)).attr('y2', y(qmin))
        .style('stroke', 'var(--cds-chart-reference)').style('stroke-dasharray', '5 4');
      svg.append('text').attr('x', m.l + 6).attr('y', y(qmin) - 5).text(`誤り 0 件の下限 ${qmin.toFixed(2)} dB`);
    }
    svg.append('text').attr('x', (m.l + W - m.r) / 2).attr('y', H - 6).attr('text-anchor', 'middle').text('入射電力 [dBm]（両偏波合計）');
    svg.append('text').attr('transform', `translate(13,${(m.t + H - m.b) / 2}) rotate(-90)`).attr('text-anchor', 'middle').text('テスト Q [dB]');
    const groups = d3.group(pts, (d) => d.m);
    const act = NR.active();
    const order = NR.ORDER.filter((k) => groups.has(k));
    // Unpicked first so picked lines sit on top.
    order.sort((a, b) => (act.has(a) ? 1 : 0) - (act.has(b) ? 1 : 0));
    const tip = NR.tip(el);
    for (const method of order) {
      const list = groups.get(method).slice().sort((a, b) => a.p - b.p);
      const color = NR.famColor(list[0].fam);
      const dash_ = method === 'linear' ? '4 3' : method === 'dbp_1step_unfiltered' ? '2 2' : null;
      svg.append('path').datum(list).attr('d', d3.line().x((d) => x(d.p)).y((d) => y(d.q)))
        .style('fill', 'none').style('stroke', color).style('stroke-width', act.has(method) ? 2.5 : 1.4)
        .style('stroke-dasharray', dash_).style('opacity', fade(method));
      svg.append('g').selectAll('circle').data(list).join('circle')
        .attr('cx', (d) => x(d.p)).attr('cy', (d) => y(d.q)).attr('r', act.has(method) ? 4.5 : 3.2)
        .style('fill', (d) => (d.bound ? 'var(--color-bg)' : color)).style('stroke', color).style('stroke-width', 1.4)
        .style('opacity', fade(method))
        .on('pointerenter pointerdown', (ev, d) => {
          const [px, py] = d3.pointer(ev, el);
          NR.showTip(el, tip, [
            `${d.r.label_ja}・${NR.signed(d.p, 0)} dBm`,
            `テスト Q ${d.bound ? '≥ ' : ''}${d.q.toFixed(2)} dB（${raw ? '補正前' : '補正後'}）`,
            `ΔQ ${NR.fmt(d.r[raw ? 'delta_q_raw_db' : 'delta_q_db'], 'dq')} dB` + (raw ? '' : `・誤り ${NR.fmt(d.r.bit_errors, 'int')} / ${NR.fmt(d.r.n_bits, 'int')} bit`),
            d.r.run,
          ], px, py);
        })
        .on('pointerleave', () => NR.hideTip(tip));
    }
    for (const method of order) {
      if (!act.has(method)) continue;
      const list = groups.get(method).slice().sort((a, b) => a.p - b.p);
      const last = list[list.length - 1];
      const t = svg.append('text').attr('x', x(last.p) + 6).attr('y', y(last.q) - 6).text(last.r.label_ja).style('fill', 'var(--color-fg)');
      if (x(last.p) + 6 + t.node().getComputedTextLength() > W - m.r) t.attr('x', x(last.p) - 6).attr('text-anchor', 'end');
    }
  });
})();
