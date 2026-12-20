// Training: validation curves per method, stop notes, run table.
(function () {
  const NR = window.NR;

  dash.draw('curvenote', (el) => {
    const runs = NR.rows('runs');
    if (!runs) { el.replaceChildren(); return; }
    const list = runs.filter((r) => r.method === el.dataset.method)
      .sort((a, b) => Number(a.power_dbm) - Number(b.power_dbm));
    const parts = [];
    list.forEach((r, i) => {
      if (i) parts.push(document.createTextNode('／'));
      parts.push(document.createTextNode(`${NR.signed(Number(r.power_dbm), 0)} dBm：${NR.STOP[r.stop_reason] || r.stop_reason}・`));
      const e = document.createElement('span');
      e.className = 'nr-num';
      e.dataset.source = 'runs';
      e.dataset.field = 'epochs_completed';
      e.dataset.where = 'run=' + NR.enc(r.run);
      e.textContent = r.epochs_completed;
      parts.push(e, document.createTextNode(' エポック（採用 '));
      const b = document.createElement('span');
      b.className = 'nr-num';
      b.dataset.source = 'runs';
      b.dataset.field = 'best_epoch';
      b.dataset.where = 'run=' + NR.enc(r.run);
      b.textContent = r.best_epoch;
      parts.push(b, document.createTextNode('）'));
    });
    el.replaceChildren(...parts);
  });

  dash.draw('curve', (el) => {
    const curves = NR.rows('curves');
    const runs = NR.rows('runs');
    if (!curves || !runs) { NR.message(el, NR.status(curves ? 'runs' : 'curves')); return; }
    const method = el.dataset.method;
    const meta = runs.filter((r) => r.method === method);
    const series = meta.map((r) => ({
      r,
      p: Number(r.power_dbm),
      best: Number(r.best_epoch),
      capped: String(r.budget_capped) === 'true',
      pts: curves.map((c) => ({ e: Number(c.epoch), v: NR.num(c[r.run]) })).filter((d) => d.v != null && d.v > 0),
    }));
    el.replaceChildren();
    const W = Math.max(220, el.clientWidth);
    const H = 170;
    const m = { t: 8, r: 10, b: 26, l: 44 };
    const all = series.flatMap((s) => s.pts);
    const maxE = d3.max(curves, (c) => Number(c.epoch));
    const x = d3.scaleLinear().domain([1, maxE]).range([m.l, W - m.r]);
    const ve = d3.extent(all, (d) => d.v);
    const y = d3.scaleLog().domain([Math.max(1e-3, ve[0] * 0.85), Math.min(10, ve[1] * 1.15)]).range([H - m.b, m.t]);
    const svg = d3.select(el).append('svg').attr('width', W).attr('height', H).attr('role', 'img')
      .attr('aria-label', `${meta[0] ? meta[0].label_ja : method} の検証 MSE 比の推移（0、+3、+6 dBm）`);
    svg.append('g').attr('transform', `translate(0,${H - m.b})`).call(d3.axisBottom(x).ticks(W < 300 ? 3 : 5));
    svg.append('g').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(3, '~g'));
    svg.append('line').attr('x1', x(maxE)).attr('x2', x(maxE)).attr('y1', m.t).attr('y2', H - m.b)
      .style('stroke', 'var(--cds-chart-reference)').style('stroke-dasharray', '3 3');
    const tip = NR.tip(el);
    for (const s of series) {
      const color = NR.powerColor(s.p);
      svg.append('path').datum(s.pts).attr('d', d3.line().x((d) => x(d.e)).y((d) => y(d.v)))
        .style('fill', 'none').style('stroke', color).style('stroke-width', 1.4);
      const best = s.pts.find((d) => d.e === s.best);
      if (best) svg.append('circle').attr('cx', x(best.e)).attr('cy', y(best.v)).attr('r', 3.2).style('fill', color);
      const last = s.pts[s.pts.length - 1];
      if (last && s.capped) {
        svg.append('path').attr('d', `M${x(last.e) - 4},${y(last.v) - 4}l8,8m0,-8l-8,8`).style('stroke', color).style('stroke-width', 1.6);
      }
    }
    const bis = d3.bisector((d) => d.e).left;
    svg.append('rect').attr('x', m.l).attr('y', m.t).attr('width', W - m.l - m.r).attr('height', H - m.t - m.b)
      .style('fill', 'transparent')
      .on('pointermove pointerdown', (ev) => {
        const [px, py] = d3.pointer(ev, el);
        const e = Math.round(x.invert(d3.pointer(ev)[0]));
        const lines = [`${meta[0] ? meta[0].label_ja : method}・エポック ${e}`];
        for (const s of series) {
          const i = bis(s.pts, e);
          const d = s.pts[i] && s.pts[i].e === e ? s.pts[i] : null;
          lines.push(`${NR.signed(s.p, 0)} dBm：${d ? d.v.toPrecision(4) : '（終了済み）'}${d && d.e === s.best ? '（採用）' : ''}`);
        }
        NR.showTip(el, tip, lines, px, py);
      })
      .on('pointerleave', () => NR.hideTip(tip));
  });

  dash.draw('ttable', (tb) => {
    const runs = NR.rows('runs');
    if (!runs) { tb.replaceChildren(); return; }
    const rows = runs.filter((r) => r.kind === 'learned')
      .sort((a, b) => NR.ORDER.indexOf(a.method) - NR.ORDER.indexOf(b.method) || Number(a.power_dbm) - Number(b.power_dbm));
    NR.fillTable(tb, rows, 'run', (td, r, f) => {
      if (f === 'stop_reason') {
        td.textContent = NR.fmt(r[f], 'stop');
        if (String(r.budget_capped) === 'true') td.classList.add('nr-cap');
      } else if (f === 'power_dbm') td.textContent = NR.fmt(r[f], 'power');
      else if (f === 'delta_q_db' || f === 'val_delta_q_db') td.textContent = NR.fmt(r[f], 'dq');
      else if (f === 'selected_lr') td.textContent = NR.fmt(r[f], 'lr');
      else if (f === 'wall_time_s') td.textContent = NR.fmt(r[f], 'sec');
      else if (f === 'reload_ok') td.textContent = NR.fmt(r[f], 'yesno');
      else if (f === 'epochs_completed' || f === 'best_epoch') td.textContent = NR.fmt(r[f], 'int');
      else td.textContent = r[f] == null ? '' : String(r[f]);
    });
  });
})();
