// Link section: DSP list, distance profile, parameter tables.
(function () {
  const NR = window.NR;

  dash.draw('dsplist', (el) => {
    const rows = NR.rows('dsp_chain');
    if (!rows) { el.replaceChildren(); return; }
    el.replaceChildren(...rows.filter((r) => r.key !== 'frontend').map((r) => {
      const li = document.createElement('li');
      const s = document.createElement('span');
      s.dataset.source = 'dsp_chain';
      s.dataset.field = 'label_ja';
      s.dataset.where = 'key=' + NR.enc(r.key);
      s.textContent = r.label_ja;
      li.appendChild(s);
      return li;
    }));
  });

  // Fill a table body from rows, one cell per header with data-field.
  NR.fillTable = (tb, rows, keyField, cell) => {
    const table = tb.closest('table');
    const ths = [...table.querySelectorAll('thead th')];
    tb.replaceChildren(...rows.map((r) => {
      const tr = document.createElement('tr');
      tr.dataset.key = NR.enc(r[keyField]);
      for (const th of ths) {
        const td = document.createElement('td');
        const f = th.dataset.field;
        if (th.classList.contains('r')) td.classList.add('r', 'nr-num');
        if (f === 'source') td.classList.add('nr-src');
        if (cell) cell(td, r, f); else td.textContent = NR.fmt(r[f], 'text');
        tr.appendChild(td);
      }
      return tr;
    }));
  };

  const paramCell = (td, r, f) => {
    if (f === 'value') td.textContent = NR.fmt(r.value, 'param');
    else td.textContent = r[f] == null || r[f] === '' ? '' : String(r[f]);
  };

  dash.draw('ptable', (tb) => {
    const rows = NR.rows('link');
    if (!rows) { tb.replaceChildren(); return; }
    NR.fillTable(tb, rows.filter((r) => r.group === tb.dataset.group), 'key', paramCell);
  });

  dash.draw('prtable', (tb) => {
    const rows = NR.rows('protocol');
    if (!rows) { tb.replaceChildren(); return; }
    NR.fillTable(tb, rows, 'key', paramCell);
  });

  dash.draw('dsptable', (tb) => {
    const rows = NR.rows('dsp_chain');
    if (!rows) { tb.replaceChildren(); return; }
    NR.fillTable(tb, rows, 'key');
  });

  dash.draw('mtable', (tb) => {
    const rows = NR.rows('models');
    if (!rows) { tb.replaceChildren(); return; }
    const intField = new Set(['params', 'rmps_theoretical_per_pol_symbol', 'rmps_executed_per_pol_symbol', 'context_left', 'context_out', 'context_right', 'lookahead_positions']);
    NR.fillTable(tb, rows, 'method', (td, r, f) => {
      if (intField.has(f)) td.textContent = r[f] === '' ? '—' : NR.fmt(r[f], 'int');
      else td.textContent = r[f] == null ? '' : String(r[f]);
    });
  });

  // Signal power, accumulated dispersion and nonlinear phase along the link.
  dash.draw('profile', (el) => {
    const rows = NR.rows('link_profile');
    if (!rows) { NR.message(el, NR.status('link_profile')); return; }
    const data = rows.map((r) => ({
      z: Number(r.distance_km), point: r.point, span: Number(r.span),
      disp: Number(r.dispersion_ps_per_nm),
      p: Object.fromEntries(NR.POWERS.map((q) => [q, Number(r[`power_${q}_dbm`])])),
      phi: Object.fromEntries(NR.POWERS.map((q) => [q, Number(r[`nonlinear_phase_${q}_rad`])])),
    }));
    el.replaceChildren();
    const W = Math.max(280, el.clientWidth);
    const panelH = 130, gap = 28;
    const m = { t: 10, r: 14, b: 40, l: 64 };
    const H = m.t + panelH * 3 + gap * 2 + m.b;
    const x = d3.scaleLinear().domain(d3.extent(data, (d) => d.z)).range([m.l, W - m.r]);
    const svg = d3.select(el).append('svg').attr('width', W).attr('height', H)
      .attr('role', 'img')
      .attr('aria-label', '距離に沿った信号電力、累積分散、累積非線形位相のグラフ。入射電力 0、+3、+6 dBm。');
    const panels = [
      { key: 'p', label: '信号電力 [dBm]', ext: [d3.min(data, (d) => d.p[0]) - 1, d3.max(data, (d) => d.p[6]) + 1], per: true },
      { key: 'disp', label: '累積分散 [ps/nm]', ext: [0, d3.max(data, (d) => d.disp)], per: false },
      { key: 'phi', label: '累積非線形位相 [rad]', ext: [0, d3.max(data, (d) => d.phi[6])], per: true },
    ];
    const ys = [];
    const xTicks = W < 500 ? 4 : 8;
    panels.forEach((pn, i) => {
      const top = m.t + i * (panelH + gap);
      const y = d3.scaleLinear().domain(pn.ext).nice().range([top + panelH, top]);
      ys.push(y);
      const g = svg.append('g');
      // EDFA positions
      g.selectAll('line.edfa').data(data.filter((d) => d.point === 'pre_edfa')).join('line')
        .attr('x1', (d) => x(d.z)).attr('x2', (d) => x(d.z)).attr('y1', top).attr('y2', top + panelH)
        .style('stroke', 'var(--cds-chart-grid)').style('stroke-dasharray', '2 3');
      g.append('g').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(4, pn.key === 'disp' ? '~s' : '~g'));
      g.append('g').attr('transform', `translate(0,${top + panelH})`).call(d3.axisBottom(x).ticks(xTicks).tickFormat(i === 2 ? (d) => d : () => ''));
      g.append('text').attr('x', m.l + 6).attr('y', top + 12).text(pn.label);
      const line = (sel) => d3.line().x((d) => x(d.z)).y((d) => y(sel(d)));
      if (pn.per) {
        NR.POWERS.forEach((q) => {
          g.append('path').datum(data).attr('d', line((d) => d[pn.key][q]))
            .style('fill', 'none').style('stroke', NR.powerColor(q)).style('stroke-width', 1.5);
        });
      } else {
        g.append('path').datum(data).attr('d', line((d) => d.disp))
          .style('fill', 'none').style('stroke', 'var(--color-fg-muted)').style('stroke-width', 1.5);
      }
    });
    svg.append('text').attr('x', (m.l + W - m.r) / 2).attr('y', H - 6).attr('text-anchor', 'middle').text('送信点からの距離 [km]（点線は EDFA の位置）');

    const tip = NR.tip(el);
    const cursor = svg.append('line').style('stroke', 'var(--cds-chart-reference)').attr('y1', m.t).attr('y2', H - m.b).attr('visibility', 'hidden');
    const bis = d3.bisector((d) => d.z).left;
    svg.append('rect').attr('x', m.l).attr('y', m.t).attr('width', W - m.l - m.r).attr('height', H - m.t - m.b)
      .style('fill', 'transparent')
      .on('pointermove pointerdown', (ev) => {
        const [px, py] = d3.pointer(ev, el);
        const z = x.invert(d3.pointer(ev)[0]);
        let i = Math.min(data.length - 1, Math.max(0, bis(data, z)));
        if (i > 0 && Math.abs(data[i - 1].z - z) < Math.abs(data[i].z - z)) i -= 1;
        const d = data[i];
        cursor.attr('x1', x(d.z)).attr('x2', x(d.z)).attr('visibility', 'visible');
        const where = d.point === 'pre_edfa' ? '（EDFA 直前）' : d.point === 'post_edfa' ? '（EDFA 直後）' : '';
        NR.showTip(el, tip, [
          `${d.z.toLocaleString('en-US')} km・スパン ${d.span}${where}`,
          `信号電力 ${NR.POWERS.map((q) => `${NR.signed(q, 0)}: ${d.p[q].toFixed(1)}`).join(' / ')} dBm`,
          `累積分散 ${Math.round(d.disp).toLocaleString('en-US')} ps/nm`,
          `累積非線形位相 ${NR.POWERS.map((q) => `${NR.signed(q, 0)}: ${d.phi[q].toFixed(3)}`).join(' / ')} rad`,
        ], px, py);
      })
      .on('pointerleave', () => { NR.hideTip(tip); cursor.attr('visibility', 'hidden'); });
  });
})();
