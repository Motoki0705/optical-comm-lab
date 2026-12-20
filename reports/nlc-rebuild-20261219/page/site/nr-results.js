// Chapter 3 drawings: ΔQ overview, ranking by power (animated), RMPS–ΔQ scatter, Q vs launch power.
(function () {
  const NR = window.NR;
  const SHAPE = { 0: d3.symbolCircle, 3: d3.symbolTriangle, 6: d3.symbolSquare };
  NR.view = NR.view || { mode: 'corr', x: 'th', scPick: '', qpPick: '' };

  // Controls outside drawings only listen.
  const bind = (sel, key, draws) => document.querySelectorAll(sel).forEach((s) => s.addEventListener('change', () => {
    NR.view[key] = s.value;
    draws.forEach((d) => dash.draw(d));
  }));
  bind('#sc-mode', 'mode', ['scatter']);
  bind('#sc-x', 'x', ['scatter', 'scnote']);
  bind('#sc-pick', 'scPick', ['scatter']);
  bind('#qp-pick', 'qpPick', ['qpower']);

  // ---------- Overview table ----------
  dash.draw('heat', (tb) => {
    const rows = NR.rows('by_method');
    if (!rows) { tb.replaceChildren(); return; }
    const list = rows.filter((r) => r.method !== 'dsp_only')
      .map((r) => ({ ...r, group_ja: r.kind === 'learned' ? '学習型（論文由来の 11 方式）' : '基準方式（学習なし）' }));
    NR.fillTable(tb, list, 'method', (td, r, f) => {
      if (f === 'label_ja') {
        const s = document.createElement('span');
        s.className = 'nr-name';
        const sw = document.createElement('span');
        sw.className = 'nr-sw';
        sw.style.background = NR.famColor(r.family);
        s.append(sw, document.createTextNode(r.label_ja));
        td.appendChild(s);
      } else if (f && f.startsWith('dq_')) {
        const p = f.slice(3);
        const v = r[f];
        td.classList.add('nr-h');
        td.textContent = NR.fmt(v, 'dq');
        const c = NR.binColor(NR.dqBin(v));
        td.style.background = c.bg;
        td.style.color = c.fg;
        if (r['bound_' + p]) td.classList.add('nr-bound');
        if (r['claim_' + p] === 'below 0.1 dB') td.classList.add('nr-small');
      } else if (f === 'rmps_th') {
        td.textContent = r[f] == null ? '—' : NR.fmt(r[f], 'int');
      } else td.textContent = r[f] == null ? '' : String(r[f]);
    }, 'group_ja');
  });

  // ---------- Ranking by power, animated ----------
  const raceRows = (runs) => {
    const by = new Map();
    for (const r of runs) {
      const p = Number(r.power_dbm);
      if (!NR.POWERS.includes(p) || r.method === 'dsp_only') continue;
      if (!by.has(r.method)) by.set(r.method, { method: r.method, label: r.label_ja, fam: r.family, kind: r.kind, v: {}, bound: {}, claim: {} });
      const m = by.get(r.method);
      m.v[p] = Number(r.delta_q_db);
      m.bound[p] = r.delta_q_kind !== 'exact';
      m.claim[p] = r.delta_q_claim;
    }
    return [...by.values()];
  };

  const buildRace = (el, st) => {
    const runs = NR.rows('runs');
    if (!runs) { NR.message(el, NR.status('runs')); st.parts = null; return; }
    const list = raceRows(runs);
    el.replaceChildren();
    const W = Math.max(300, el.clientWidth);
    const rowH = 27;
    const H = list.length * rowH + 74;
    const svg = d3.select(el).append('svg').attr('width', W).attr('height', H).attr('role', 'img');
    // Label column from the widest name.
    const probe = svg.append('text').style('font-size', 'var(--cds-font-size-caption)');
    let lw = 0;
    for (const d of list) { probe.text(d.label); lw = Math.max(lw, probe.node().getComputedTextLength()); }
    probe.remove();
    const m = { t: 30, r: 64, b: 44, l: Math.min(W * 0.45, Math.max(90, lw + 14)) };
    const plotB = m.t + list.length * rowH;
    const all = list.flatMap((d) => NR.POWERS.map((p) => d.v[p]).filter(Number.isFinite));
    const x = d3.scaleLinear().domain([Math.min(-0.5, d3.min(all)), d3.max(all)]).nice().range([m.l, W - m.r]);
    svg.append('g').attr('transform', `translate(0,${plotB + 4})`).call(d3.axisBottom(x).ticks(W < 520 ? 4 : 8).tickSize(-(plotB - m.t + 8)));
    svg.append('rect').attr('x', x(-0.1)).attr('width', Math.max(1, x(0.1) - x(-0.1))).attr('y', m.t - 4).attr('height', plotB - m.t + 8)
      .style('fill', 'var(--cds-chart-muted)').style('opacity', 0.35);
    svg.append('line').attr('x1', x(0)).attr('x2', x(0)).attr('y1', m.t - 4).attr('y2', plotB + 4).style('stroke', 'var(--cds-chart-reference)').style('stroke-width', 1.5);
    const title = svg.append('text').attr('x', W - 4).attr('y', 16).attr('text-anchor', 'end')
      .style('font-size', 'var(--cds-font-size-heading)').style('font-weight', 'var(--cds-font-weight-medium)');
    svg.append('text').attr('x', m.l).attr('y', H - 6).attr('class', 'nr-svg-muted').text('ΔQ [dB]（利得補正後、0 の線が共通 DSP のみ）');
    const rows = svg.append('g').selectAll('g.row').data(list, (d) => d.method).join('g').attr('class', 'row');
    rows.append('text').attr('class', 'lab').attr('x', m.l - 8).attr('y', rowH / 2).attr('dy', '0.35em').attr('text-anchor', 'end').text((d) => d.label);
    rows.append('rect').attr('class', 'bar').attr('y', 4).attr('height', rowH - 8).attr('rx', 4).style('fill', (d) => NR.famColor(d.fam));
    rows.append('text').attr('class', 'val').attr('y', rowH / 2).attr('dy', '0.35em').style('font-variant-numeric', 'tabular-nums');
    const tip = NR.tip(el);
    rows.on('pointerenter pointerdown', (ev, d) => {
      const [px, py] = d3.pointer(ev, el);
      const p = st.power;
      NR.showTip(el, tip, [
        `${d.label}・${NR.signed(p, 0)} dBm`,
        `ΔQ ${d.bound[p] ? '≥ ' : ''}${NR.signed(d.v[p], 2)} dB（${NR.CLAIM[d.claim[p]] || d.claim[p]}）`,
        `0／+3／+6 dBm：${NR.POWERS.map((q) => NR.signed(d.v[q], 2)).join('／')} dB`,
      ], px, py);
    }).on('pointerleave', () => NR.hideTip(tip));
    st.parts = { rows, x, rowH, m, title, svg, list };
    st.show(st.power, false);
  };

  dash.draw('race', {
    mount(el) {
      const card = el.closest('.nr-card') || document;
      const btn = card.querySelector('[data-ctl="race-play"]');
      const pbtns = [...card.querySelectorAll('[data-ctl="race-power"]')];
      const st = { power: 3, playing: false, timer: 0, parts: null };
      st.show = (p, animate) => {
        st.power = p;
        pbtns.forEach((b) => b.setAttribute('aria-pressed', Number(b.dataset.power) === p ? 'true' : 'false'));
        const P = st.parts;
        if (!P) return;
        const order = [...P.list].sort((a, b) => b.v[p] - a.v[p]);
        const rank = new Map(order.map((d, i) => [d.method, i]));
        const dur = animate && !NR.reduced() ? 750 : 0;
        // Without motion, set the end state at once (a transition waits for a frame, which a hidden tab never gives).
        const t = dur ? d3.transition().duration(dur).ease(d3.easeCubicOut) : null;
        const go = (sel) => (t ? sel.transition(t) : sel);
        go(P.rows).attr('transform', (d) => `translate(0,${P.m.t + rank.get(d.method) * P.rowH})`);
        go(P.rows.select('rect.bar'))
          .attr('x', (d) => P.x(Math.min(0, d.v[p])))
          .attr('width', (d) => Math.max(1, Math.abs(P.x(d.v[p]) - P.x(0))))
          .style('fill-opacity', (d) => (d.claim[p] === 'below 0.1 dB' ? 0.35 : 1));
        go(P.rows.select('text.val').text((d) => `${d.bound[p] ? '≥ ' : ''}${NR.signed(d.v[p], 2)}`))
          .attr('x', (d) => Math.max(P.x(d.v[p]), P.x(0)) + 6);
        P.title.text(`${NR.signed(p, 0)} dBm`);
        P.svg.attr('aria-label', `${NR.signed(p, 0)} dBm での ΔQ の順位。1 位は ${order[0].label}（${NR.signed(order[0].v[p], 2)} dB）。`);
      };
      const stop = () => { st.playing = false; clearTimeout(st.timer); NR.setPlaying(btn, false); };
      const play = () => {
        st.playing = true;
        NR.setPlaying(btn, true);
        const seq = NR.POWERS.slice();
        let i = 0;
        const next = () => {
          if (!st.playing) return;
          st.show(seq[i], true);
          i += 1;
          if (i >= seq.length) { st.timer = setTimeout(stop, 900); return; }
          st.timer = setTimeout(next, 1900);
        };
        next();
      };
      const onBtn = () => (st.playing ? stop() : play());
      const onPower = (ev) => { stop(); st.show(Number(ev.currentTarget.dataset.power), true); };
      if (btn) { btn.addEventListener('click', onBtn); if (NR.reduced()) btn.hidden = true; }
      pbtns.forEach((b) => b.addEventListener('click', onPower));
      st.cleanup = () => {
        stop();
        if (btn) btn.removeEventListener('click', onBtn);
        pbtns.forEach((b) => b.removeEventListener('click', onPower));
      };
      return st;
    },
    update(el, st) { buildRace(el, st); },
    unmount(el, st) { if (st && st.cleanup) st.cleanup(); },
  });

  // ---------- RMPS vs ΔQ ----------
  dash.draw('scatter', (el) => {
    const runs = NR.rows('runs');
    if (!runs) { NR.message(el, NR.status('runs')); return; }
    const raw = NR.view.mode === 'raw';
    const xk = NR.view.x === 'ex' ? 'rmps_executed_per_pol_symbol' : 'rmps_theoretical_per_pol_symbol';
    const yk = raw ? 'delta_q_raw_db' : 'delta_q_db';
    const kk = raw ? 'delta_q_kind_raw' : 'delta_q_kind';
    const ck = raw ? 'delta_q_claim_raw' : 'delta_q_claim';
    const pick = NR.view.scPick;
    const pts = runs
      .filter((r) => NR.POWERS.includes(Number(r.power_dbm)) && r.method !== 'dsp_only')
      .map((r) => ({ r, m: r.method, p: Number(r.power_dbm), x: NR.num(r[xk]), y: Number(r[yk]), bound: r[kk] !== 'exact', claim: r[ck], fam: r.family }))
      .filter((d) => d.x != null && d.x > 0);
    el.replaceChildren();
    const W = Math.max(300, el.clientWidth);
    const H = Math.round(Math.max(360, Math.min(540, W * 0.58)));
    const m = { t: 16, r: 18, b: 46, l: 52 };
    const x = d3.scaleLog().domain([100, 1e8]).range([m.l, W - m.r]);
    const ye = d3.extent(pts, (d) => d.y);
    const y = d3.scaleLinear().domain([Math.min(-0.5, ye[0]), Math.max(1, ye[1]) + 0.4]).nice().range([H - m.b, m.t]);
    const svg = d3.select(el).append('svg').attr('width', W).attr('height', H).attr('role', 'img')
      .attr('aria-label', `乗算数（対数）と ΔQ の散布図。${pts.length} 点、${raw ? '利得補正前' : '利得補正後'}。`);
    const XL = { 2: '100', 3: '1k', 4: '10k', 5: '100k', 6: '1M', 7: '10M', 8: '100M' };
    const xt = W < 480 ? [1e2, 1e4, 1e6, 1e8] : [1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8];
    svg.append('g').attr('transform', `translate(0,${H - m.b})`)
      .call(d3.axisBottom(x).tickValues(xt).tickFormat((d) => XL[Math.round(Math.log10(d))]).tickSize(-(H - m.t - m.b)));
    svg.append('g').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(6).tickSize(-(W - m.l - m.r)));
    svg.append('rect').attr('x', m.l).attr('width', W - m.l - m.r).attr('y', y(0.1)).attr('height', Math.max(1, y(-0.1) - y(0.1)))
      .style('fill', 'var(--cds-chart-muted)').style('opacity', 0.35);
    svg.append('line').attr('x1', m.l).attr('x2', W - m.r).attr('y1', y(0)).attr('y2', y(0))
      .style('stroke', 'var(--cds-chart-reference)').style('stroke-width', 1.5);
    svg.append('text').attr('x', W - m.r).attr('y', y(0) + 14).attr('text-anchor', 'end').attr('class', 'nr-svg-muted').text('0 dB ＝ 共通 DSP のみ（灰色の帯は ±0.1 dB）');
    svg.append('text').attr('x', (m.l + W - m.r) / 2).attr('y', H - 6).attr('text-anchor', 'middle').text('乗算数 [回／偏波シンボル]（対数）');
    svg.append('text').attr('transform', `translate(13,${(m.t + H - m.b) / 2}) rotate(-90)`).attr('text-anchor', 'middle').text('ΔQ [dB]');

    const fade = (method) => (!pick || pick === method ? 1 : 0.15);
    const byMethod = d3.group(pts, (d) => d.m);
    for (const [method, list] of byMethod) {
      const ys = list.map((d) => y(d.y));
      svg.append('line').attr('x1', x(list[0].x)).attr('x2', x(list[0].x)).attr('y1', d3.min(ys)).attr('y2', d3.max(ys))
        .style('stroke', NR.famColor(list[0].fam)).style('stroke-width', 1.5).style('opacity', 0.55 * fade(method));
    }
    const tip = NR.tip(el);
    const g = svg.append('g');
    g.selectAll('path.pt').data(pts).join('path')
      .attr('transform', (d) => `translate(${x(d.x)},${y(d.y)})`)
      .attr('d', (d) => d3.symbol().type(SHAPE[d.p]).size(pick === d.m ? 130 : 80)())
      .style('fill', (d) => (d.bound ? 'var(--color-panel)' : NR.famColor(d.fam)))
      .style('stroke', (d) => (d.bound ? NR.famColor(d.fam) : 'var(--color-panel)'))
      .style('stroke-width', (d) => (d.bound ? 2 : 1.5))
      .style('opacity', (d) => fade(d.m))
      .on('pointerenter pointerdown', (ev, d) => {
        const [px, py] = d3.pointer(ev, el);
        NR.showTip(el, tip, [
          `${d.r.label_ja}・${NR.signed(d.p, 0)} dBm`,
          `ΔQ ${d.bound ? '≥ ' : ''}${NR.signed(d.y, 2)} dB（${raw ? '補正前' : '補正後'}・${NR.CLAIM[d.claim] || d.claim}）`,
          `乗算 ${NR.fmt(d.r.rmps_theoretical_per_pol_symbol, 'int')}（理論）／${NR.fmt(d.r.rmps_executed_per_pol_symbol, 'int')}（実装）`,
          `テスト Q ${NR.fmt(d.r[raw ? 'test_q_db_raw' : 'test_q_db'], 'q')} dB` + (raw ? '' : `・誤り ${NR.fmt(d.r.bit_errors, 'int')} bit`),
        ], px, py);
      })
      .on('pointerleave', () => NR.hideTip(tip));
    g.selectAll('path.up').data(pts.filter((d) => d.bound)).join('path')
      .attr('d', (d) => `M${x(d.x)},${y(d.y) - 8}l0,-9m-3,4l3,-4l3,4`)
      .style('fill', 'none').style('stroke', (d) => NR.famColor(d.fam)).style('stroke-width', 1.5).style('opacity', (d) => fade(d.m));

    // Direct labels: the picked method, or every method where its name fits without overlap.
    const placed = [];
    const overlaps = (b) => placed.some((a) => b.x < a.x + a.w && b.x + b.w > a.x && b.y < a.y + a.h && b.y + b.h > a.y);
    const tops = [...byMethod.values()].map((list) => list.reduce((a, b) => (b.y > a.y ? b : a)))
      .filter((d) => (pick ? d.m === pick : W >= 640)).sort((a, b) => b.y - a.y);
    for (const d of tops) {
      const px = x(d.x), py = y(d.y) - (d.bound ? 20 : 9);
      const t = svg.append('text').attr('y', py).text(d.r.label_ja).style('font-weight', pick ? 'var(--cds-font-weight-medium)' : null);
      const w = t.node().getComputedTextLength();
      const cands = [
        { x: px + 8, a: 'start', bx: px + 8 },
        { x: px - 8, a: 'end', bx: px - 8 - w },
      ];
      let ok = false;
      for (const c of cands) {
        const b = { x: c.bx - 2, y: py - 12, w: w + 4, h: 15 };
        if (b.x < m.l || b.x + b.w > W - 2 || (!pick && overlaps(b))) continue;
        t.attr('x', c.x).attr('text-anchor', c.a);
        placed.push(b);
        ok = true;
        break;
      }
      if (!ok) t.remove();
    }
  });

  dash.draw('scnote', (el) => {
    const s = NR.rows('summary');
    if (!s || !s[0]) { el.textContent = '—'; return; }
    const r = s[0];
    const shown = NR.view.x === 'ex' ? r.n_points - r.n_points_no_executed : r.n_points;
    el.textContent = `表示 ${shown} 点／対象 ${r.n_points_expected} 点（基準 4 方式と学習型 11 方式 × 3 電力。共通 DSP のみは 0 dB の線）。` +
      (r.n_points < r.n_points_expected ? `欠測 ${r.n_points_expected - r.n_points} 点。` : '欠測なし。') +
      (NR.view.x === 'ex' && r.n_points_no_executed ? `実装値のない ${r.n_points_no_executed} 点（DBP）は表示していません。` : '');
  });

  // ---------- Q vs launch power ----------
  dash.draw('qpower', (el) => {
    const runs = NR.rows('runs');
    const link = NR.rows('link');
    if (!runs || !link) { NR.message(el, NR.status(runs ? 'link' : 'runs')); return; }
    const pick = NR.view.qpPick;
    const qmin = Number((NR.find(link, 'key=zero_error_q_db') || {}).value);
    const pts = runs.map((r) => ({ r, m: r.method, p: Number(r.power_dbm), q: Number(r.test_q_db), bound: NR.yes(r.q_is_lower_bound), fam: r.family, kind: r.kind }));
    el.replaceChildren();
    const W = Math.max(300, el.clientWidth);
    const wide = W >= 640;
    const H = Math.round(Math.max(330, Math.min(500, W * 0.5)));
    const m = { t: 14, r: wide ? 170 : 16, b: 44, l: 46 };
    const x = d3.scaleLinear().domain(d3.extent(pts, (d) => d.p)).range([m.l, W - m.r]);
    const y = d3.scaleLinear().domain([Math.floor(d3.min(pts, (d) => d.q)) - 0.5, Math.max(qmin || 0, d3.max(pts, (d) => d.q)) + 0.6]).nice().range([H - m.b, m.t]);
    const svg = d3.select(el).append('svg').attr('width', W).attr('height', H).attr('role', 'img')
      .attr('aria-label', '入射電力とテスト Q のグラフ（利得補正後）。基準方式は 11 電力、学習型は 3 電力。');
    svg.append('g').attr('transform', `translate(0,${H - m.b})`).call(d3.axisBottom(x).ticks(W < 520 ? 5 : 11).tickFormat((d) => NR.signed(d, 0)).tickSize(-(H - m.t - m.b)));
    svg.append('g').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(6).tickSize(-(W - m.l - m.r)));
    if (Number.isFinite(qmin)) {
      svg.append('line').attr('x1', m.l).attr('x2', W - m.r).attr('y1', y(qmin)).attr('y2', y(qmin))
        .style('stroke', 'var(--cds-chart-reference)').style('stroke-dasharray', '5 4');
      svg.append('text').attr('x', m.l + 6).attr('y', y(qmin) - 5).attr('class', 'nr-svg-muted').text(`誤り 0 件の Q 下限 ${qmin.toFixed(2)} dB`);
    }
    svg.append('text').attr('x', (m.l + W - m.r) / 2).attr('y', H - 6).attr('text-anchor', 'middle').text('入射電力 [dBm]（両偏波の合計）');
    svg.append('text').attr('transform', `translate(12,${(m.t + H - m.b) / 2}) rotate(-90)`).attr('text-anchor', 'middle').text('テスト Q [dB]');
    const groups = d3.group(pts, (d) => d.m);
    const order = NR.ORDER.filter((k) => groups.has(k));
    const style = (method, kind, fam) => {
      if (method === 'dsp_only') return { c: 'var(--color-fg)', dash: null, w: 2 };
      if (kind === 'learned') return { c: pick === method ? NR.famColor(fam) : 'var(--cds-chart-muted)', dash: null, w: pick === method ? 2.5 : 1.3 };
      const dash_ = method === 'dbp_1step_filtered' ? '7 3' : method === 'dbp_1step_unfiltered' ? '2 3' : null;
      return { c: NR.famColor(fam), dash: dash_, w: 2 };
    };
    const fade = (method) => (!pick || pick === method ? 1 : 0.25);
    // Learned first, the picked line last, so it sits on top.
    order.sort((a, b) => (groups.get(a)[0].kind === 'learned' ? 0 : 1) - (groups.get(b)[0].kind === 'learned' ? 0 : 1) || (a === pick) - (b === pick));
    const tip = NR.tip(el);
    const ends = [];
    for (const method of order) {
      const list = groups.get(method).slice().sort((a, b) => a.p - b.p);
      const s = style(method, list[0].kind, list[0].fam);
      svg.append('path').datum(list).attr('d', d3.line().x((d) => x(d.p)).y((d) => y(d.q)))
        .style('fill', 'none').style('stroke', s.c).style('stroke-width', s.w).style('stroke-dasharray', s.dash).style('opacity', fade(method));
      svg.append('g').selectAll('circle').data(list).join('circle')
        .attr('cx', (d) => x(d.p)).attr('cy', (d) => y(d.q)).attr('r', pick === method ? 4.5 : 3.2)
        .style('fill', (d) => (d.bound ? 'var(--color-panel)' : s.c)).style('stroke', s.c).style('stroke-width', 1.5)
        .style('opacity', fade(method))
        .on('pointerenter pointerdown', (ev, d) => {
          const [px, py] = d3.pointer(ev, el);
          NR.showTip(el, tip, [
            `${d.r.label_ja}・${NR.signed(d.p, 0)} dBm`,
            `テスト Q ${d.bound ? '≥ ' : ''}${d.q.toFixed(2)} dB・ΔQ ${NR.fmt(d.r.delta_q_db, 'dq')} dB`,
            `誤り ${NR.fmt(d.r.bit_errors, 'int')} / ${NR.fmt(d.r.n_bits, 'int')} bit`,
          ], px, py);
        })
        .on('pointerleave', () => NR.hideTip(tip));
      if (list[0].kind !== 'learned' || method === pick) ends.push({ method, label: list[0].r.label_ja, d: list[list.length - 1], c: s.c });
    }
    // End labels, nudged apart vertically (wide layout only; the legend covers narrow).
    if (wide) {
      ends.sort((a, b) => y(a.d.q) - y(b.d.q));
      let last = -Infinity;
      for (const e of ends) {
        let yy = Math.max(y(e.d.q), last + 14);
        last = yy;
        svg.append('line').attr('x1', x(e.d.p) + 4).attr('x2', W - m.r + 8).attr('y1', y(e.d.q)).attr('y2', yy)
          .style('stroke', e.c).style('opacity', 0.5);
        svg.append('text').attr('x', W - m.r + 11).attr('y', yy).attr('dy', '0.35em').text(e.label)
          .style('font-weight', e.method === pick ? 'var(--cds-font-weight-medium)' : null).style('opacity', fade(e.method));
      }
    }
  });
})();
