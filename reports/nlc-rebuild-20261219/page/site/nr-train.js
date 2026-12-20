// Chapter 4 drawings: where runs stopped, replayable validation curves, and the appendix run table.
(function () {
  const NR = window.NR;
  NR.view = NR.view || {};
  NR.view.epoch = null; // null: show every epoch

  // ---------- Stop reasons: one stacked bar ----------
  dash.draw('stopbar', (el) => {
    const s = NR.rows('summary');
    if (!s || !s[0]) { NR.message(el, NR.status('summary')); return; }
    const r = s[0];
    const parts = [
      { label: '早期終了（完了）', n: r.n_early, c: 'var(--color-ok)', o: 1 },
      { label: '100 エポック上限', n: r.n_max_epochs, c: 'var(--color-warn)', o: 1 },
      { label: '30 分上限', n: r.n_time_limit, c: 'var(--color-warn)', o: 0.55 },
    ];
    const total = d3.sum(parts, (p) => p.n) || 1;
    el.replaceChildren();
    const W = Math.max(280, el.clientWidth);
    const H = 58;
    const x = d3.scaleLinear().domain([0, total]).range([0, W]);
    const svg = d3.select(el).append('svg').attr('width', W).attr('height', H).attr('role', 'img')
      .attr('aria-label', `学習型 ${r.n_learned} run の停止理由：${parts.map((p) => `${p.label} ${p.n}`).join('、')}`);
    let acc = 0;
    parts.forEach((p, i) => {
      const x0 = x(acc), x1 = x(acc + p.n);
      svg.append('rect').attr('x', x0 + (i ? 1 : 0)).attr('y', 0).attr('width', Math.max(0, x1 - x0 - (i ? 1 : 0) - 1)).attr('height', 24).attr('rx', 4)
        .style('fill', p.c).style('fill-opacity', p.o);
      const t = svg.append('text').attr('y', 44).text(`${p.label} ${p.n}`);
      const w = t.node().getComputedTextLength();
      t.attr('x', Math.min(Math.max(0, x0), W - w));
      acc += p.n;
    });
  });

  // ---------- Stop reasons: per run ----------
  dash.draw('stopgrid', (tb) => {
    const methods = NR.rows('by_method');
    const runs = NR.rows('runs');
    if (!methods || !runs) { tb.replaceChildren(); return; }
    const learned = methods.filter((m) => m.kind === 'learned');
    tb.replaceChildren(...learned.map((mrow) => {
      const tr = document.createElement('tr');
      tr.dataset.key = NR.enc(mrow.method);
      const th = document.createElement('td');
      const s = document.createElement('span');
      s.className = 'nr-name';
      const sw = document.createElement('span');
      sw.className = 'nr-sw';
      sw.style.background = NR.famColor(mrow.family);
      s.append(sw, document.createTextNode(mrow.label_ja));
      th.appendChild(s);
      tr.appendChild(th);
      for (const p of NR.POWERS) {
        const td = document.createElement('td');
        const r = runs.find((x) => x.method === mrow.method && Number(x.power_dbm) === p);
        if (r) {
          const chip = document.createElement('span');
          const capped = NR.yes(r.budget_capped);
          chip.className = 'nr-chip ' + (capped ? 'cap' : 'ok');
          const icon = document.createElement('span');
          icon.setAttribute('aria-hidden', 'true');
          icon.textContent = r.stop_reason === 'early_stopping' ? '✓' : r.stop_reason === 'time_limit' ? '⏱' : '■';
          const label = document.createElement('span');
          label.textContent = r.stop_reason === 'early_stopping' ? '早期終了' : r.stop_reason === 'time_limit' ? '30 分' : '100 ep';
          const ep = document.createElement('span');
          ep.className = 'nr-muted';
          const e1 = document.createElement('span');
          e1.dataset.source = 'runs'; e1.dataset.field = 'epochs_completed'; e1.dataset.where = 'run=' + NR.enc(r.run);
          e1.textContent = r.epochs_completed;
          const e2 = document.createElement('span');
          e2.dataset.source = 'runs'; e2.dataset.field = 'best_epoch'; e2.dataset.where = 'run=' + NR.enc(r.run);
          e2.textContent = r.best_epoch;
          ep.append(document.createTextNode('停止 '), e1, document.createTextNode('・採用 '), e2);
          chip.append(icon, label, ep);
          td.appendChild(chip);
        } else td.textContent = '—';
        tr.appendChild(td);
      }
      return tr;
    }));
  });

  // ---------- Replay controller (owns the timer) ----------
  const maxEpoch = () => {
    const c = NR.rows('curves');
    return c ? d3.max(c, (r) => Number(r.epoch)) : null;
  };
  dash.draw('epochnow', {
    mount(el) {
      const card = el.closest('.nr-card') || document;
      const btn = card.querySelector('[data-ctl="replay-play"]');
      const pos = card.querySelector('[data-ctl="replay-pos"]');
      const st = { playing: false, timer: 0 };
      const show = (e) => {
        const M = maxEpoch();
        if (!M) return;
        NR.view.epoch = e >= M ? null : e;
        el.textContent = `${e} / ${M}`;
        if (pos) pos.value = String(Math.round(((e - 1) / (M - 1)) * 1000));
        dash.draw('curve');
      };
      st.show = show;
      const stop = () => { st.playing = false; clearInterval(st.timer); NR.setPlaying(btn, false); };
      const play = () => {
        const M = maxEpoch();
        if (!M) return;
        let e = NR.view.epoch == null ? 1 : NR.view.epoch;
        st.playing = true;
        NR.setPlaying(btn, true);
        show(e);
        st.timer = setInterval(() => {
          e += 1;
          show(Math.min(e, M));
          if (e >= M) stop();
        }, 70);
      };
      const onBtn = () => (st.playing ? stop() : play());
      const onPos = () => {
        stop();
        const M = maxEpoch();
        if (M) show(1 + Math.round((Number(pos.value) / 1000) * (M - 1)));
      };
      if (btn) { btn.addEventListener('click', onBtn); if (NR.reduced()) btn.hidden = true; }
      if (pos) pos.addEventListener('input', onPos);
      let io = null;
      if (!NR.reduced() && 'IntersectionObserver' in window) {
        io = new IntersectionObserver((entries) => {
          if (entries.some((e) => e.isIntersecting) && maxEpoch() && !st.autoplayed) {
            st.autoplayed = true;
            NR.view.epoch = 1;
            play();
          }
        }, { root: document, threshold: 0.3 });
        io.observe(card.querySelector('.nr-minis') || el);
      }
      const onPrint = () => { stop(); const M = maxEpoch(); if (M) show(M); };
      window.addEventListener('beforeprint', onPrint);
      st.cleanup = () => {
        stop();
        if (btn) btn.removeEventListener('click', onBtn);
        if (pos) pos.removeEventListener('input', onPos);
        if (io) io.disconnect();
        window.removeEventListener('beforeprint', onPrint);
      };
      return st;
    },
    update(el, st) {
      const M = maxEpoch();
      if (!M) { el.textContent = '—'; return; }
      const e = NR.view.epoch == null ? M : NR.view.epoch;
      el.textContent = `${e} / ${M}`;
    },
    unmount(el, st) { if (st && st.cleanup) st.cleanup(); },
  });

  // ---------- One small chart per method ----------
  const buildCurve = (el, st) => {
    const curves = NR.rows('curves');
    const runs = NR.rows('runs');
    if (!curves || !runs) { NR.message(el, NR.status(curves ? 'runs' : 'curves')); st.parts = null; return; }
    const method = el.dataset.method;
    const meta = runs.filter((r) => r.method === method).sort((a, b) => Number(a.power_dbm) - Number(b.power_dbm));
    const series = meta.map((r) => ({
      r, p: Number(r.power_dbm), best: Number(r.best_epoch), capped: NR.yes(r.budget_capped),
      pts: curves.map((c) => ({ e: Number(c.epoch), v: NR.num(c[r.run]) })).filter((d) => d.v != null && d.v > 0),
    }));
    el.replaceChildren();
    const W = Math.max(220, el.clientWidth);
    const H = 160;
    const m = { t: 8, r: 10, b: 24, l: 40 };
    const maxE = d3.max(curves, (c) => Number(c.epoch));
    const x = d3.scaleLinear().domain([1, maxE]).range([m.l, W - m.r]);
    const all = series.flatMap((s) => s.pts);
    const ve = d3.extent(all, (d) => d.v);
    const y = d3.scaleLog().domain([Math.max(1e-3, ve[0] * 0.8), Math.max(1.05, Math.min(10, ve[1] * 1.15))]).range([H - m.b, m.t]);
    const label = meta[0] ? meta[0].label_ja : method;
    const svg = d3.select(el).append('svg').attr('width', W).attr('height', H).attr('role', 'img')
      .attr('aria-label', `${label} の検証 MSE 比の推移（0、+3、+6 dBm）`);
    const clipId = 'nr-cclip-' + method + '-' + Math.random().toString(36).slice(2, 7);
    const clip = svg.append('defs').append('clipPath').attr('id', clipId).append('rect').attr('x', 0).attr('y', 0).attr('height', H).attr('width', W);
    svg.append('g').attr('transform', `translate(0,${H - m.b})`).call(d3.axisBottom(x).ticks(W < 300 ? 3 : 5).tickSize(-(H - m.t - m.b)));
    svg.append('g').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(3, '~g'));
    if (y.domain()[0] < 1 && y.domain()[1] > 1) {
      svg.append('line').attr('x1', m.l).attr('x2', W - m.r).attr('y1', y(1)).attr('y2', y(1))
        .style('stroke', 'var(--cds-chart-reference)').style('stroke-dasharray', '4 3');
    }
    const marks = [];
    for (const s of series) {
      const color = NR.powerColor(s.p);
      svg.append('path').datum(s.pts).attr('d', d3.line().x((d) => x(d.e)).y((d) => y(d.v))).attr('clip-path', `url(#${clipId})`)
        .style('fill', 'none').style('stroke', color).style('stroke-width', 1.8);
      const best = s.pts.find((d) => d.e === s.best);
      if (best) marks.push({ e: best.e, n: svg.append('circle').attr('cx', x(best.e)).attr('cy', y(best.v)).attr('r', 3.5).style('fill', color).style('stroke', 'var(--color-bg)').style('stroke-width', 1) });
      const last = s.pts[s.pts.length - 1];
      if (last && s.capped) {
        marks.push({ e: last.e, n: svg.append('path').attr('d', `M${x(last.e) - 4},${y(last.v) - 4}l8,8m0,-8l-8,8`).style('stroke', color).style('stroke-width', 2) });
      }
    }
    const tip = NR.tip(el);
    const bis = d3.bisector((d) => d.e).left;
    svg.append('rect').attr('x', m.l).attr('y', m.t).attr('width', W - m.l - m.r).attr('height', H - m.t - m.b)
      .style('fill', 'transparent')
      .on('pointermove pointerdown', (ev) => {
        const [px, py] = d3.pointer(ev, el);
        const limit = NR.view.epoch == null ? maxE : NR.view.epoch;
        const e = Math.min(limit, Math.max(1, Math.round(x.invert(d3.pointer(ev)[0]))));
        const lines = [`${label}・エポック ${e}`];
        for (const s of series) {
          const i = bis(s.pts, e);
          const d = s.pts[i] && s.pts[i].e === e ? s.pts[i] : null;
          lines.push(`${NR.signed(s.p, 0)} dBm：${d ? d.v.toPrecision(3) : '（学習終了後）'}${d && d.e === s.best ? '・採用' : ''}`);
        }
        NR.showTip(el, tip, lines, px, py);
      })
      .on('pointerleave', () => NR.hideTip(tip));
    st.parts = { x, clip, marks, maxE };
    st.W = W;
    st.data = curves;
  };
  const applyEpoch = (st) => {
    const P = st.parts;
    if (!P) return;
    const E = NR.view.epoch == null ? P.maxE : NR.view.epoch;
    P.clip.attr('width', P.x(Math.min(P.maxE, E + 0.5)));
    for (const mk of P.marks) mk.n.style('opacity', mk.e <= E ? 1 : 0);
  };
  dash.draw('curve', {
    mount() { return { parts: null, W: 0, data: null }; },
    update(el, st) {
      const W = Math.max(220, el.clientWidth);
      const d = dash.data('curves');
      if (!st.parts || st.W !== W || st.data !== d.data || d.status !== 'ok') buildCurve(el, st);
      applyEpoch(st);
    },
  });

  // ---------- Appendix: every run ----------
  dash.draw('rtable', (tb) => {
    const runs = NR.rows('runs');
    if (!runs) { tb.replaceChildren(); return; }
    const rows = runs.slice().sort((a, b) => NR.ORDER.indexOf(a.method) - NR.ORDER.indexOf(b.method) || Number(a.power_dbm) - Number(b.power_dbm));
    NR.fillTable(tb, rows, 'run', (td, r, f) => {
      const v = r[f];
      if (f === 'power_dbm') td.textContent = NR.fmt(v, 'power');
      else if (f === 'test_q_db') { td.textContent = NR.fmt(v, 'q'); if (NR.yes(r.q_is_lower_bound)) td.classList.add('nr-bound'); }
      else if (f === 'delta_q_db' || f === 'delta_q_raw_db') td.textContent = NR.fmt(v, 'dq');
      else if (f === 'bit_errors' || f === 'epochs_completed' || f === 'best_epoch' || f === 'wall_time_s') td.textContent = v === '' || v == null ? '' : NR.fmt(v, 'int');
      else if (f === 'selected_lr') td.textContent = v === '' || v == null ? '' : NR.fmt(v, 'lr');
      else if (f === 'stop_reason') { td.textContent = v ? NR.fmt(v, 'stop') : ''; if (NR.yes(r.budget_capped)) td.classList.add('nr-cap-cell'); }
      else td.textContent = v == null ? '' : String(v);
    });
  });
})();
