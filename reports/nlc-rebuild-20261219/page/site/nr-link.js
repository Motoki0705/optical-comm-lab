// Chapter 1 and 2 drawings: the link journey, data split, DSP flow, methods and appendix tables.
(function () {
  const NR = window.NR;

  // ---------- The journey: schematic + power / dispersion / nonlinear phase along the link ----------
  const profileData = (rows) => rows.map((r) => ({
    z: Number(r.distance_km), point: r.point, span: Number(r.span),
    disp: Number(r.dispersion_ps_per_nm),
    p: Object.fromEntries(NR.POWERS.map((q) => [q, Number(r[`power_${q}_dbm`])])),
    phi: Object.fromEntries(NR.POWERS.map((q) => [q, Number(r[`nonlinear_phase_${q}_rad`])])),
  }));

  const at = (data, z) => {
    // Linear interpolation between neighbouring points; at an EDFA the later (post-EDFA) row wins.
    const i = Math.max(0, d3.bisectRight(data.map((d) => d.z), z) - 1);
    const a = data[i], b = data[Math.min(data.length - 1, i + 1)];
    const t = b.z > a.z ? (z - a.z) / (b.z - a.z) : 0;
    const lerp = (u, v) => u + (v - u) * t;
    return {
      z, span: a.span, point: a.point,
      disp: lerp(a.disp, b.disp),
      p: Object.fromEntries(NR.POWERS.map((q) => [q, lerp(a.p[q], b.p[q])])),
      phi: Object.fromEntries(NR.POWERS.map((q) => [q, lerp(a.phi[q], b.phi[q])])),
    };
  };

  const buildJourney = (el, st) => {
    const rows = NR.rows('link_profile');
    const link = NR.rows('link');
    if (!rows || !link) { NR.message(el, NR.status(rows ? 'link' : 'link_profile')); st.parts = null; return; }
    const data = profileData(rows);
    const L = d3.max(data, (d) => d.z);
    const nSpans = d3.max(data, (d) => d.span);
    const spanLen = L / nSpans;
    el.replaceChildren();
    const W = Math.max(300, el.clientWidth);
    const narrow = W < 560;

    // Readout above the chart.
    const ro = document.createElement('div');
    ro.className = 'nr-readout';
    const cells = ['位置', '信号電力', '累積分散', '累積非線形位相'].map((label) => {
      const d = document.createElement('div');
      const b = document.createElement('b');
      d.append(b, document.createTextNode(label));
      ro.appendChild(d);
      return b;
    });
    el.appendChild(ro);

    const m = { l: 60, r: 56 };
    const bandH = 66, ph = narrow ? 104 : 128, gap = 26, bottom = 36;
    const top0 = bandH + 16;
    const H = top0 + ph * 3 + gap * 2 + bottom;
    const x = d3.scaleLinear().domain([0, L]).range([m.l, W - m.r]);
    const svg = d3.select(el).append('svg').attr('width', W).attr('height', H).attr('role', 'img')
      .attr('aria-label', `伝送路の構成（${nSpans} スパン × ${spanLen} km）と、距離に沿った信号電力・累積分散・累積非線形位相のグラフ。入射電力 0、+3、+6 dBm。`);
    const clipId = 'nr-jclip-' + Math.random().toString(36).slice(2, 8);
    const clip = svg.append('defs').append('clipPath').attr('id', clipId).append('rect')
      .attr('x', 0).attr('y', 0).attr('height', H).attr('width', W);

    // Schematic band.
    const yb = 30;
    const band = svg.append('g');
    const box = (x0, x1, label) => {
      band.append('rect').attr('x', x0).attr('y', yb - 15).attr('width', x1 - x0).attr('height', 30).attr('rx', 6)
        .style('fill', 'var(--color-bg)').style('stroke', 'var(--color-fg-muted)');
      band.append('text').attr('x', (x0 + x1) / 2).attr('y', yb + 4).attr('text-anchor', 'middle').text(label);
    };
    box(4, m.l - 8, '送信');
    box(W - m.r + 8, W - 4, '受信');
    band.append('line').attr('x1', m.l - 8).attr('x2', x(0)).attr('y1', yb).attr('y2', yb).style('stroke', 'var(--color-fg-muted)');
    band.append('line').attr('x1', x(L)).attr('x2', W - m.r + 8).attr('y1', yb).attr('y2', yb).style('stroke', 'var(--color-fg-muted)');
    const spans = [];
    const amps = [];
    for (let k = 0; k < nSpans; k++) {
      const a = x(k * spanLen), b = x((k + 1) * spanLen);
      const tri = Math.min(7, (b - a) * 0.45);
      spans.push(band.append('rect').attr('x', a + 1).attr('y', yb - 5).attr('width', Math.max(1, b - a - tri - 2)).attr('height', 10).attr('rx', 4)
        .style('fill', 'var(--color-bg)').style('stroke', 'var(--color-fg-muted)').style('stroke-width', 1));
      amps.push(band.append('path').attr('d', `M${b - tri},${yb - tri}L${b},${yb}L${b - tri},${yb + tri}Z`)
        .style('fill', 'var(--color-fg-muted)'));
    }
    band.append('text').attr('class', 'nr-svg-muted').attr('x', x(0)).attr('y', yb + 28).text('ファイバ 80 km');
    band.append('text').attr('class', 'nr-svg-muted').attr('x', x(L)).attr('y', yb + 28).attr('text-anchor', 'end').text(`▶ EDFA × ${nSpans}`);
    const pulse = band.append('circle').attr('cy', yb).attr('r', 6)
      .style('fill', NR.powerColor(3)).style('stroke', 'var(--color-bg)').style('stroke-width', 2);

    // Three panels.
    const panels = [
      { key: 'p', label: '信号電力 [dBm]', ext: [d3.min(data, (d) => d.p[0]) - 1, d3.max(data, (d) => d.p[6]) + 1], per: true },
      { key: 'disp', label: '累積分散 [ps/nm]', ext: [0, d3.max(data, (d) => d.disp)], per: false },
      { key: 'phi', label: '累積非線形位相 [rad]', ext: [0, d3.max(data, (d) => d.phi[6])], per: true },
    ];
    const dots = [];
    panels.forEach((pn, i) => {
      const top = top0 + i * (ph + gap);
      const y = d3.scaleLinear().domain(pn.ext).nice().range([top + ph, top + 14]);
      pn.y = y;
      const g = svg.append('g');
      g.append('g').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(3, pn.key === 'disp' ? '~s' : '~g').tickSize(-(W - m.l - m.r)));
      g.append('g').attr('transform', `translate(0,${top + ph})`)
        .call(d3.axisBottom(x).ticks(narrow ? 4 : 8).tickFormat(i === 2 ? (d) => d.toLocaleString('en-US') : () => ''));
      g.selectAll('line.edfa').data(d3.range(1, nSpans)).join('line')
        .attr('x1', (k) => x(k * spanLen)).attr('x2', (k) => x(k * spanLen)).attr('y1', top + 14).attr('y2', top + ph)
        .style('stroke', 'var(--cds-chart-grid)').style('stroke-dasharray', '2 3');
      g.append('text').attr('x', m.l + 4).attr('y', top + 6).text(pn.label);
      const series = pn.per ? NR.POWERS.map((q) => ({ q, f: (d) => d[pn.key][q], c: NR.powerColor(q) }))
        : [{ q: null, f: (d) => d.disp, c: 'var(--color-fg-muted)' }];
      for (const s of series) {
        const line = d3.line().x((d) => x(d.z)).y((d) => y(s.f(d)));
        g.append('path').datum(data).attr('d', line).style('fill', 'none').style('stroke', s.c).style('stroke-width', 1.5).style('opacity', 0.18);
        g.append('path').datum(data).attr('d', line).attr('clip-path', `url(#${clipId})`)
          .style('fill', 'none').style('stroke', s.c).style('stroke-width', 2);
        dots.push({ c: g.append('circle').attr('r', 4).style('fill', s.c).style('stroke', 'var(--color-panel)').style('stroke-width', 1.5), y, s, key: pn.key });
      }
    });
    svg.append('text').attr('x', (m.l + W - m.r) / 2).attr('y', H - 4).attr('text-anchor', 'middle').text('送信点からの距離 [km]（点線は EDFA の位置）');
    const cursor = svg.append('line').attr('y1', yb + 10).attr('y2', top0 + ph * 3 + gap * 2)
      .style('stroke', 'var(--cds-chart-reference)').style('stroke-dasharray', '3 3');

    st.parts = { data, L, x, clip, pulse, cursor, dots, cells, spans, amps, spanLen, m, W };

    // Pointer scrubs when not playing.
    svg.append('rect').attr('x', m.l).attr('y', 0).attr('width', W - m.l - m.r).attr('height', H - bottom)
      .style('fill', 'transparent')
      .on('pointermove pointerdown', (ev) => {
        if (st.playing) return;
        st.setZ(Math.max(0, Math.min(L, x.invert(d3.pointer(ev)[0]))));
      });
    st.setZ(st.z == null ? L : Math.min(st.z, L));
  };

  dash.draw('journey', {
    mount(el) {
      const card = el.closest('.nr-card') || document;
      const btn = card.querySelector('[data-ctl="journey-play"]');
      const pos = card.querySelector('[data-ctl="journey-pos"]');
      const st = { z: null, playing: false, raf: 0, parts: null };
      const fmtP = (o) => NR.POWERS.map((q) => o[q].toFixed(1)).join(' / ');
      st.setZ = (z) => {
        st.z = z;
        const P = st.parts;
        if (!P) return;
        const v = at(P.data, z);
        const px = P.x(z);
        P.clip.attr('width', px);
        P.pulse.attr('cx', px);
        P.cursor.attr('x1', px).attr('x2', px);
        for (const d of P.dots) d.c.attr('cx', px).attr('cy', d.y(d.key === 'disp' ? v.disp : v[d.key][d.s.q]));
        const cur = Math.min(P.spans.length - 1, Math.floor(z / P.spanLen - 1e-9));
        P.spans.forEach((s, k) => s.style('fill', k < cur || z >= P.L ? 'var(--cds-chart-muted)' : k === cur ? 'var(--color-fg-muted)' : 'var(--color-bg)'));
        P.amps.forEach((a, k) => a.style('opacity', (k + 1) * P.spanLen <= z + 1e-9 ? 1 : 0.35));
        P.cells[0].textContent = `${Math.round(z).toLocaleString('en-US')} km・スパン ${Math.max(1, cur + 1)}`;
        P.cells[1].textContent = `${fmtP(v.p)} dBm`;
        P.cells[2].textContent = `${Math.round(v.disp).toLocaleString('en-US')} ps/nm`;
        P.cells[3].textContent = `${NR.POWERS.map((q) => v.phi[q].toFixed(2)).join(' / ')} rad`;
        if (pos) pos.value = String(Math.round((z / P.L) * 1000));
      };
      const stop = () => { st.playing = false; cancelAnimationFrame(st.raf); NR.setPlaying(btn, false); };
      const play = () => {
        const P = st.parts;
        if (!P) return;
        if (st.z == null || st.z >= P.L - 1) st.setZ(0);
        st.playing = true;
        NR.setPlaying(btn, true);
        const dur = 9000;
        const z0 = st.z, t0 = performance.now();
        const step = (t) => {
          if (!st.playing || !st.parts) return;
          const z = Math.min(P.L, z0 + ((t - t0) / dur) * P.L);
          st.setZ(z);
          if (z >= P.L) { stop(); return; }
          st.raf = requestAnimationFrame(step);
        };
        st.raf = requestAnimationFrame(step);
      };
      const onBtn = () => (st.playing ? stop() : play());
      const onPos = () => { stop(); if (st.parts) st.setZ((Number(pos.value) / 1000) * st.parts.L); };
      if (btn) { btn.addEventListener('click', onBtn); if (NR.reduced()) btn.hidden = true; }
      if (pos) pos.addEventListener('input', onPos);
      let io = null;
      if (!NR.reduced() && 'IntersectionObserver' in window) {
        io = new IntersectionObserver((entries) => {
          if (entries.some((e) => e.isIntersecting) && st.parts && !st.autoplayed) {
            st.autoplayed = true;
            st.setZ(0);
            play();
          }
        }, { root: document, threshold: 0.35 });
        io.observe(el);
      }
      const onPrint = () => { stop(); st.setZ(st.parts ? st.parts.L : 0); };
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
    update(el, st) { buildJourney(el, st); },
    unmount(el, st) { if (st && st.cleanup) st.cleanup(); },
  });

  // ---------- Data split ----------
  dash.draw('split', (el) => {
    const link = NR.rows('link');
    if (!link) { NR.message(el, NR.status('link')); return; }
    const get = (k) => Number((NR.find(link, 'key=' + NR.enc(k)) || {}).value);
    const parts = [
      { label: '学習', n: get('frames.train'), c: 0 },
      { label: '検証', n: get('frames.val'), c: 1 },
      { label: 'テスト', n: get('frames.test'), c: 2 },
    ];
    const total = d3.sum(parts, (p) => p.n);
    el.replaceChildren();
    const W = Math.max(200, el.clientWidth);
    const H = 52;
    const x = d3.scaleLinear().domain([0, total]).range([0, W]);
    const svg = d3.select(el).append('svg').attr('width', W).attr('height', H).attr('role', 'img')
      .attr('aria-label', `フレームの割り当て：${parts.map((p) => `${p.label} ${p.n}`).join('、')}`);
    let acc = 0;
    const colors = dash.colors || [];
    for (const p of parts) {
      const x0 = x(acc), x1 = x(acc + p.n);
      svg.append('rect').attr('x', x0 + (acc ? 1 : 0)).attr('y', 0).attr('width', Math.max(1, x1 - x0 - (acc ? 1 : 0) - 1)).attr('height', 22).attr('rx', 4)
        .style('fill', colors[p.c] || 'var(--color-fg-muted)');
      svg.append('text').attr('x', x0 + 2).attr('y', 40).text(`${p.label} ${p.n}`);
      acc += p.n;
    }
  });

  // ---------- DSP flow ----------
  dash.draw('dspflow', (ol) => {
    const rows = NR.rows('dsp_chain');
    if (!rows) { ol.replaceChildren(); return; }
    ol.replaceChildren(...rows.map((r) => {
      const li = document.createElement('li');
      if (r.key === 'cdc') li.classList.add('nr-dbp');
      const b = document.createElement('b');
      b.dataset.source = 'dsp_chain'; b.dataset.field = 'label_ja'; b.dataset.where = 'key=' + NR.enc(r.key);
      b.textContent = r.label_ja;
      const s = document.createElement('span');
      s.className = 'nr-muted';
      s.dataset.source = 'dsp_chain'; s.dataset.field = 'parameters'; s.dataset.where = 'key=' + NR.enc(r.key);
      s.textContent = r.parameters;
      li.append(b, s);
      return li;
    }));
  });

  // ---------- Tables ----------
  NR.fillTable = (tb, rows, keyField, cell, groupField) => {
    const table = tb.closest('table');
    const ths = [...table.querySelectorAll('thead th')];
    const out = [];
    let last = null;
    for (const r of rows) {
      if (groupField && r[groupField] !== last) {
        last = r[groupField];
        const g = document.createElement('tr');
        g.className = 'nr-grp';
        const th = document.createElement('th');
        th.colSpan = ths.length;
        th.textContent = last;
        g.appendChild(th);
        out.push(g);
      }
      const tr = document.createElement('tr');
      tr.dataset.key = NR.enc(r[keyField]);
      for (const th of ths) {
        const td = document.createElement('td');
        const f = th.dataset.field;
        if (th.classList.contains('r')) td.classList.add('r');
        if (f === 'source' || f === 'run_dir') td.classList.add('nr-src');
        if (cell) cell(td, r, f); else td.textContent = r[f] == null ? '' : String(r[f]);
        tr.appendChild(td);
      }
      out.push(tr);
    }
    tb.replaceChildren(...out);
  };

  const paramCell = (td, r, f) => {
    if (f === 'value') td.textContent = NR.fmt(r.value, 'param');
    else td.textContent = r[f] == null || r[f] === '' ? '' : String(r[f]);
  };

  const GROUPS = ['送信', 'ファイバ', '増幅', '受信', '数値計算', 'データ分割', '評価'];
  dash.draw('ptable', (tb) => {
    const rows = NR.rows('link');
    if (!rows) { tb.replaceChildren(); return; }
    const sorted = rows.map((r, i) => ({ r, i })).sort((a, b) => {
      const ga = GROUPS.indexOf(a.r.group), gb = GROUPS.indexOf(b.r.group);
      return (ga < 0 ? 99 : ga) - (gb < 0 ? 99 : gb) || a.i - b.i;
    }).map((o) => o.r);
    NR.fillTable(tb, sorted, 'key', paramCell, 'group');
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

  // Log-scale bar inside a cell.
  NR.logBar = (v, lo, hi, color, w = 70) => {
    const svg = d3.create('svg').attr('width', w).attr('height', 10).attr('aria-hidden', 'true');
    svg.append('rect').attr('width', w).attr('height', 10).attr('rx', 3).style('fill', 'var(--cds-chart-grid)').style('opacity', 0.5);
    if (v > 0) {
      const s = d3.scaleLog().domain([lo, hi]).range([2, w]).clamp(true);
      svg.append('rect').attr('width', s(v)).attr('height', 10).attr('rx', 3).style('fill', color);
    }
    return svg.node();
  };

  const EXC_JA = {
    triplet_nn: '窓 76＋1＋76（共通の 64 より広い）。特徴が偏波ごとに定義されるため、偏波を入れ替えて同じ重みを使う。',
    bilstm: 'メモリのため勾配を 4 × 1,024 位置で蓄積（1 更新 4,096 位置は同じ）。',
    cnn_bilstm: 'メモリのため勾配を 4 × 1,024 位置で蓄積（1 更新 4,096 位置は同じ）。',
    ltne_sc_derived: '文脈 ±14 シンボル（LTNE の窓長 29）。片偏波入力のため偏波を入れ替える。原方式の LTNE ではない派生版。',
  };

  dash.draw('mtable', (tb) => {
    const rows = NR.rows('models');
    if (!rows) { tb.replaceChildren(); return; }
    NR.fillTable(tb, rows, 'method', (td, r, f) => {
      if (f === 'label_ja') {
        const s = document.createElement('span');
        s.className = 'nr-name';
        const sw = document.createElement('span');
        sw.className = 'nr-sw';
        sw.style.background = NR.famColor(r.family);
        s.append(sw, document.createTextNode(r.label_ja));
        td.appendChild(s);
      } else if (f === 'params' || f === 'rmps_theoretical_per_pol_symbol') {
        const v = NR.num(r[f]);
        const wrap = document.createElement('div');
        wrap.className = 'nr-cell-bar';
        const t = document.createElement('span');
        t.textContent = v ? NR.fmt(v, 'int') : '—';
        const [lo, hi] = f === 'params' ? [100, 1e7] : [100, 1e8];
        wrap.append(t, NR.logBar(v || 0, lo, hi, NR.famColor(r.family)));
        td.appendChild(wrap);
      } else if (f === 'rmps_executed_per_pol_symbol') {
        const v = NR.num(r[f]);
        td.textContent = v == null ? '未計測' : NR.fmt(v, 'int');
        if (v != null && v !== NR.num(r.rmps_theoretical_per_pol_symbol)) td.style.fontWeight = 'var(--cds-font-weight-medium)';
        else td.classList.add('nr-muted');
      } else if (f === 'declared_exception') {
        td.textContent = r[f] ? (EXC_JA[r.method] || r[f]) : '';
      } else if (f == null) {
        const l = NR.num(r.context_left), o = NR.num(r.context_out), rt = NR.num(r.context_right);
        td.textContent = l == null ? '—' : `${l} ＋ ${o} ＋ ${rt}`;
      } else td.textContent = r[f] == null ? '' : String(r[f]);
    });
  });
})();
