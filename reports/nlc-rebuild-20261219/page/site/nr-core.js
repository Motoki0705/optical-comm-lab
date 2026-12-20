// Shared helpers, calculations and the generic value drawing.
(function () {
  const NR = (window.NR = window.NR || {});
  NR.POWERS = [0, 3, 6];
  NR.FAMILIES = ['DBP', 'FIR', 'MLP', 'CNN', 'RNN', 'Transformer'];
  NR.ORDER = [
    'dsp_only', 'linear', 'dbp_ideal', 'dbp_1step_filtered', 'dbp_1step_unfiltered',
    'mlp', 'triplet_nn', 'cnn', 'bilstm', 'cnn_bilstm',
    'transformer', 'masked_transformer', 'nleformer', 'performer', 'preformer', 'ltne_sc_derived',
  ];
  NR.STOP = { early_stopping: '早期終了', max_epochs: '100 エポック上限', time_limit: '30 分上限' };
  NR.CLAIM = { gain: '0.1 dB 以上の改善', loss: '0.1 dB 以上の悪化', 'below 0.1 dB': '±0.1 dB 未満', undetermined: '判定不能' };
  NR.reduced = () => !window.matchMedia || window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // Theme: light text means a dark page.
  NR.isDark = () => {
    const root = document.querySelector('.nr') || document.body;
    const m = /rgba?\(([^)]+)\)/.exec(getComputedStyle(root).color || '');
    if (!m) return !!(window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches);
    const [r, g, b] = m[1].split(',').map((s) => Number(s.trim()) / 255);
    return 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.5;
  };

  NR.famColor = (f) => {
    if (f === 'DSP') return 'var(--color-fg)';
    const c = dash.colors || [];
    const i = NR.FAMILIES.indexOf(f);
    return c.length ? c[(i < 0 ? 0 : i) % c.length] : 'var(--color-fg)';
  };
  // Launch power is ordered, so one hue from light to dark (dark page: dark to light).
  NR.powerColor = (p) => {
    const light = { 0: '#84b9f3', 3: '#2370cd', 6: '#0e3d7e' };
    const dark = { 0: '#1757ac', 3: '#338ced', 6: '#9dc8f7' };
    return (NR.isDark() ? dark : light)[Number(p)] || 'var(--color-fg)';
  };

  // ΔQ bins for the overview: worse, no difference, then six steps of improvement.
  NR.BIN_EDGES = [0.1, 0.5, 1, 2, 4, 8];
  NR.dqBin = (v) => {
    if (v == null || !Number.isFinite(v)) return null;
    if (v <= -0.1) return 0;
    if (v < 0.1) return 1;
    let i = 2;
    for (let k = 1; k < NR.BIN_EDGES.length; k++) if (v >= NR.BIN_EDGES[k]) i = k + 2;
    return i;
  };
  NR.binColor = (i) => {
    const light = [
      ['#f6c9c9', '#191919'], ['#efefef', '#191919'], ['#cce3fd', '#191919'], ['#9dc8f7', '#191919'],
      ['#6aabf1', '#191919'], ['#338ced', '#ffffff'], ['#2370cd', '#ffffff'], ['#0f4a96', '#ffffff'],
    ];
    const dark = [
      ['#6b2a2b', '#efefef'], ['#383838', '#efefef'], ['#0e3d7e', '#efefef'], ['#1757ac', '#efefef'],
      ['#2370cd', '#ffffff'], ['#338ced', '#ffffff'], ['#6aabf1', '#191919'], ['#b6d5f8', '#191919'],
    ];
    const t = (NR.isDark() ? dark : light)[i] || ['transparent', 'var(--color-fg)'];
    return { bg: t[0], fg: t[1] };
  };

  NR.num = (v) => (v === '' || v == null ? null : Number(v));
  NR.yes = (v) => String(v) === 'true';
  NR.rows = (id) => {
    const d = dash.data(id);
    return d.status === 'ok' && Array.isArray(d.data) ? d.data : null;
  };
  NR.status = (id) => dash.data(id).status;

  NR.signed = (v, d) => {
    const s = Number(v).toFixed(d);
    return (Number(s) > 0 ? '+' : '') + s;
  };
  NR.short = (n) => {
    const a = Math.abs(n);
    if (a >= 1e9) return (n / 1e9).toFixed(2) + 'G';
    if (a >= 1e6) return (n / 1e6).toFixed(a >= 1e8 ? 0 : a >= 1e7 ? 1 : 2) + 'M';
    if (a >= 1e4) return (n / 1e3).toFixed(a >= 1e5 ? 0 : 1) + 'k';
    return Math.round(n).toLocaleString('en-US');
  };
  NR.fmt = (v, kind) => {
    if (v === '' || v == null) return kind === 'param' ? 'null' : '—';
    if (kind === 'text') return String(v);
    if (kind === 'stop') return NR.STOP[v] || String(v);
    if (kind === 'yesno') return NR.yes(v) || v === 1 || v === '1' ? 'はい' : 'いいえ';
    if (kind === 'range') {
      try {
        const a = (Array.isArray(v) ? v : JSON.parse(v)).map(Number);
        const lo = Math.min(...a), hi = Math.max(...a);
        return `${NR.signed(lo, 0)}〜${NR.signed(hi, 0)}（${a.length} 点）`;
      } catch (e) { return String(v); }
    }
    const n = Number(v);
    const dm = /^d(\d)$/.exec(kind || '');
    if (dm) return Number.isFinite(n) ? n.toLocaleString('en-US', { minimumFractionDigits: Number(dm[1]), maximumFractionDigits: Number(dm[1]) }) : String(v);
    if (kind === 'sci') return Number.isFinite(n) ? n.toExponential(2).replace('e', '×10^').replace('+', '') : String(v);
    if (kind === 'short') return Number.isFinite(n) ? NR.short(n) : String(v);
    if (kind === 'power') return Number.isFinite(n) ? NR.signed(n, 0) : String(v);
    if (kind === 'dq') return Number.isFinite(n) ? NR.signed(n, 2) : String(v);
    if (kind === 'q') return Number.isFinite(n) ? n.toFixed(2) : String(v);
    if (kind === 'int') return Number.isFinite(n) ? Math.round(n).toLocaleString('en-US') : String(v);
    if (kind === 'lr') return Number.isFinite(n) ? String(n) : String(v);
    // auto / param
    if (Array.isArray(v)) return v.join(', ');
    if (typeof v === 'string' && /^\s*[\[{]/.test(v)) {
      try {
        const j = JSON.parse(v);
        return Array.isArray(j) ? j.join(', ') : JSON.stringify(j);
      } catch (e) { return v; }
    }
    if (v === true || v === 'true') return 'はい';
    if (v === false || v === 'false') return 'いいえ';
    if (!Number.isFinite(n) || (typeof v === 'string' && v.trim() === '')) return String(v);
    if (Number.isInteger(n)) return n.toLocaleString('en-US');
    const a = Math.abs(n);
    if (a !== 0 && (a < 1e-3 || a >= 1e7)) return n.toExponential(4).replace(/\.?0+e/, 'e');
    return Number(n.toPrecision(6)).toLocaleString('en-US', { maximumFractionDigits: 6 });
  };

  NR.parseWhere = (w) => w.split('&').map((pair) => pair.split('=').map((s) => decodeURIComponent(s)));
  NR.find = (rows, where) => {
    const conds = NR.parseWhere(where);
    return rows.find((r) => conds.every(([k, v]) => String(r[k]) === v));
  };
  NR.enc = (s) => encodeURIComponent(String(s));

  NR.message = (el, status) => {
    const p = document.createElement('p');
    p.className = 'nr-muted nr-cap';
    p.textContent = status === 'error' ? 'データを読み込めませんでした。' : status === 'loading' ? '読み込み中…' : '—';
    el.replaceChildren(p);
  };

  NR.tip = (host) => {
    let t = host.querySelector(':scope > .nr-tip');
    if (!t) {
      t = document.createElement('div');
      t.className = 'nr-tip';
      t.hidden = true;
      host.appendChild(t);
    }
    return t;
  };
  NR.showTip = (host, tip, lines, x, y) => {
    tip.replaceChildren(...lines.map((l, i) => {
      const d = document.createElement('div');
      if (i === 0) {
        const b = document.createElement('b');
        b.textContent = l;
        d.appendChild(b);
      } else d.textContent = l;
      return d;
    }));
    tip.hidden = false;
    const W = host.clientWidth;
    const w = tip.offsetWidth, h = tip.offsetHeight;
    let left = x + 14;
    if (left + w > W) left = Math.max(0, x - w - 14);
    let top = y - h - 10;
    if (top < 0) top = y + 14;
    tip.style.left = `${left}px`;
    tip.style.top = `${top}px`;
  };
  NR.hideTip = (tip) => { tip.hidden = true; };

  // Play buttons: two labels inside, one shown.
  NR.setPlaying = (btn, on) => {
    if (!btn) return;
    btn.setAttribute('aria-pressed', on ? 'true' : 'false');
    btn.querySelectorAll('[data-on]').forEach((s) => { s.hidden = on; });
    btn.querySelectorAll('[data-off]').forEach((s) => { s.hidden = !on; });
  };

  // Axis text sizes come from the CSS; this only thins the domain line.
  NR.axis = (g) => g.call((s) => s.select('.domain').style('stroke', 'var(--cds-chart-axis)'));

  const paint = () => {
    document.querySelectorAll('.nr-sw[data-family]').forEach((s) => { s.style.background = NR.famColor(s.dataset.family); });
    document.querySelectorAll('.nr-sw[data-power]').forEach((s) => { s.style.background = NR.powerColor(s.dataset.power); });
    document.querySelectorAll('.nr-sw[data-bin]').forEach((s) => {
      const c = NR.binColor(Number(s.dataset.bin));
      s.style.background = c.bg;
      s.style.border = '1px solid var(--color-border-line)';
    });
  };
  paint();
  if (window.matchMedia) {
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    if (mq.addEventListener) mq.addEventListener('change', paint);
  }
  NR.paint = paint;

  // Print: open every appendix part.
  window.addEventListener('beforeprint', () => {
    document.querySelectorAll('.nr details').forEach((d) => { d.open = true; });
  });
})();

// Calculations shown on the page.
dash.calc('by_method', {
  title: '方式ごとの ΔQ（0・+3・+6 dBm）',
  description: 'runs を方式ごとにまとめ、0・+3・+6 dBm のテスト ΔQ（利得補正後）、誤り 0 件による下限かどうか、0.1 dB 基準の判定を横に並べたもの。',
  inputs: ['runs'],
  fn: (runs) => {
    const order = ['dsp_only', 'linear', 'dbp_ideal', 'dbp_1step_filtered', 'dbp_1step_unfiltered',
      'mlp', 'triplet_nn', 'cnn', 'bilstm', 'cnn_bilstm', 'transformer', 'masked_transformer',
      'nleformer', 'performer', 'preformer', 'ltne_sc_derived'];
    const out = new Map();
    for (const r of runs) {
      const p = Number(r.power_dbm);
      if (![0, 3, 6].includes(p)) continue;
      if (!out.has(r.method)) {
        const th = r.rmps_theoretical_per_pol_symbol;
        out.set(r.method, {
          method: r.method,
          label_ja: r.label_ja,
          family: r.family,
          kind: r.kind,
          rmps_th: th == null || th === '' ? null : Number(th),
          params: Number(r.params),
        });
      }
      const m = out.get(r.method);
      m['dq_' + p] = Number(r.delta_q_db);
      m['bound_' + p] = r.delta_q_kind !== 'exact';
      m['claim_' + p] = r.delta_q_claim;
    }
    return [...out.values()].sort((a, b) => order.indexOf(a.method) - order.indexOf(b.method));
  },
});

dash.calc('best_learned', {
  title: '電力ごとの学習型の最良と単段 DBP',
  description: '0・+3・+6 dBm それぞれで、学習型のうちテスト ΔQ（利得補正後）が最大の run と、同じ電力の単段 DBP（フィルタあり）の ΔQ。',
  inputs: ['runs'],
  fn: (runs) => [0, 3, 6].map((p) => {
    const at = runs.filter((r) => Number(r.power_dbm) === p);
    const learned = at.filter((r) => r.kind === 'learned');
    const best = learned.reduce((a, b) => (Number(b.delta_q_db) > Number(a.delta_q_db) ? b : a));
    const dbp = at.find((r) => r.method === 'dbp_1step_filtered');
    return {
      power_dbm: p,
      run: best.run,
      method: best.method,
      label_ja: best.label_ja,
      delta_q_db: Number(best.delta_q_db),
      rmps: Number(best.rmps_theoretical_per_pol_symbol),
      dbp1_delta_q_db: dbp ? Number(dbp.delta_q_db) : null,
      dbp1_wins: dbp ? Number(dbp.delta_q_db) > Number(best.delta_q_db) : null,
    };
  }),
});

dash.calc('summary', {
  title: '学習 run の停止理由と判定の集計',
  description: '学習型 run の停止理由・採用エポック・0.1 dB 基準の判定、全 run の利得補正による符号と判定の変化、誤り 0 件の run 数、散布図に出す点の数を数えたもの。',
  inputs: ['runs'],
  fn: (runs) => {
    const L = runs.filter((r) => r.kind === 'learned');
    const n = (rows, f) => rows.filter(f).length;
    const pts = runs.filter((r) => [0, 3, 6].includes(Number(r.power_dbm)) && r.method !== 'dsp_only');
    const methods = new Set(pts.map((r) => r.method));
    const yes = (v) => String(v) === 'true';
    const blank = (v) => v == null || v === '';
    return [{
      n_runs: runs.length,
      n_learned: L.length,
      n_capped: n(L, (r) => yes(r.budget_capped)),
      n_max_epochs: n(L, (r) => r.stop_reason === 'max_epochs'),
      n_time_limit: n(L, (r) => r.stop_reason === 'time_limit'),
      n_early: n(L, (r) => r.stop_reason === 'early_stopping'),
      n_best_at_end: n(L, (r) => yes(r.best_at_end)),
      n_small: n(L, (r) => r.delta_q_claim === 'below 0.1 dB'),
      n_sign_differs: n(runs, (r) => yes(r.delta_q_sign_differs)),
      n_claim_differs: n(runs, (r) => yes(r.delta_q_claim_differs)),
      n_bound: n(runs, (r) => yes(r.q_is_lower_bound)),
      n_points: pts.length,
      n_points_expected: methods.size * 3,
      n_points_no_executed: n(pts, (r) => blank(r.rmps_executed_per_pol_symbol)),
    }];
  },
});

(function () {
  const NR = window.NR;
  // Any element with data-draw="v" shows one value from its own data-source / data-field / data-where.
  dash.draw('v', (el) => {
    const id = (el.dataset.source || '').split(' ')[0];
    const rows = NR.rows(id);
    if (!rows) {
      el.textContent = '—';
      if (NR.status(id) !== 'loading') el.classList.remove('dash-skeleton');
      return;
    }
    const row = el.dataset.where ? NR.find(rows, el.dataset.where) : rows[Number(el.dataset.row || 0)];
    el.textContent = row ? NR.fmt(row[el.dataset.field], el.dataset.fmt || 'auto') : '—';
    el.classList.remove('dash-skeleton');
  });

  // Picks the headline sentence that the data supports.
  dash.draw('takepick', (el) => {
    const rows = NR.rows('best_learned');
    if (!rows) return;
    const all = rows.every((r) => r.dbp1_wins === true);
    document.querySelectorAll('#take-win').forEach((s) => { s.hidden = !all; });
    document.querySelectorAll('#take-mixed').forEach((s) => { s.hidden = all; });
  });
})();
