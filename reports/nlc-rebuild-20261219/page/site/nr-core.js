// Shared helpers, calculations and the generic value drawing.
(function () {
  const NR = (window.NR = window.NR || {});
  NR.state = NR.state || { mode: 'corr', x: 'th', picked: new Set(), hover: null };
  NR.POWERS = [0, 3, 6];
  NR.FAMILIES = ['DBP', 'FIR', 'MLP', 'CNN', 'RNN', 'Transformer'];
  NR.ORDER = [
    'dsp_only', 'linear', 'dbp_ideal', 'dbp_1step_filtered', 'dbp_1step_unfiltered',
    'mlp', 'triplet_nn', 'cnn', 'bilstm', 'cnn_bilstm',
    'transformer', 'masked_transformer', 'nleformer', 'performer', 'preformer', 'ltne_sc_derived',
  ];
  NR.STOP = { early_stopping: '早期終了', max_epochs: '100 エポック上限', time_limit: '30 分上限' };
  NR.CLAIM = { gain: '0.1 dB 以上の改善', loss: '0.1 dB 以上の悪化', 'below 0.1 dB': '±0.1 dB 未満', undetermined: '判定不能' };

  NR.famColor = (f) => {
    if (f === 'DSP') return 'var(--color-fg-muted)';
    const c = dash.colors || [];
    const i = NR.FAMILIES.indexOf(f);
    return c.length ? c[(i < 0 ? 0 : i) % c.length] : 'var(--color-fg)';
  };
  NR.powerColor = (p) => {
    const c = dash.colors || [];
    return c.length ? c[NR.POWERS.indexOf(Number(p)) % c.length] : 'var(--color-fg)';
  };

  NR.num = (v) => (v === '' || v == null ? null : Number(v));
  NR.bool = (v) => v === true || v === 'true';
  NR.rows = (id) => {
    const d = dash.data(id);
    return d.status === 'ok' && Array.isArray(d.data) ? d.data : null;
  };
  NR.status = (id) => dash.data(id).status;

  NR.signed = (v, d) => {
    const s = Number(v).toFixed(d);
    return (Number(s) > 0 ? '+' : '') + s;
  };
  NR.fmt = (v, kind) => {
    if (v === '' || v == null) return kind === 'param' ? 'null' : '—';
    if (kind === 'text') return String(v);
    if (kind === 'stop') return NR.STOP[v] || String(v);
    if (kind === 'yesno') return NR.bool(v) ? 'はい' : 'いいえ';
    if (kind === 'range') {
      try {
        const a = JSON.parse(v).map(Number);
        const lo = Math.min(...a), hi = Math.max(...a);
        return `${NR.signed(lo, 0)}〜${NR.signed(hi, 0)}（${a.length} 点）`;
      } catch (e) { return String(v); }
    }
    const n = Number(v);
    if (kind === 'power') return Number.isFinite(n) ? NR.signed(n, 0) : String(v);
    if (kind === 'dq') return Number.isFinite(n) ? NR.signed(n, 2) : String(v);
    if (kind === 'q') return Number.isFinite(n) ? n.toFixed(2) : String(v);
    if (kind === 'int') return Number.isFinite(n) ? Math.round(n).toLocaleString('en-US') : String(v);
    if (kind === 'lr') return Number.isFinite(n) ? String(n) : String(v);
    if (kind === 'sec') return Number.isFinite(n) ? Math.round(n).toLocaleString('en-US') : String(v);
    // auto / param
    if (typeof v === 'string' && /^\s*[\[{]/.test(v)) {
      try {
        const j = JSON.parse(v);
        return Array.isArray(j) ? j.join(', ') : JSON.stringify(j);
      } catch (e) { return v; }
    }
    if (v === 'true' || v === 'false') return v === 'true' ? 'はい' : 'いいえ';
    if (!Number.isFinite(n) || (typeof v === 'string' && v.trim() === '')) return String(v);
    if (Number.isInteger(n)) return n.toLocaleString('en-US');
    const a = Math.abs(n);
    if (a !== 0 && (a < 1e-3 || a >= 1e7)) return n.toExponential(4).replace(/\.?0+e/, 'e');
    return Number(n.toPrecision(6)).toLocaleString('en-US', { maximumFractionDigits: 6 });
  };

  NR.parseWhere = (w) =>
    w.split('&').map((pair) => pair.split('=').map((s) => decodeURIComponent(s)));
  NR.find = (rows, where) => {
    const conds = NR.parseWhere(where);
    return rows.find((r) => conds.every(([k, v]) => String(r[k]) === v));
  };
  NR.enc = (s) => encodeURIComponent(String(s));

  NR.message = (el, status) => {
    const p = document.createElement('p');
    p.className = 'nr-muted';
    p.textContent = status === 'error' ? 'データを読み込めませんでした。' : status === 'loading' ? '' : '—';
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
    tip.replaceChildren(
      ...lines.map((l, i) => {
        const d = document.createElement('div');
        if (i === 0) {
          const b = document.createElement('b');
          b.textContent = l;
          d.appendChild(b);
        } else d.textContent = l;
        return d;
      })
    );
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

  NR.active = () => {
    const s = new Set(NR.state.picked);
    if (NR.state.hover) s.add(NR.state.hover);
    return s;
  };

})();

// Calculations shown on the page, declared at the script's top level.
  dash.calc('by_method', {
    title: '方式ごとの ΔQ（0・+3・+6 dBm）',
    description: 'runs を方式ごとにまとめ、0・+3・+6 dBm のテスト ΔQ（利得補正後）と、誤り 0 件による下限かどうか、0.1 dB 基準の判定を横に並べたもの。',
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
          out.set(r.method, {
            method: r.method,
            label_ja: r.label_ja,
            family: r.family,
            kind: r.kind,
            rmps_th: r.rmps_theoretical_per_pol_symbol == null || r.rmps_theoretical_per_pol_symbol === '' ? null : Number(r.rmps_theoretical_per_pol_symbol),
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

  // Swatches whose colour comes from the theme's series colours.
  const paint = () => {
    document.querySelectorAll('.nr-sw[data-family]').forEach((s) => { s.style.background = NR.famColor(s.dataset.family); });
    document.querySelectorAll('.nr-sw[data-power]').forEach((s) => { s.style.background = NR.powerColor(s.dataset.power); });
  };
  paint();
})();
