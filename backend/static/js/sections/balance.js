import { $, el, escapeHtml } from '../utils.js';

export function renderBalance(b) {
  if (!b) return;
  if (b.status === 'no_label' || b.status === 'empty_label') {
    const irEl = $('#a15-ir'); if (irEl) irEl.textContent = '—';
    const defEl = $('#a15-deficit'); if (defEl) defEl.textContent = '—';
    const a = $('#a15-alert'); if (a) a.style.display = 'none';
    return;
  }
  const classes = b.classes || [];
  const p = b.p_emp || {};
  const cnt = b.counts || {};
  const target = b.target_distribution || {};
  const tval = Object.values(target)[0] || (1 / Math.max(classes.length, 1));
  const targetLine = $('#a15-target-line');
  if (targetLine) targetLine.textContent = `цель = равномерное · ${tval.toFixed(2)}`;

  const rows = $('#a15-classes');
  if (rows) {
    rows.innerHTML = '';
    classes.forEach((c, i) => {
      const pct = (p[c] || 0) * 100;
      const targetPct = (target[c] || tval) * 100;
      const fillCls = pct < targetPct * 0.75 ? 'amber' : (pct < targetPct * 0.5 ? 'red' : '');
      rows.appendChild(el('div', { class: 'class-row', html:
        `<div class="class-label">${escapeHtml(c)} <span class="chip">y = ${i}</span></div>` +
        `<div class="class-bar-wrap"><div class="fill ${fillCls}" style="width: ${pct.toFixed(1)}%;"></div><div class="target" style="left: ${targetPct.toFixed(1)}%;"></div></div>` +
        `<div class="class-count">${cnt[c] || 0} · ${pct.toFixed(1)}%</div>`
      }));
    });
  }

  const ir = b.IR;
  const def = b.deficit_per_class || {};
  const maxDeficit = Math.max(0, ...Object.values(def));
  const irEl = $('#a15-ir'); if (irEl) irEl.textContent = ir != null ? (ir.toFixed(2) + '×') : '—';
  const defEl = $('#a15-deficit'); if (defEl) defEl.textContent = (maxDeficit * 100).toFixed(1) + '%';

  const tbody = $('#a15-deficit-rows');
  if (tbody) {
    tbody.innerHTML = '';
    classes.forEach(c => {
      const d = def[c] || 0;
      const pct = (p[c] || 0) * 100;
      const cls = d > 0.4 ? 'red' : (d > 0.15 ? 'amber' : '');
      const tr = el('tr');
      tr.appendChild(el('td', { class: 'mono' }, c));
      tr.appendChild(el('td', { class: 'num' }, String(cnt[c] || 0)));
      tr.appendChild(el('td', { class: 'num' }, pct.toFixed(1) + '%'));
      tr.appendChild(el('td', { class: 'num' }, (d * 100).toFixed(1) + '%'));
      const barTd = el('td', { html:
        `<div class="cell-bar"><span class="bar"><i class="${cls}" style="width: ${Math.min(100, d * 100).toFixed(1)}%;"></i></span></div>`
      });
      tr.appendChild(barTd);
      tbody.appendChild(tr);
    });
  }

  const a = $('#a15-alert');
  const at = $('#a15-alert-text');
  const dot = a ? a.querySelector('.dot') : null;
  if (a && at && classes.length >= 2) {
    a.style.display = '';
    const irStr = ir != null ? ir.toFixed(2) : '—';
    const defStr = (maxDeficit * 100).toFixed(1);
    if (maxDeficit > 0.4) {
      a.className = 'alert red';
      if (dot) dot.className = 'dot dot-red';
      at.innerHTML = `<strong>Сильный дефицит классов.</strong>` +
        ` <span style="color: var(--fg-secondary);">IR=${irStr}, макс. дефицит ${defStr}%. Компенсация через <code class="inline-formula">class_weight='balanced'</code> либо балансировка дефицитного класса.</span>`;
    } else if (maxDeficit > 0.15) {
      a.className = 'alert amber';
      if (dot) dot.className = 'dot dot-amber';
      at.innerHTML = `<strong>Заметный дефицит классов.</strong>` +
        ` <span style="color: var(--fg-secondary);">IR=${irStr}, макс. дефицит ${defStr}%. Компенсация через <code class="inline-formula">class_weight='balanced'</code> либо балансировка дефицитного класса.</span>`;
    } else {
      a.className = 'alert';
      if (dot) dot.className = 'dot dot-gray';
      at.innerHTML = `<strong>Классы распределены ровно.</strong>` +
        ` <span style="color: var(--fg-secondary);">IR=${irStr}, макс. дефицит ${defStr}%. Можно подровнять классы, если хочется идеального равенства.</span>`;
    }
  } else if (a) {
    a.style.display = 'none';
  }
}
