import { $, el, fmtNum } from '../utils.js';
import { state } from '../state.js';

export function renderU5(u5) {
  const meanEl = $('#u5-mean');
  if (meanEl) meanEl.textContent = (u5.mean != null) ? Number(u5.mean).toFixed(2) : '—';
  const metaEl = $('#u5-meta');
  if (metaEl) metaEl.textContent = `бинов · 20 · p10=${fmtNum(u5.p10,2)} · p90=${fmtNum(u5.p90,2)}`;

  const bars = $('#u5-bars');
  if (bars) {
    bars.innerHTML = '';
    const counts = (u5.histogram && u5.histogram.counts) || [];
    const max = Math.max(1, ...counts);
    counts.forEach((c, i) => {
      const ratio = (i + 1) / counts.length;
      const cls = ratio <= 0.3 ? 'red' : (ratio <= 0.6 ? 'amber' : '');
      const h = ((c / max) * 100).toFixed(1);
      const div = el('div', { class: 'bar ' + cls });
      div.appendChild(el('i', { style: 'height: ' + h + '%;' }));
      bars.appendChild(div);
    });
  }

  const legend = $('#u5-legend');
  if (legend) {
    legend.innerHTML = '';
    legend.appendChild(el('span', { html: `<span class="dot dot-red" style="margin-right:4px;"></span>Q &lt; 0.3 · ${u5.below_03 || 0} объектов` }));
    legend.appendChild(el('span', { html: `<span class="dot dot-amber" style="margin-right:4px;"></span>0.3 ≤ Q &lt; 0.5 · ${(u5.below_05 || 0) - (u5.below_03 || 0)} объектов` }));
    legend.appendChild(el('span', { html: `<span class="dot" style="background: var(--fg); margin-right:4px;"></span>Q ≥ 0.5 · ${(state.u1 ? state.u1.n_rows : 0) - (u5.below_05 || 0)} объектов` }));
  }

  const bk = $('#u5-breakdown');
  if (bk) {
    bk.innerHTML = '';
    const comps = u5.components_mean || {};
    [
      ['missing_penalty', 'Пропуски', 'вес 0.4 · доля NaN'],
      ['numeric_outlier_penalty', 'Выбросы (z > 3)', 'вес 0.3 · число числовых полей с |z|>3'],
      ['categorical_invalid_penalty', 'Редкие категории', 'вес 0.2 · частота < 5'],
      ['duplicate_penalty', 'Близость к дубликатам', 'вес 0.1'],
    ].forEach(([k, label, sub]) => {
      const v = comps[k];
      bk.appendChild(el('div', { class: 'q-row', html:
        `<div><span class="label">${label}</span>` +
        `<div style="font-family: var(--font-mono); font-size: 10px; color: var(--fg-muted); margin-top: 2px;">${sub}</div></div>` +
        `<span class="count">${v != null ? '−' + (v).toFixed(3) : '—'}</span>`
      }));
    });
  }

  const exclude = $('#u5-exclude');
  if (exclude) exclude.textContent = `Исключить ${u5.below_03 || 0}`;
}
