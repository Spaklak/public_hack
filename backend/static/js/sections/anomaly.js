import { $, el, escapeHtml } from '../utils.js';

// IsolationForest-based anomaly detection. Гистограмма + top-table рисуются
// из единого нормированного скора (если_score, нормирован на p99 → 1.0 ≈
// граница топ-1% аномалий).
export function renderAnomaly(an) {
  if (!an || an.status) return;

  const ifScore = an.if_score || {};
  const counts = (ifScore.histogram && ifScore.histogram.counts) || [];
  const max = Math.max(1, ...counts);
  const bars = $('#a17-bars');
  if (bars) {
    bars.innerHTML = '';
    counts.forEach((c, i) => {
      const ratio = i / (counts.length - 1 || 1);
      const cls = ratio > 0.85 ? 'red' : (ratio > 0.7 ? 'amber' : '');
      const div = el('div', { class: 'bar ' + cls });
      div.appendChild(el('i', { style: 'height: ' + ((c / max) * 100).toFixed(1) + '%;' }));
      bars.appendChild(div);
    });
  }

  const top = an.top_anomalies || [];
  const above1 = top.filter(t => (t.score || 0) > 1).length;
  const stat90 = $('#a17-stat-90');
  if (stat90) stat90.innerHTML = `${above1} <span class="unit">в топ-20</span>`;
  const statMahal = $('#a17-stat-mahal');
  if (statMahal) statMahal.innerHTML = (ifScore.mean != null) ? Number(ifScore.mean).toFixed(2) : '—';

  const tbody = $('#a17-top');
  if (tbody) {
    tbody.innerHTML = '';
    top.slice(0, 8).forEach(t => {
      const tr = el('tr');
      tr.appendChild(el('td', { class: 'mono' }, '#' + t.idx));
      tr.appendChild(el('td', { class: 'num' }, (t.score != null) ? Number(t.score).toFixed(2) : '—'));
      tr.appendChild(el('td', { html: t.label != null ? `<span class="chip">${escapeHtml(String(t.label))}</span>` : '' }));
      tbody.appendChild(tr);
    });
  }
  const foot = $('#a17-foot');
  if (foot) foot.textContent = `топ-${top.length} кандидатов · ${above1} со score > 1`;
}
