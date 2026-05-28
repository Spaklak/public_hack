import { $, el, escapeHtml, clamp } from '../utils.js';

export function renderMI(mi) {
  if (!mi) return;
  const rows = $('#a16-rows');
  if (!rows) return;

  if (mi.status) {
    rows.innerHTML = '<p class="helper-text">' + escapeHtml(mi.status) + '</p>';
    return;
  }
  const scores = mi.scores_normalized || {};
  const entries = Object.entries(scores).sort((a, b) => b[1] - a[1]);
  rows.innerHTML = '';
  entries.forEach(([name, v]) => {
    const pct = clamp(v * 100, 0, 100);
    const faint = v < 0.02 ? 'faint' : '';
    const red = v > 0.95 ? 'red' : '';
    rows.appendChild(el('div', { class: 'mi-row', html:
      `<span class="col-name" title="${escapeHtml(name)}">${escapeHtml(name)}</span>` +
      `<div class="mi-bar"><i class="${faint} ${red}" style="width: ${pct.toFixed(1)}%;"></i></div>` +
      `<span class="mi-val">${v.toFixed(3)}</span>`
    }));
  });
  const leakage = mi.flags && mi.flags.leakage_suspects && mi.flags.leakage_suspects.length;
  const leakageEl = $('#a16-leakage');
  if (leakageEl) {
    leakageEl.innerHTML = leakage
      ? `<span style="color: var(--red);">подозрение на утечку: ${mi.flags.leakage_suspects.join(', ')}</span>`
      : 'нет MI &gt; 0.95 — утечка не обнаружена';
  }

  const uninf = (mi.flags && mi.flags.uninformative) || [];
  const foot = $('#a16-foot');
  if (foot) foot.textContent = `${uninf.length} неинформативных признака — кандидаты на исключение`;
  const drop = $('#a16-drop');
  if (drop) drop.textContent = uninf.length ? `Удалить ${uninf.slice(0,3).join(', ')}${uninf.length > 3 ? '…' : ''}` : 'Удалить неинформативные';
}
