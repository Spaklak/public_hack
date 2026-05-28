import { $, el, escapeHtml } from '../utils.js';

// U8 · IQR-based outliers. Defensive like U7: section stays visible across re-renders,
// the existing table isn't cleared on missing/error payloads.
export function renderU8(u8) {
  const section = document.getElementById('u8');
  if (section) section.style.display = '';

  const tbody = $('#u8-tbody');
  const summary = $('#u8-summary');
  const foot = $('#u8-foot');

  if (!u8 || u8.status === 'error') {
    if (summary && !tbody?.querySelector('tr')) {
      summary.textContent = u8?.status === 'error' ? 'данные U8 недоступны' : (summary.textContent || '—');
    }
    return;
  }

  const cols = u8.columns || {};
  const entries = Object.entries(cols);
  const rowsAny = u8.rows_with_any_outlier || 0;
  const rowsAnyPct = ((u8.rows_with_any_outlier_pct || 0) * 100).toFixed(1);

  if (summary) {
    summary.textContent =
      `${entries.length} числовых · ${rowsAny} строк с ≥1 выбросом (${rowsAnyPct}%) · метод IQR · k=${u8.k}`;
  }

  if (!tbody) return;
  tbody.innerHTML = '';

  if (!entries.length) {
    tbody.appendChild(el('tr', null,
      el('td', { colspan: '9', style: 'text-align:center; color: var(--fg-muted); padding: 18px;' },
        'Числовых признаков не найдено.')));
    if (foot) foot.textContent = '—';
    return;
  }

  // Sort by total outliers desc, so worst columns are at top.
  entries.sort((a, b) => (b[1].n_total || 0) - (a[1].n_total || 0));

  let topProblemCount = 0;
  entries.forEach(([name, c]) => {
    const tr = el('tr');
    tr.appendChild(el('td', { html: `<span class="col-name" title="${escapeHtml(name)}">${escapeHtml(name)}</span>` }));

    if (c.flat) {
      // Zero IQR — column is constant or near-constant; skip outlier columns gracefully.
      tr.appendChild(el('td', { class: 'num mono', style: 'color: var(--fg-muted);' }, '0'));
      tr.appendChild(el('td', { class: 'num mono', style: 'color: var(--fg-muted);' }, '—'));
      tr.appendChild(el('td', { class: 'num mono', style: 'color: var(--fg-muted);' }, '—'));
      tr.appendChild(el('td', { class: 'num mono', style: 'color: var(--fg-muted);' }, '—'));
      tr.appendChild(el('td', { class: 'num mono', style: 'color: var(--fg-muted);' }, '—'));
      tr.appendChild(el('td', { class: 'num mono', style: 'color: var(--fg-muted);' }, '—'));
      tr.appendChild(el('td', { class: 'num mono', style: 'color: var(--fg-muted);' }, '—'));
      tr.appendChild(el('td', { class: 'num mono', style: 'color: var(--fg-muted);' }, String(c.z3_count || 0)));
      tbody.appendChild(tr);
      return;
    }

    tr.appendChild(el('td', { class: 'num mono' }, Number(c.iqr).toFixed(2)));
    tr.appendChild(el('td', { class: 'num mono' }, Number(c.lower_bound).toFixed(2)));
    tr.appendChild(el('td', { class: 'num mono' }, Number(c.upper_bound).toFixed(2)));

    const nLow = c.n_low || 0;
    const nHigh = c.n_high || 0;
    const nTotal = c.n_total || 0;

    const lowCell = el('td', { class: 'num mono' });
    lowCell.textContent = String(nLow);
    if (nLow > 0) lowCell.style.color = 'var(--amber)';
    tr.appendChild(lowCell);

    const highCell = el('td', { class: 'num mono' });
    highCell.textContent = String(nHigh);
    if (nHigh > 0) highCell.style.color = 'var(--amber)';
    tr.appendChild(highCell);

    const totalCell = el('td', { class: 'num mono' });
    totalCell.textContent = String(nTotal);
    if (nTotal >= 50) totalCell.style.color = 'var(--red)';
    else if (nTotal > 0) totalCell.style.color = 'var(--amber)';
    tr.appendChild(totalCell);

    if (nTotal > 0) topProblemCount += 1;

    const pct = (c.pct || 0) * 100;
    const pctCell = el('td', { class: 'num mono' });
    pctCell.textContent = pct.toFixed(1) + '%';
    if (pct >= 5) pctCell.style.color = 'var(--red)';
    else if (pct >= 1) pctCell.style.color = 'var(--amber)';
    tr.appendChild(pctCell);

    const z3Cell = el('td', { class: 'num mono', style: 'color: var(--fg-muted);' });
    z3Cell.textContent = String(c.z3_count || 0);
    tr.appendChild(z3Cell);

    tbody.appendChild(tr);
  });

  if (foot) {
    foot.textContent =
      `${topProblemCount} колонок с выбросами · ${rowsAny} строк затронуто (${rowsAnyPct}%) · по убыванию числа выбросов`;
  }
}
