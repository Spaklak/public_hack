import { $, el, escapeHtml } from '../utils.js';
import { state } from '../state.js';

function sparklineData(p) {
  if (p.type === 'numeric' && p.histogram && p.histogram.counts) return p.histogram.counts;
  if ((p.type === 'categorical' || p.type === 'bool') && p.top_10) return p.top_10.map(x => x.count);
  if (p.type === 'text') return [1, 2, 3, 4, 6, 8, 6, 5, 3, 2, 1, 1];
  return [1, 1, 1, 1, 1];
}

export function renderU3(u3, u1) {
  const tbody = $('#u3-tbody');
  if (!tbody) return;
  tbody.innerHTML = '';
  const profiles = u3.profiles || {};
  const colsMeta = (u1 && u1.columns) || [];
  const label = u1 && u1.label_column;
  const ignore = (u1 && u1.ignore_columns) || [];
  colsMeta.forEach(meta => {
    const name = meta.name;
    const p = profiles[name];
    if (!p) return;
    const tr = el('tr');
    tr.appendChild(el('td', { html: `<span class="col-name" title="${escapeHtml(name)}">${escapeHtml(name)}</span>` }));

    let typeClass = 'type-cat';
    let typeText = p.type;
    if (p.type === 'numeric') { typeClass = 'type-num'; typeText = (meta.dtype === 'numeric') ? 'числовой' : p.type; }
    else if (p.type === 'bool') { typeClass = 'type-bin'; typeText = 'bool'; }
    else if (p.type === 'text') { typeClass = 'type-id'; typeText = 'текст'; }
    else if (p.type === 'categorical') { typeClass = 'type-cat'; typeText = 'категориальный'; }
    tr.appendChild(el('td', { html: `<span class="type-pill ${typeClass}">${escapeHtml(typeText)}</span>` }));

    const u2Col = ((state.eda && state.eda.metrics && state.eda.metrics.U2 && state.eda.metrics.U2.columns) || []).find(c => c.name === name);
    const missPct = u2Col ? (u2Col.missing_pct * 100) : 0;
    const missCell = el('td', { class: 'mono' });
    if (missPct >= 50) missCell.innerHTML = `<span style="color: var(--red);">${missPct.toFixed(1)}%</span>`;
    else if (missPct >= 5) missCell.innerHTML = `<span style="color: var(--amber);">${missPct.toFixed(1)}%</span>`;
    else missCell.textContent = missPct.toFixed(1) + '%';
    tr.appendChild(missCell);

    const uniqPct = u2Col ? (u2Col.unique_pct * 100) : 0;
    const nUniq = p.n_unique != null ? p.n_unique : (p.top_10 ? p.top_10.length : '—');
    tr.appendChild(el('td', { class: 'mono' }, `${nUniq} (${uniqPct.toFixed(0)}%)`));

    const sparkTd = el('td');
    const spark = el('div', { class: 'spark' });
    const data = sparklineData(p);
    const max = Math.max(1, ...data);
    data.forEach(v => spark.appendChild(el('i', { style: `height: ${((v / max) * 100).toFixed(1)}%;` })));
    sparkTd.appendChild(spark);
    tr.appendChild(sparkTd);

    const meanStr = p.type === 'numeric' ? (p.mean != null ? p.mean.toFixed(2) : '—')
                   : (p.top_10 && p.top_10[0]) ? `мода = ${p.top_10[0].value}` : '—';
    tr.appendChild(el('td', { class: 'num' }, meanStr));

    const outl = p.type === 'numeric' ? (p.z3_outliers != null ? String(p.z3_outliers) : '—') : '—';
    tr.appendChild(el('td', { class: 'num' }, outl));

    const noteCell = el('td');
    if (label && name === label) noteCell.innerHTML = '<span class="badge badge-blue">метка</span>';
    else if (ignore.includes(name)) noteCell.innerHTML = '<span class="badge badge-amber">игнор</span>';
    else if (u2Col && u2Col.flags && u2Col.flags.includes('id_like')) noteCell.innerHTML = '<span class="badge badge-amber">вероятный ID</span>';
    else if (u2Col && u2Col.flags && u2Col.flags.includes('mostly_missing')) noteCell.innerHTML = '<span class="badge badge-red">на удаление</span>';
    else if (u2Col && u2Col.flags && u2Col.flags.includes('constant_like')) noteCell.innerHTML = '<span class="badge badge-amber">константа</span>';
    else if (p.type === 'categorical' && p.n_unique && p.n_unique > 50) noteCell.innerHTML = '<span class="badge badge-amber">выс. кардинальность</span>';
    tr.appendChild(noteCell);

    tbody.appendChild(tr);
  });
}
