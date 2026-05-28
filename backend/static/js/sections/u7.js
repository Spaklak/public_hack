import { $, el, escapeHtml } from '../utils.js';
import { state } from '../state.js';

const STRATEGY_OPTIONS = [
  { value: 'label',         label: 'label' },
  { value: 'label_ordered', label: 'label · ordered' },
  { value: 'ohe',           label: 'one-hot' },
  { value: 'target',        label: 'target' },
  { value: 'embedding',     label: 'embedding' },
  { value: 'drop_or_id',    label: 'drop / id' },
];

const STRATEGY_CLASS = {
  'label':         'enc-label',
  'label_ordered': 'enc-label',
  'ohe':           'enc-ohe',
  'target':        'enc-target',
  'embedding':     'enc-embedding',
  'drop_or_id':    'enc-drop',
};

function buildStrategySelect(colName, currentStrategy) {
  const sel = el('select', {
    class: `enc-select enc-badge ${STRATEGY_CLASS[currentStrategy] || ''}`,
    'data-u7-col': colName,
    'data-hint': 'enc-' + (currentStrategy || 'drop_or_id'),
    title: 'Кодирование для этой колонки',
  });
  STRATEGY_OPTIONS.forEach(opt => {
    const optEl = el('option', { value: opt.value }, opt.label);
    if (opt.value === currentStrategy) optEl.selected = true;
    sel.appendChild(optEl);
  });
  sel.addEventListener('change', () => {
    state.u7Overrides[colName] = sel.value;
    sel.className = `enc-select enc-badge ${STRATEGY_CLASS[sel.value] || ''}`;
    sel.setAttribute('data-hint', 'enc-' + sel.value);
  });
  return sel;
}

// Bug 1 fix: U7 must persist across re-renders. Section is always kept visible,
// stale content is preserved when the new payload is missing (e.g. after Shadow
// run which doesn't recompute U7 — see services/shadow.py · run_shadow).
export function renderU7(u7) {
  const section = document.getElementById('u7');
  if (section) section.style.display = '';

  const tbody = $('#u7-tbody');
  const summary = $('#u7-summary');
  const foot = $('#u7-foot');

  if (!u7 || u7.status === 'error') {
    if (summary && !tbody?.querySelector('tr')) {
      summary.textContent = u7?.status === 'error'
        ? 'данные U7 недоступны'
        : (summary.textContent || '—');
    }
    return;
  }

  const cols = u7.columns || {};
  const entries = Object.entries(cols);
  const sum = u7.summary || {};
  if (summary) {
    summary.textContent =
      `${sum.n_categorical || entries.length} колонок · ` +
      `${sum.n_high_cardinality || 0} выс. кардинальности · ` +
      `${sum.n_target_candidates || 0} target-кандидатов`;
  }

  if (!tbody) return;
  tbody.innerHTML = '';
  if (!entries.length) {
    tbody.appendChild(el('tr', null,
      el('td', { colspan: '6', style: 'text-align:center; color: var(--fg-muted); padding: 18px;' },
        'Категориальных признаков не найдено.')));
  } else {
    entries.forEach(([name, c]) => {
      const tr = el('tr');
      const labelMark = c.is_label ? ' <span class="badge badge-blue" style="margin-left:4px;">метка</span>' : '';
      tr.appendChild(el('td', { html: `<span class="col-name" title="${escapeHtml(name)}">${escapeHtml(name)}</span>${labelMark}` }));

      const cardCls = c.cardinality > 200 ? 'red' : (c.cardinality > 30 ? 'amber' : '');
      const cardCell = el('td', { class: 'num mono' });
      cardCell.innerHTML = cardCls
        ? `<span style="color: var(--${cardCls});">${c.cardinality}</span>`
        : `${c.cardinality}`;
      tr.appendChild(cardCell);

      const rare = Number(c.rare_share || 0);
      const rareCell = el('td', { class: 'num mono' });
      rareCell.textContent = (rare * 100).toFixed(1) + '%';
      if (rare > 0.2) rareCell.style.color = 'var(--amber)';
      tr.appendChild(rareCell);

      const cramers = Number(c.cramers_v || 0);
      const crCell = el('td', { class: 'num mono' });
      crCell.textContent = cramers.toFixed(2);
      if (cramers >= 0.3) crCell.style.color = 'var(--green)';
      tr.appendChild(crCell);

      // Strategy cell: select-dropdown с дефолтом = recommended_encoding,
      // переопределение хранится в state.u7Overrides[col].
      const stratCell = el('td');
      if (c.is_label) {
        stratCell.innerHTML = '<span class="enc-badge enc-drop">— не нужно —</span>';
      } else {
        const current = state.u7Overrides[name] || c.recommended_encoding || 'ohe';
        stratCell.appendChild(buildStrategySelect(name, current));
      }
      tr.appendChild(stratCell);

      tr.appendChild(el('td', { html: `<span style="color: var(--fg-secondary); font-size: var(--fs-sm);">${escapeHtml(c.reason || '')}</span>` }));
      tbody.appendChild(tr);
    });
  }
  if (foot) {
    const overridesCount = Object.keys(state.u7Overrides).length;
    foot.textContent =
      `${sum.n_drop_candidates || 0} drop/ID-кандидатов · ` +
      `${sum.n_target_candidates || 0} с сильной связью с меткой` +
      (overridesCount ? ` · ${overridesCount} переопределено` : '');
  }
}
