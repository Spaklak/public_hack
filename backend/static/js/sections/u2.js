import { $, el, escapeHtml } from '../utils.js';
import { runAction } from '../actions.js';

export function renderU2(u2, u1) {
  const cols = u2.columns || [];
  const colsCount = $('#u2-cols-count');
  if (colsCount) colsCount.textContent = cols.length + ' колонок';

  const bars = $('#u2-bars');
  if (!bars) return;
  bars.innerHTML = '';
  const sorted = cols.slice().sort((a, b) => (b.missing_pct || 0) - (a.missing_pct || 0));
  sorted.slice(0, 20).forEach(c => {
    const pct = (c.missing_pct || 0) * 100;
    const filledPct = 100 - pct;
    const row = el('div', { class: 'missing-row' }, [
      el('span', { class: 'col-name', title: c.name }, c.name),
      el('div', { class: 'missing-bar', html:
        `<div class="seg filled" style="width: ${filledPct.toFixed(1)}%;"></div>` +
        (pct > 0 ? `<div class="seg empty" style="width: ${pct.toFixed(1)}%;"></div>` : '')
      }),
      el('span', { class: 'pct' }, pct.toFixed(1) + '%'),
    ]);
    bars.appendChild(row);
  });

  const susp = u2.suspicious || { id_like: [], constant_like: [], mostly_missing: [] };
  const list = $('#u2-suspicious');
  if (list) {
    list.innerHTML = '';
    const groups = [
      ['id_like', 'ID-подобные (≈100% уникальные)', 'red'],
      ['constant_like', 'Константа (>99% одно значение)', 'amber'],
      ['mostly_missing', '>50% пропусков', 'amber'],
    ];
    let any = false;
    groups.forEach(([key, label, color]) => {
      const arr = susp[key] || [];
      if (!arr.length) return;
      any = true;
      const row = el('div', { style: 'margin-bottom: 10px;' });
      row.appendChild(el('div', { class: 'label-mono', style: 'margin-bottom: 4px;' }, label));
      const wrap = el('div', { style: 'display:flex; flex-wrap: wrap; gap:4px;' });
      arr.forEach(name => {
        // Removable chip: badge text + × button. Click on × triggers drop_column directly.
        const chip = el('span', {
          class: `badge badge-removable badge-${color}`,
          title: name,
        });
        chip.appendChild(el('span', { class: 'chip-label' }, name));
        const xBtn = el('button', {
          type: 'button',
          class: 'chip-x',
          'data-drop-col': name,
          'aria-label': `удалить колонку ${name}`,
          title: 'Удалить колонку (drop_column)',
        }, '×');
        chip.appendChild(xBtn);
        wrap.appendChild(chip);
      });
      row.appendChild(wrap);
      list.appendChild(row);
    });
    if (!any) {
      list.appendChild(el('p', { class: 'helper-text', style: 'margin:0;' }, 'Подозрительных колонок не найдено.'));
    }
  }

  const alertEl = $('#u2-alert');
  const mostMiss = sorted.find(c => (c.missing_pct || 0) > 0.5);
  if (alertEl) {
    if (mostMiss) {
      alertEl.className = 'alert amber';
      alertEl.style.display = '';
      alertEl.innerHTML = '';
      alertEl.appendChild(el('span', { class: 'dot dot-amber' }));
      alertEl.appendChild(el('div', { html:
        `<strong>${escapeHtml(mostMiss.name)} · ${(mostMiss.missing_pct*100).toFixed(1)}% пропусков</strong> ` +
        `<span style="color: var(--fg-secondary);"> · колонка может быть исключена из обучения. Альтернатива — бинарная "есть значение / нет".</span>`
      }));
      const act = el('div', { class: 'actions' });
      const b1 = el('button', { class: 'btn btn-sm', 'data-coming-soon': 'Открыть колонку в детальном профиле с настройкой стратегии заполнения.' }, 'Детали');
      const b2 = el('button', { class: 'btn btn-sm', 'data-coming-soon': 'Применить действие в один клик: создаст новую версию датасета и пересчитает метрики.' }, 'Применить');
      act.append(b1, b2);
      alertEl.appendChild(act);
    } else {
      alertEl.style.display = 'none';
    }
  }

  const foot = $('#u2-foot');
  if (foot) foot.textContent = `${(susp.id_like||[]).length + (susp.constant_like||[]).length + (susp.mostly_missing||[]).length} кандидата на действие`;
}

// Глобальный listener на × — навешивается один раз на document.
// Срабатывает раньше глобального data-coming-soon обработчика (тот висит на document
// тоже, но без stopPropagation наш всё равно отработает; добавим stopPropagation
// для надёжности).
if (!window.__u2DropListenerInstalled) {
  window.__u2DropListenerInstalled = true;
  document.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-drop-col]');
    if (!btn) return;
    e.preventDefault();
    e.stopPropagation();
    const col = btn.getAttribute('data-drop-col');
    if (!col) return;
    runAction('drop_column', { columns: [col] }, `Удалить колонку «${col}»`);
  }, true);  // capture phase — выше data-coming-soon
}
