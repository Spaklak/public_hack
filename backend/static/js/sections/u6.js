import { $, el, escapeHtml } from '../utils.js';

function drawCorrMatrix(wrap, cols, M) {
  wrap.innerHTML = '';
  const rownames = el('div', { class: 'corr-rownames' });
  cols.forEach(c => rownames.appendChild(el('div', { title: c }, c)));
  wrap.appendChild(rownames);

  const right = el('div', { style: 'display: flex; flex-direction: column; min-width: 0;' });
  const colnames = el('div', { class: 'corr-colnames', style: `grid-template-columns: repeat(${cols.length}, 1fr);` });
  cols.forEach(c => colnames.appendChild(el('div', { title: c }, c)));
  right.appendChild(colnames);

  const grid = el('div', { class: 'corr-grid', style: `grid-template-rows: repeat(${cols.length}, 28px);` });
  cols.forEach((a, i) => {
    const row = el('div', { class: 'corr-row', style: `grid-template-columns: repeat(${cols.length}, 1fr);` });
    cols.forEach((b, j) => {
      const v = (M[a] && M[a][b] != null) ? Number(M[a][b]) : (i === j ? 1 : 0);
      const cell = el('div', { class: 'corr-cell' + (i === j ? ' diag' : '') });
      if (i !== j) {
        const t = Math.min(1, Math.abs(v));
        let bg, fg;
        if (v >= 0) {
          const c = Math.round(255 * (1 - t));
          bg = `rgb(${c},${c},${c})`;
          fg = t > 0.5 ? '#fff' : '#0a0a0a';
        } else {
          const r = Math.round(255 - (255 - 215) * t);
          const g = Math.round(255 - (255 - 44) * t);
          const b2 = Math.round(255 - (255 - 13) * t);
          bg = `rgb(${r},${g},${b2})`;
          fg = t > 0.6 ? '#fff' : '#0a0a0a';
        }
        cell.style.background = bg; cell.style.color = fg;
      }
      cell.textContent = v.toFixed(2);
      row.appendChild(cell);
    });
    grid.appendChild(row);
  });
  right.appendChild(grid);
  wrap.appendChild(right);
}

export function renderU6(u6, u1, mi) {
  const pearson = u6.pearson || {};
  const spearman = u6.spearman || {};
  const matrix = $('#corr-matrix');
  const tabPearson = $('#u6-tab-pearson');
  const tabSpearman = $('#u6-tab-spearman');

  // Жёстко очищаем DOM матрицы в начале renderU6 — гарантия что никакая
  // прошлая версия (от старого state.eda) визуально не «протечёт».
  if (matrix) matrix.innerHTML = '';

  // pickOrder ограничен ключами M (не примешивает ничего извне). Сортировка
  // по MI — только перестановка, не добавление. slice(0, 8) — ограничение,
  // не дополнение. Внутренний порядок: фильтруем mi.scores_normalized строго
  // по ключам M, чтобы случайно не подтянуть удалённую колонку.
  function pickOrder(M) {
    const order = Object.keys(M);
    if (mi && mi.scores_normalized) {
      const miMap = mi.scores_normalized;
      order.sort((a, b) => (miMap[b] || 0) - (miMap[a] || 0));
    }
    return order.slice(0, 8);
  }

  function paint(method) {
    const M = method === 'spearman' ? spearman : pearson;
    const cols = Object.keys(M);
    if (!cols.length) {
      if (matrix) matrix.innerHTML = '<p class="helper-text">Числовых признаков для матрицы недостаточно.</p>';
    } else if (matrix) {
      drawCorrMatrix(matrix, pickOrder(M), M);
    }
    if (tabPearson) tabPearson.style.color = method === 'pearson' ? '' : 'var(--fg-muted)';
    if (tabSpearman) tabSpearman.style.color = method === 'spearman' ? '' : 'var(--fg-muted)';
    if (matrix) {
      const cardTitle = matrix.closest('.card')?.querySelector('.card-title');
      if (cardTitle) cardTitle.textContent = `${method === 'spearman' ? 'Spearman' : 'Pearson'} · числовые признаки`;
    }
  }

  // Init default tab + click wiring. ВАЖНО: используем .onclick = ... (а не
  // addEventListener), чтобы на каждом renderAll замыкание pearson/spearman
  // было свежим. С addEventListener старый handler удерживал устаревший
  // snapshot и переключение табов рисовало матрицу из предыдущей версии
  // датасета (например, после drop_column с колонками из старого df).
  paint('pearson');
  if (tabPearson) tabPearson.onclick = () => paint('pearson');
  if (tabSpearman) tabSpearman.onclick = () => paint('spearman');

  const meta = $('#u6-meta');
  if (meta) meta.textContent = (Object.keys(pearson).length || 0) + ' числовых колонок';

  const flags = u6.flags || {};
  const mc = flags.multicollinear_pairs || [];

  // Card-foot с кнопкой «Удалить коррелированные» — показывается только если есть избыточные пары.
  const foot = $('#u6-multicol-foot');
  const footCount = $('#u6-multicol-count');
  if (foot && footCount) {
    if (mc.length > 0) {
      foot.style.display = '';
      footCount.textContent = `${mc.length} пар с |r| > 0.9 — кандидаты на удаление`;
    } else {
      foot.style.display = 'none';
    }
  }

  const alertEl = $('#u6-alert');
  if (!alertEl) return;
  const susp = flags.suspicious_with_label || [];
  if (mc.length || susp.length) {
    alertEl.className = 'alert ' + (susp.length ? 'red' : 'amber');
    alertEl.style.display = '';
    alertEl.innerHTML = '';
    alertEl.appendChild(el('span', { class: 'dot ' + (susp.length ? 'dot-red' : 'dot-amber') }));
    const txts = [];
    if (mc.length) {
      const top = mc.slice(0, 3).map(p => `<code class="inline-formula">${escapeHtml(p.a)} ↔ ${escapeHtml(p.b)} = ${p.pearson.toFixed(2)}</code>`).join(' · ');
      txts.push(`<strong>Мультиколлинеарность</strong> · ${top}`);
    }
    if (susp.length) {
      const top = susp.slice(0, 3).map(p => `<code class="inline-formula">${escapeHtml(p.column)} · ${p.measure}=${p.value.toFixed(2)}</code>`).join(' · ');
      txts.push(`<strong>Возможная утечка</strong> · ${top}`);
    }
    alertEl.appendChild(el('div', { html: txts.join('<br>') }));
  } else {
    alertEl.className = 'alert';
    alertEl.style.display = '';
    alertEl.innerHTML = '<span class="dot dot-gray"></span><div><strong>Сильных мультиколлинеарностей не обнаружено.</strong></div>';
  }
}
