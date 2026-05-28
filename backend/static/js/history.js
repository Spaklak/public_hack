// История версий датасета — git-like timeline с возможностью переключаться (checkout).
//
// Модель данных приходит из GET /datasets/{vid}/lineage:
//   versions: [{version_id, parent_version_id, action_name, action_params,
//               created_at, n_rows, n_cols, n_features, key_metrics,
//               is_on_current_path, is_current}, ...]
//   current_version_id, origin_version_id
//
// Семантика «отката»: НЕ удаляет последующие версии — просто меняет cursor
// (state.versionId) на выбранную. Если после этого пользователь запустит action,
// родителем новой версии станет та, на которую он переключился. Так образуется
// ветка — старые «обогнавшие» версии остаются доступными в той же истории, но
// помечаются is_on_current_path=false.

import { el, escapeHtml } from './utils.js';
import { API } from './api.js';
import { state, STORAGE_KEY_VID } from './state.js';
import { toast } from './toast.js';
import { renderAll } from './sections/all.js';
import { resetAiCardUi } from './ai-card.js';

// ---- человекочитаемые названия action'ов ----

const ACTION_LABELS = {
  drop_column:        'Удаление колонки',
  fill_missing:       'Заполнение пропусков',
  remove_duplicates:  'Удаление дубликатов',
  filter_quality:     'Фильтр по качеству',
  fix_label:          'Правка метки',
  drop_outliers:      'Удаление выбросов',
  apply_encoding:     'Кодирование категориальных',
};

const ACTION_ICONS = {
  drop_column:        '✂',
  fill_missing:       '◐',
  remove_duplicates:  '⎘',
  filter_quality:     '◊',
  fix_label:          '✎',
  drop_outliers:      '☉',
  apply_encoding:     '⇨',
  upload:             '↑',  // первая версия (без action_name)
};

function actionLabel(action_name) {
  if (!action_name) return 'Исходный аплоад';
  return ACTION_LABELS[action_name] || action_name;
}

function actionIcon(action_name) {
  if (!action_name) return ACTION_ICONS.upload;
  return ACTION_ICONS[action_name] || '●';
}

function shortParams(params) {
  if (!params || typeof params !== 'object') return '';
  // Несколько частых паттернов
  if (Array.isArray(params.columns) && params.columns.length) {
    return params.columns.length === 1
      ? `«${params.columns[0]}»`
      : `${params.columns.length} колонок: ${params.columns.slice(0, 2).join(', ')}${params.columns.length > 2 ? '…' : ''}`;
  }
  if (params.column && params.strategy) {
    return `«${params.column}» → ${params.strategy}`;
  }
  if (params.threshold != null) return `порог ${params.threshold}`;
  if (params.k != null) return `k = ${params.k}`;
  if (params.epsilon != null) return `ε = ${params.epsilon}`;
  if (params.strategies && typeof params.strategies === 'object') {
    const n = Object.keys(params.strategies).length;
    return `${n} стратегий`;
  }
  if (Array.isArray(params.changes) && params.changes.length) {
    return `${params.changes.length} строк`;
  }
  // Fallback: компактный JSON.
  try {
    const s = JSON.stringify(params);
    return s.length > 60 ? s.slice(0, 57) + '…' : s;
  } catch { return ''; }
}

function fmtTime(iso) {
  if (!iso) return '—';
  try {
    const d = new Date(iso);
    if (isNaN(d.getTime())) return '—';
    const h = d.getHours().toString().padStart(2, '0');
    const m = d.getMinutes().toString().padStart(2, '0');
    const s = d.getSeconds().toString().padStart(2, '0');
    const today = new Date();
    const sameDay = d.toDateString() === today.toDateString();
    if (sameDay) return `сегодня · ${h}:${m}:${s}`;
    const date = d.toLocaleDateString();
    return `${date} · ${h}:${m}`;
  } catch { return iso; }
}

function fmtKeyMetric(name, value) {
  if (value == null) return null;
  const labels = {
    n_rows:           'строки',
    n_cols:           'активные',
    mean_quality:     'Q̄',
    ir:               'IR',
    exact_duplicates: 'дубли',
    mean_p_err:       'p_err',
  };
  const lbl = labels[name] || name;
  const v = typeof value === 'number' ? Number(value.toFixed(name === 'mean_quality' ? 3 : 2)) : value;
  return `${lbl}: ${v}`;
}

// ---- открытие модалки ----

export async function openHistoryModal() {
  if (!state.versionId) {
    toast('история', 'нет активного датасета');
    return;
  }

  // Backdrop + модальная карточка.
  const backdrop = el('div', { class: 'modal-backdrop' });
  const modal = el('div', { class: 'modal modal-history', role: 'dialog', 'aria-modal': 'true' });
  backdrop.appendChild(modal);

  const head = el('div', { class: 'modal-head' });
  head.appendChild(el('h3', null, 'История изменений'));
  const closeBtn = el('button', { class: 'modal-close', type: 'button', 'aria-label': 'Закрыть' }, '×');
  head.appendChild(closeBtn);
  modal.appendChild(head);

  const body = el('div', { class: 'modal-body' });
  body.appendChild(el('p', { class: 'modal-sub' },
    'Каждое действие создаёт новую версию датасета. Клик по строке возвращает к выбранной версии — последующие изменения не теряются и остаются доступны в этой же истории (как ветки в git).'));

  const listWrap = el('div', { class: 'history-list' });
  listWrap.appendChild(el('div', { class: 'history-loading' }, 'Загрузка истории…'));
  body.appendChild(listWrap);
  modal.appendChild(body);

  const foot = el('div', { class: 'modal-foot' });
  const closeFoot = el('button', { class: 'btn btn-sm', type: 'button' }, 'Закрыть');
  foot.appendChild(closeFoot);
  modal.appendChild(foot);

  function cleanup() {
    backdrop.remove();
    document.removeEventListener('keydown', onKey);
  }
  function onKey(e) { if (e.key === 'Escape') cleanup(); }
  document.addEventListener('keydown', onKey);
  closeBtn.addEventListener('click', cleanup);
  closeFoot.addEventListener('click', cleanup);
  backdrop.addEventListener('mousedown', (e) => { if (e.target === backdrop) cleanup(); });

  document.body.appendChild(backdrop);

  // Грузим lineage.
  try {
    const resp = await fetch(`${API}/datasets/${state.versionId}/lineage`);
    if (!resp.ok) throw new Error(await resp.text());
    const data = await resp.json();
    const versions = Array.isArray(data.versions) ? data.versions : [];
    if (!versions.length) {
      listWrap.innerHTML = '';
      listWrap.appendChild(el('p', { class: 'helper-text', style: 'margin:0;' }, 'История пуста.'));
      return;
    }
    // Рисуем newest first, чтобы текущая была вверху.
    const sorted = versions.slice().sort((a, b) => (a.created_at < b.created_at ? 1 : -1));
    listWrap.innerHTML = '';
    sorted.forEach((v, idx) => {
      listWrap.appendChild(buildHistoryItem(v, idx === sorted.length - 1, cleanup));
    });
  } catch (e) {
    listWrap.innerHTML = '';
    listWrap.appendChild(el('p', { class: 'helper-text', style: 'color: var(--red);' },
      'Не удалось загрузить историю: ' + (e.message || String(e))));
  }
}

function buildHistoryItem(v, isLast, cleanup) {
  const classes = ['history-item'];
  if (v.is_current)          classes.push('history-current');
  if (!v.is_on_current_path) classes.push('history-off-path');

  const row = el('div', { class: classes.join(' '), 'data-vid': v.version_id });

  // Левая иконка-точка таймлайна
  const dot = el('div', { class: 'history-dot' });
  dot.appendChild(el('span', { class: 'history-icon' }, actionIcon(v.action_name)));
  if (!isLast) dot.appendChild(el('div', { class: 'history-line' }));
  row.appendChild(dot);

  // Контент
  const main = el('div', { class: 'history-main' });

  const titleRow = el('div', { class: 'history-title-row' });
  titleRow.appendChild(el('span', { class: 'history-title' }, actionLabel(v.action_name)));
  const params = shortParams(v.action_params);
  if (params) titleRow.appendChild(el('span', { class: 'history-params' }, params));
  if (v.is_current)         titleRow.appendChild(el('span', { class: 'badge badge-blue' }, 'текущая'));
  if (!v.is_on_current_path) titleRow.appendChild(el('span', { class: 'badge badge-amber' }, 'ветка'));
  main.appendChild(titleRow);

  const meta = el('div', { class: 'history-meta' });
  meta.appendChild(el('span', { class: 'history-time' }, fmtTime(v.created_at)));
  meta.appendChild(el('span', { class: 'history-dim' },
    `${v.n_rows} × ${(v.n_features != null ? v.n_features : v.n_cols)}`));
  meta.appendChild(el('span', { class: 'history-hash mono' }, 'v' + v.version_id.slice(0, 6)));
  main.appendChild(meta);

  // Метрики строкой
  const km = v.key_metrics || {};
  const metricParts = [];
  for (const k of ['mean_quality', 'ir', 'exact_duplicates', 'mean_p_err']) {
    const piece = fmtKeyMetric(k, km[k]);
    if (piece) metricParts.push(piece);
  }
  if (metricParts.length) {
    main.appendChild(el('div', { class: 'history-metrics' }, metricParts.join(' · ')));
  }

  row.appendChild(main);

  // Кнопка checkout (правая часть)
  const actions = el('div', { class: 'history-actions' });
  if (v.is_current) {
    actions.appendChild(el('span', { class: 'history-cur-mark' }, 'вы здесь'));
  } else {
    const btn = el('button', { class: 'btn btn-sm', type: 'button' }, 'Откатиться');
    btn.addEventListener('click', async () => {
      btn.disabled = true;
      btn.textContent = 'Переключение…';
      const ok = await checkoutVersion(v.version_id);
      if (ok) cleanup();
      else { btn.disabled = false; btn.textContent = 'Откатиться'; }
    });
    actions.appendChild(btn);
  }
  row.appendChild(actions);

  return row;
}

// ---- checkout ----

async function checkoutVersion(vid) {
  if (!vid || vid === state.versionId) return false;
  try {
    const resp = await fetch(`${API}/datasets/${vid}/eda`);
    if (!resp.ok) {
      const txt = await resp.text();
      toast('откат не удался', txt.slice(0, 280));
      return false;
    }
    const ed = await resp.json();
    state.versionId = vid;
    state.eda = ed;
    state.u7Overrides = {};
    localStorage.setItem(STORAGE_KEY_VID, vid);

    // Обновим хедерные метки.
    const bcVer = document.getElementById('bc-version');
    if (bcVer) bcVer.textContent = 'v · ' + vid.slice(0, 6);
    const elapsedDelta = document.getElementById('hero-elapsed-delta');
    if (elapsedDelta) elapsedDelta.textContent = 'откат → v' + vid.slice(0, 6);

    renderAll(ed);
    resetAiCardUi();
    toast('версия переключена', 'v' + vid.slice(0, 6) + ' · все секции пересчитаны');
    return true;
  } catch (e) {
    toast('откат не удался', e.message || String(e));
    return false;
  }
}

// ---- подключение к кнопке ----

if (typeof document !== 'undefined' && !window.__historyBtnInstalled) {
  window.__historyBtnInstalled = true;
  document.addEventListener('click', (e) => {
    const btn = e.target.closest('#btn-history');
    if (!btn) return;
    e.preventDefault();
    openHistoryModal();
  });
}
