import { $ } from './utils.js';
import { API } from './api.js';
import { state, STORAGE_KEY_VID } from './state.js';
import { toast } from './toast.js';
import { renderAll } from './sections/all.js';
import { resetAiCardUi } from './ai-card.js';
import { openModal } from './modal.js';

// ============== helpers ==============

function pickFromDataset() {
  const eda = state.eda || {};
  const m = eda.metrics || {};
  const u1 = m.U1 || {};
  const cols = (u1.columns || []).map(c => c.name);
  const label = u1.label_column;
  const ignore = new Set(u1.ignore_columns || []);
  return cols.filter(c => c !== label && !ignore.has(c));
}

function pickMissingColumns() {
  const u2 = (state.eda && state.eda.metrics && state.eda.metrics.U2) || {};
  return (u2.columns || [])
    .filter(c => (c.missing_pct || 0) > 0)
    .map(c => ({ name: c.name, missing_pct: c.missing_pct }));
}

function getColumnType(name) {
  const u1 = (state.eda && state.eda.metrics && state.eda.metrics.U1) || {};
  const col = (u1.columns || []).find(c => c.name === name);
  return col ? col.role : null;  // role is 'numeric' | 'categorical' | 'bool' | 'text' | 'target' | 'ignored'
}

// Маппинг ключей diff → короткие подписи для toast'а.
const DIFF_LABELS = {
  n_rows:           'строки',
  n_cols:           'активные колонки',
  missing_rows:     'строки с пропусками',
  mean_quality:     'mean quality',
  ir:               'IR',
  exact_duplicates: 'точных дублей',
  near_duplicates:  'почти-дублей',
  mean_mi:          'средний MI',
};

function formatDiffShort(diff) {
  // Порядок ключей — что важнее показать сверху toast'a.
  const keys = ['n_rows', 'n_cols', 'missing_rows', 'mean_quality', 'ir',
                'exact_duplicates', 'near_duplicates', 'mean_mi'];
  const parts = [];
  keys.forEach(k => {
    const e = diff[k];
    if (!e) return;
    const delta = e.delta;
    const before = e.before;
    const after = e.after;
    if (delta == null || (Math.abs(delta) < 1e-9 && before === after)) return;
    const sign = delta > 0 ? '+' : '';
    const pretty = Number.isFinite(delta) ? sign + Number(delta.toFixed(4)) : delta;
    const label = DIFF_LABELS[k] || k;
    parts.push(`${label}: ${after} (${pretty})`);
  });
  return parts.join(' · ') || 'без скалярных изменений';
}

// ============== run action ==============

// Exported so other modules (e.g. u2.js × chips) can invoke an action without
// the click-dispatcher / modal flow.
export async function runAction(actionName, params, title) {
  const vid = state.versionId;
  if (!vid) {
    toast('действие: ошибка', 'нет активного датасета');
    return;
  }
  toast('действие: ' + actionName, (title || '') + ' — выполняется…');
  try {
    const resp = await fetch(API + '/datasets/' + vid + '/actions/' + actionName, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ params: params || {} }),
    });
    if (!resp.ok) {
      const txt = await resp.text();
      toast('действие не удалось', txt.slice(0, 280));
      return;
    }
    const data = await resp.json();
    state.versionId = data.version_id;
    state.parentVersionId = data.parent_version_id;
    localStorage.setItem(STORAGE_KEY_VID, data.version_id);

    const ed = await (await fetch(API + '/datasets/' + data.version_id + '/eda')).json();
    state.eda = ed;
    const elapsed = $('#hero-elapsed'); if (elapsed) elapsed.textContent = (data.elapsed_ms / 1000).toFixed(1) + 'с';
    const elapsedDelta = $('#hero-elapsed-delta'); if (elapsedDelta) elapsedDelta.textContent = actionName + ' → v' + data.version_id.slice(0, 6);
    const bcVer = $('#bc-version'); if (bcVer) bcVer.textContent = 'v · ' + data.version_id.slice(0, 6);
    renderAll(ed);

    const diff = data.diff || {};
    // n_cols в diff — это U1.n_features (без ignored/label), это то, что важно
    // пользователю. data.n_cols — raw df.columns, не меняется при soft drop_column.
    const activeCols = (diff.n_cols && diff.n_cols.after != null) ? diff.n_cols.after : data.n_cols;
    const activeRows = (diff.n_rows && diff.n_rows.after != null) ? diff.n_rows.after : data.n_rows;
    toast(
      'действие: ' + actionName + ' OK',
      formatDiffShort(diff) + ' · ' + activeRows + '×' + activeCols + ' · v' + data.version_id.slice(0, 6)
    );
    resetAiCardUi();
    // После любого action — сбрасываем переопределения U7, т.к. на новой версии
    // другие колонки / другие рекомендации.
    state.u7Overrides = {};
  } catch (e) {
    toast('действие: ошибка', e.message || String(e));
  }
}

// ============== per-action modal handlers ==============

const HANDLERS = {
  async remove_full_duplicates(target) {
    // Кнопка в карточке «Полные совпадения» (U4). data-* приходит из
    // renderFullDuplicates: актуальное число дубликатов и withIds-флаг
    // в момент клика.
    const count = parseInt(target?.dataset?.fullCount || '0', 10) || 0;
    const withIds = target?.dataset?.fullWithIds === '1';
    let idLike = [];
    try { idLike = JSON.parse(target?.dataset?.fullIdLike || '[]') || []; } catch (_) {}

    if (!count) {
      toast('remove_full_duplicates', 'дубликатов по выбранным колонкам нет');
      return null;
    }

    const allCols = pickFromDataset();
    const cols = withIds ? allCols : allCols.filter(c => !idLike.includes(c));
    if (!cols.length) {
      toast('remove_full_duplicates', 'нет колонок для сравнения');
      return null;
    }

    const idHint = idLike.length
      ? (withIds
          ? `Сравниваем все ${cols.length} колонок, включая ID: ${idLike.slice(0,3).join(', ')}${idLike.length>3?'…':''}.`
          : `Сравниваем ${cols.length} колонок без ID (${idLike.slice(0,3).join(', ')}${idLike.length>3?'…':''}).`)
      : `Сравниваем все ${cols.length} колонок.`;

    const values = await openModal({
      title: 'Удалить полные совпадения по значениям',
      sub: 'Строки, у которых все выбранные колонки совпадают, считаются дубликатами — оставляем первую, остальные удаляем. Сравнение без нормализации, без kNN.',
      submitLabel: `Удалить ${count}`,
      fields: [
        {
          type: 'info', name: '_info',
          html: `${idHint} Будет удалено <strong>${count}</strong> строк (оставляя по одной из каждой группы).`,
        },
      ],
    });
    if (!values) return null;

    runAction('remove_duplicates', { mode: 'exact', columns: cols }, `Удалить ${count} полных совпадений`);
    return null;
  },

  async drop_mi_below_threshold() {
    const mi = (state.eda && state.eda.metrics && state.eda.metrics['B.mutual_info']) || {};
    const scores = mi.scores_normalized || {};
    const entries = Object.entries(scores);
    if (!entries.length) {
      toast('drop_mi_below_threshold', 'MI ещё не посчитан');
      return null;
    }
    const sorted = entries.slice().sort((a, b) => a[1] - b[1]);
    const fmt = (v) => Number(v).toFixed(3);

    const values = await openModal({
      title: 'Удалить признаки ниже порога MI',
      sub: 'Удаляются все признаки, у которых нормированный MI с меткой строго меньше указанного порога. MI нормирован на H(y): 0 — независимо от метки, 1 — полностью определяет метку.',
      submitLabel: 'Удалить',
      fields: [
        {
          type: 'number',
          name: 'threshold',
          label: 'Порог MI',
          default: 0.02,
          min: 0,
          max: 1,
          step: 0.01,
          required: true,
        },
        {
          type: 'info', name: '_preview',
          html: 'Введи порог — покажу, что попадёт под удаление.',
          compute: (vals) => {
            const t = Number(vals.threshold);
            if (!Number.isFinite(t)) return 'Введи число от 0 до 1.';
            const victims = sorted.filter(([, v]) => v < t);
            if (!victims.length) return `Под порог <code>${fmt(t)}</code> ничего не попадает.`;
            const preview = victims.slice(0, 8)
              .map(([c, v]) => `<code>${c}</code>·${fmt(v)}`).join(', ');
            const more = victims.length > 8 ? ` и ещё ${victims.length - 8}` : '';
            return `Будет удалено <strong>${victims.length}</strong> из ${entries.length}: ${preview}${more}.`;
          },
        },
      ],
    });
    if (!values) return null;
    const t = Number(values.threshold);
    if (!Number.isFinite(t)) {
      toast('drop_mi_below_threshold', 'некорректный порог');
      return null;
    }
    const cols = sorted.filter(([, v]) => v < t).map(([c]) => c);
    if (!cols.length) {
      toast('drop_mi_below_threshold', 'под порог ничего не попало');
      return null;
    }
    runAction('drop_column', { columns: cols }, `Удалить ${cols.length} признак${cols.length === 1 ? '' : 'ов'} (MI < ${fmt(t)})`);
    return null;
  },

  async drop_column() {
    const cols = pickFromDataset();
    if (!cols.length) {
      toast('drop_column', 'нет колонок для удаления (label и ignored уже исключены)');
      return null;
    }
    const u1 = (state.eda && state.eda.metrics && state.eda.metrics.U1) || {};
    const activeNow = u1.n_features != null ? u1.n_features : cols.length;

    const values = await openModal({
      title: 'Удалить колонки',
      sub: 'Выбранные колонки попадут в ignore_columns — данные физически сохраняются на диске, их можно вернуть позже. Все distance-based метрики (U4, U5, A1.7) пересчитаются.',
      submitLabel: 'Удалить выбранные',
      fields: [
        {
          type: 'info', name: '_preview',
          html: `Активных колонок сейчас: <code>${activeNow}</code>. Выбери ниже что исключить.`,
          compute: (vals) => {
            const sel = Array.isArray(vals.columns) ? vals.columns.length : 0;
            const after = Math.max(0, activeNow - sel);
            return sel > 0
              ? `Будет исключено: <strong>${sel}</strong> колонок. Активных останется: <code>${after}</code>.`
              : `Активных колонок сейчас: <code>${activeNow}</code>. Выбери ниже что исключить.`;
          },
        },
        {
          type: 'checkbox-list',
          name: 'columns',
          label: 'Колонки для исключения',
          options: cols.map(c => ({ value: c, label: c })),
          min: 1,
          required: true,
        },
      ],
    });
    if (!values) return null;
    return { columns: values.columns };
  },

  async fill_missing() {
    const missing = pickMissingColumns();
    if (!missing.length) {
      toast('fill_missing', 'в датасете нет пропусков');
      return null;
    }
    // Подсчёт общего количества NaN-ячеек (для превью «N ячеек в M колонках»).
    const u2 = (state.eda && state.eda.metrics && state.eda.metrics.U2) || {};
    const u1 = (state.eda && state.eda.metrics && state.eda.metrics.U1) || {};
    const totalRows = u1.n_rows || 0;
    let totalCells = 0;
    (u2.columns || []).forEach(c => {
      const pct = c.missing_pct || 0;
      if (pct > 0) totalCells += Math.round(pct * totalRows);
    });

    const firstCol = missing[0].name;
    const firstType = getColumnType(firstCol);

    const numericStrategies = [
      { value: 'median', label: 'Медиана', hint: 'устойчиво к выбросам · только числовые' },
      { value: 'mean',   label: 'Среднее', hint: 'чувствительно к выбросам · только числовые' },
      { value: 'zero',   label: 'Ноль',    hint: 'если 0 — осмысленное значение' },
      { value: 'value',  label: 'Своё число', hint: 'указать вручную' },
    ];
    const categoricalStrategies = [
      { value: 'mode',    label: 'Мода (популярное значение)', hint: 'добавит частоты к самой частой категории' },
      { value: 'unknown', label: 'Категория "Unknown"',        hint: 'сохранит факт пропуска как сигнал' },
      { value: 'value',   label: 'Своё значение',              hint: 'указать вручную' },
    ];
    const singleStrategies = (firstType === 'numeric') ? numericStrategies : categoricalStrategies;

    // Опции для checkbox-list в режиме «несколько колонок».
    const colOptions = missing.map(m => ({
      value: m.name,
      label: `${m.name} · ${((m.missing_pct || 0) * 100).toFixed(1)}%`,
    }));

    const values = await openModal({
      title: 'Заполнить пропуски',
      sub: 'Создаётся новая версия датасета. Quality-скор объектов с пропусками вырастет.',
      submitLabel: 'Заполнить',
      fields: [
        {
          type: 'radio',
          name: 'mode',
          label: 'Режим заполнения',
          options: [
            { value: 'auto',   label: 'Все пропуски — авто',
              hint: 'numeric → медиана · categorical/bool → мода. Один клик.' },
            { value: 'multi',  label: 'Несколько колонок',
              hint: 'выбрать конкретный список + одну стратегию' },
            { value: 'single', label: 'Одна колонка',
              hint: 'тонко настроить стратегию и значение' },
          ],
          default: 'auto',
        },
        // --- AUTO режим ---
        {
          type: 'info', name: '_info_auto',
          html: `Заполню <code>${totalCells}</code> ячеек в <code>${missing.length}</code> колонках. Дефолты: numeric → median, categorical/bool → mode.`,
          dependsOn: { mode: 'auto' },
        },
        // --- MULTI режим ---
        {
          type: 'checkbox-list',
          name: 'columns',
          label: 'Колонки для заполнения',
          options: colOptions,
          min: 1,
          required: false,
          dependsOn: { mode: 'multi' },
        },
        {
          type: 'info', name: '_info_multi',
          html: 'Применятся <strong>дефолты по типу</strong> (median/mode) к выбранным колонкам.',
          dependsOn: { mode: 'multi' },
        },
        // --- SINGLE режим (legacy) ---
        {
          type: 'select',
          name: 'column',
          label: 'Колонка с пропусками',
          options: missing.map(m => ({ value: m.name, label: `${m.name}  ·  ${((m.missing_pct || 0) * 100).toFixed(1)}%` })),
          default: firstCol,
          dependsOn: { mode: 'single' },
        },
        {
          type: 'radio',
          name: 'strategy',
          label: 'Стратегия заполнения',
          options: singleStrategies,
          default: singleStrategies[0].value,
          hint: 'Стратегии отфильтрованы под тип первой колонки.',
          dependsOn: { mode: 'single' },
        },
        {
          type: 'text',
          name: 'value',
          label: 'Значение',
          placeholder: 'например, 0 или "N/A"',
          dependsOn: { mode: 'single', strategy: 'value' },
          required: false,
        },
      ],
    });
    if (!values) return null;

    if (values.mode === 'auto') {
      return { strategy: 'auto' };
    }
    if (values.mode === 'multi') {
      const cs = Array.isArray(values.columns) ? values.columns : [];
      if (!cs.length) {
        toast('fill_missing', 'выбери хотя бы одну колонку');
        return null;
      }
      return { columns: cs, strategy: 'auto' };
    }
    // single (legacy)
    const params = { column: values.column, strategy: values.strategy };
    if (values.strategy === 'value') {
      if (!values.value) {
        toast('fill_missing', 'для своего значения нужно его заполнить');
        return null;
      }
      params.value = values.value;
    }
    return params;
  },

  async remove_duplicates() {
    const u4 = (state.eda && state.eda.metrics && state.eda.metrics.U4) || {};
    const exact = u4.exact_count || 0;
    const near = u4.near_count || 0;

    const infoHtml = exact > 0
      ? `Найдено <code>${exact}</code> точных дубликатов · <code>${near}</code> почти-дубликатов. Из каждой группы остаётся первая запись.`
      : `Точных дубликатов <strong>0</strong> · почти-дубликатов <code>${near}</code>. Можно всё равно запустить — бэк попробует с заданным ε и вернёт ошибку, если ничего не найдено.`;

    const values = await openModal({
      title: 'Удалить дубликаты',
      sub: 'Дубликаты определяются по нормализованным признакам, расстояние Евклида в пространстве с StandardScaler + OHE.',
      submitLabel: 'Удалить',
      fields: [
        { type: 'info', name: '_info', html: infoHtml },
        {
          type: 'number',
          name: 'epsilon',
          label: 'ε (порог расстояния)',
          default: 0.001,
          min: 0.00001,
          max: 1,
          step: 0.001,
          hint: 'значения ближе чем ε считаются дубликатами. По умолчанию 0.001 — почти точное совпадение.',
        },
      ],
    });
    if (!values) return null;
    return { keep: 'first', epsilon: values.epsilon };
  },

  async filter_quality() {
    const u5 = (state.eda && state.eda.metrics && state.eda.metrics.U5) || {};
    const u1 = (state.eda && state.eda.metrics && state.eda.metrics.U1) || {};
    const below03 = u5.below_03 || 0;
    const below05 = u5.below_05 || 0;
    const mean = u5.mean != null ? u5.mean.toFixed(2) : '—';
    const nRows = u1.n_rows || 1;

    // Из histogram оценим, сколько строк попадёт под порог.
    // histogram.counts — 20 бинов 0..1, histogram.edges — 21 значение.
    const hist = u5.histogram || {};
    const counts = Array.isArray(hist.counts) ? hist.counts : [];
    const edges = Array.isArray(hist.edges) ? hist.edges : [];
    const estimateBelow = (threshold) => {
      if (!counts.length || !edges.length) return null;
      let sum = 0;
      for (let i = 0; i < counts.length; i++) {
        // Бин [edges[i], edges[i+1]); строка попадёт если Q < threshold
        if (edges[i + 1] != null && edges[i + 1] <= threshold) {
          sum += counts[i];
        } else if (edges[i] < threshold && edges[i + 1] > threshold) {
          // Бин пересекает порог — берём пропорционально (равномерное предположение)
          const frac = (threshold - edges[i]) / (edges[i + 1] - edges[i]);
          sum += counts[i] * frac;
        }
      }
      return Math.round(sum);
    };

    const values = await openModal({
      title: 'Исключить низкокачественные строки',
      sub: 'Удаляются строки, у которых Quality-скор ниже порога. Mean Quality всего датасета вырастет.',
      submitLabel: 'Исключить',
      fields: [
        {
          type: 'info', name: '_info',
          html: `Mean Quality: <code>${mean}</code> · ниже 0.3: <code>${below03}</code> · ниже 0.5: <code>${below05}</code>`,
          compute: (vals) => {
            const t = Number(vals.threshold);
            const est = (Number.isFinite(t) && t > 0) ? estimateBelow(t) : null;
            const pct = (est != null && nRows > 0) ? (100 * est / nRows).toFixed(1) : null;
            const base = `Mean Quality: <code>${mean}</code> · ниже 0.3: <code>${below03}</code> · ниже 0.5: <code>${below05}</code>`;
            if (est == null || pct == null) return base;
            return base + `<br><strong>При θ=${t}: удалится ≈ ${est} строк (${pct}% датасета)</strong>`;
          },
        },
        {
          type: 'number',
          name: 'threshold',
          label: 'Порог качества',
          default: 0.3,
          min: 0,
          max: 1,
          step: 0.05,
          hint: 'Все строки с Q < threshold будут удалены. 0.3 — стандарт (только «мусорные»), 0.5 — агрессивнее.',
        },
      ],
    });
    if (!values) return null;
    return { threshold: values.threshold };
  },

  async fix_label() {
    const u1 = (state.eda && state.eda.metrics && state.eda.metrics.U1) || {};
    const classes = u1.classes || [];
    const nRows = u1.n_rows || 0;

    if (!classes.length) {
      toast('fix_label', 'не определены классы метки');
      return null;
    }

    const values = await openModal({
      title: 'Исправить метку',
      sub: `Изменяет значение label-колонки для конкретной строки. Создаётся новая версия датасета.`,
      submitLabel: 'Применить',
      fields: [
        {
          type: 'number',
          name: 'row_idx',
          label: 'Индекс строки',
          min: 0,
          max: nRows ? nRows - 1 : undefined,
          step: 1,
          hint: `Диапазон: 0 … ${Math.max(0, nRows - 1)}.`,
          required: true,
        },
        {
          type: 'select',
          name: 'new_label',
          label: 'Новая метка',
          options: classes.map(c => ({ value: c, label: c })),
          default: classes[0],
        },
      ],
    });
    if (!values) return null;
    if (values.row_idx == null || values.row_idx < 0) {
      toast('fix_label', 'индекс строки должен быть ≥ 0');
      return null;
    }
    return { changes: [{ row_idx: Math.round(values.row_idx), new_label: values.new_label }] };
  },

  async drop_outliers() {
    const u8 = (state.eda && state.eda.metrics && state.eda.metrics.U8) || {};
    const defaultK = (u8.k != null ? u8.k : 1.5);
    const rowsAny = u8.rows_with_any_outlier || 0;
    const rowsAnyPct = ((u8.rows_with_any_outlier_pct || 0) * 100).toFixed(1);

    const values = await openModal({
      title: 'Удалить строки с выбросами',
      sub: 'Строка удаляется, если хотя бы в одной числовой колонке её значение выпадает за границу [Q1 − k·IQR, Q3 + k·IQR]. Метод Тьюки.',
      submitLabel: 'Удалить',
      fields: [
        {
          type: 'info', name: '_info',
          html: `При <code>k = ${defaultK}</code> затронуто <code>${rowsAny}</code> строк (<code>${rowsAnyPct}%</code>).`,
          compute: (vals) => {
            const k = Number(vals.k);
            if (!Number.isFinite(k)) return `При <code>k = ${defaultK}</code> затронуто <code>${rowsAny}</code> строк (<code>${rowsAnyPct}%</code>).`;
            if (Math.abs(k - defaultK) < 0.01) {
              return `При <code>k = ${k}</code> затронуто <code>${rowsAny}</code> строк (<code>${rowsAnyPct}%</code>).`;
            }
            // Для k ≠ default — точное количество посчитает бэк. Показываем только направление.
            const hint = k < defaultK ? 'строже — удалится <strong>больше</strong>' : 'мягче — удалится <strong>меньше</strong>';
            return `При <code>k = ${defaultK}</code> затронуто <code>${rowsAny}</code> строк (<code>${rowsAnyPct}%</code>). Сейчас <code>k = ${k}</code> ${hint}, точное число — после применения.`;
          },
        },
        {
          type: 'number',
          name: 'k',
          label: 'Множитель IQR (k)',
          default: defaultK,
          min: 0.1,
          step: 0.1,
          hint: 'k = 1.5 — стандарт (mild outliers). k = 3.0 — только дальние выбросы. Меньше k → жёстче, больше строк удалится.',
          required: true,
        },
      ],
    });
    if (!values) return null;
    return { columns: 'all', k: values.k };
  },

  async apply_encoding() {
    const u7 = (state.eda && state.eda.metrics && state.eda.metrics.U7) || {};
    const cols = u7.columns || {};
    const overrides = state.u7Overrides || {};

    // Финальный план кодирования: override > recommendation. Метку пропускаем.
    const strategies = {};
    for (const [col, c] of Object.entries(cols)) {
      if (c.is_label) continue;
      strategies[col] = overrides[col] || c.recommended_encoding || 'ohe';
    }
    if (!Object.keys(strategies).length) {
      toast('apply_encoding', 'нет категориальных колонок для кодирования');
      return null;
    }

    // Сгруппируем колонки по выбранной стратегии для красивого summary.
    const byStrategy = {};
    for (const [col, strat] of Object.entries(strategies)) {
      (byStrategy[strat] = byStrategy[strat] || []).push(col);
    }
    const summaryHtml = Object.entries(byStrategy)
      .sort((a, b) => b[1].length - a[1].length)
      .map(([strat, cs]) => {
        const preview = cs.slice(0, 3).map(c => `<code class="mono">${c}</code>`).join(', ');
        const more = cs.length > 3 ? ` <span style="color: var(--fg-muted);">+${cs.length - 3}</span>` : '';
        return `<div style="margin-bottom:4px;"><strong>${strat}</strong> (${cs.length}): ${preview}${more}</div>`;
      })
      .join('');

    const needsTargetButNoLabel = Object.values(strategies).some(s => s === 'target' || s === 'embedding')
      && !((state.eda && state.eda.metrics && state.eda.metrics.U1) || {}).label_column;
    if (needsTargetButNoLabel) {
      toast('apply_encoding', 'target / embedding требуют метки — настрой label-колонку');
      return null;
    }

    const overrideCount = Object.keys(overrides).length;
    const subText = overrideCount
      ? `Создаётся новая версия датасета. ${overrideCount} стратегия(й) переопределены пользователем, остальные — по рекомендации U7.`
      : 'Создаётся новая версия датасета. Применяются рекомендуемые стратегии из U7 (можно переопределить dropdown\'ом в строках).';

    const values = await openModal({
      title: 'Применить кодировки категориальных',
      sub: subText,
      submitLabel: 'Применить',
      fields: [
        { type: 'info', name: '_info', html: summaryHtml },
      ],
    });
    if (!values) return null;
    return { strategies };
  },

  // ============== балансировка классов ==============
  async balance_classes() {
    const bal = (state.eda && state.eda.metrics && state.eda.metrics['B.balance']) || {};
    const u1  = (state.eda && state.eda.metrics && state.eda.metrics.U1) || {};
    if (!u1.label_column) {
      toast('balance_classes', 'нужна label-колонка');
      return null;
    }
    const counts = bal.counts || {};
    const classes = bal.classes || Object.keys(counts);
    if (classes.length < 2) {
      toast('balance_classes', 'нужно минимум 2 класса');
      return null;
    }
    const countsArr = classes.map(c => counts[c] || 0);
    const maxN = Math.max(...countsArr, 1);
    const minN = Math.min(...countsArr.filter(n => n > 0));
    const IR = bal.IR;

    const fmtCounts = (target) => classes
      .map(c => `${c}=${target[c] != null ? target[c] : counts[c] || 0}`)
      .join(', ');

    const before = fmtCounts(counts);
    const afterByMethod = {
      oversample: () => {
        const t = {};
        classes.forEach(c => { t[c] = maxN; });
        const delta = classes.reduce((acc, c) => acc + (maxN - (counts[c] || 0)), 0);
        return `<strong>Станет:</strong> ${fmtCounts(t)} (+${delta} строк дублированием)`;
      },
      undersample: () => {
        const t = {};
        classes.forEach(c => { t[c] = minN; });
        const delta = classes.reduce((acc, c) => acc + ((counts[c] || 0) - minN), 0);
        return `<strong>Станет:</strong> ${fmtCounts(t)} (−${delta} строк урезанием)`;
      },
      smote: () => {
        const t = {};
        classes.forEach(c => { t[c] = maxN; });
        const delta = classes.reduce((acc, c) => acc + (maxN - (counts[c] || 0)), 0);
        return `<strong>Станет:</strong> ${fmtCounts(t)} (+${delta} <em>синтетических</em> строк через kNN-интерполяцию)`;
      },
    };

    const values = await openModal({
      title: 'Балансировка классов',
      sub: 'Создаётся новая версия датасета со сбалансированными классами. Это полезно если у тебя сильный дисбаланс и модель learns в основном частый класс.',
      submitLabel: 'Балансировать',
      fields: [
        {
          type: 'info', name: '_info',
          html: `<strong>Сейчас:</strong> ${before}${IR != null ? ` · IR = ${Number(IR).toFixed(2)}` : ''}<br>${afterByMethod.oversample()}`,
          compute: (vals) => {
            const m = vals.method || 'oversample';
            const fn = afterByMethod[m] || afterByMethod.oversample;
            return `<strong>Сейчас:</strong> ${before}${IR != null ? ` · IR = ${Number(IR).toFixed(2)}` : ''}<br>${fn()}`;
          },
        },
        {
          type: 'radio', name: 'method', label: 'Метод балансировки',
          default: 'oversample',
          options: [
            { value: 'oversample',  label: 'Oversample (дублирование редких)',
              hint: 'самое понятное: дублирую строки минорных классов до уровня самого крупного' },
            { value: 'undersample', label: 'Undersample (урезать частые)',
              hint: 'выкидываю случайные строки мажорного класса до уровня самого мелкого. Теряются данные!' },
            { value: 'smote',       label: 'SMOTE (синтетика по kNN)',
              hint: 'создаёт «между-соседями» синтетические образцы. Лучше для ML, но требует ≥6 объектов в минорном классе' },
          ],
        },
      ],
    });
    if (!values) return null;
    return { method: values.method };
  },

  // ============== удалить избыточные коррелированные ==============
  async drop_correlated() {
    const u6 = (state.eda && state.eda.metrics && state.eda.metrics.U6) || {};
    const flags = u6.flags || {};
    const pairs = Array.isArray(flags.multicollinear_pairs) ? flags.multicollinear_pairs : [];
    if (!pairs.length) {
      toast('drop_correlated', 'высококоррелированных пар не найдено');
      return null;
    }

    // Источники информативности для выбора кандидата.
    const mi  = (state.eda.metrics['B.mutual_info'] && state.eda.metrics['B.mutual_info'].scores_normalized) || {};
    const u3  = (state.eda.metrics.U3 && state.eda.metrics.U3.profiles) || {};
    const cardOf = (col) => {
      const p = u3[col];
      return p && p.n_unique != null ? p.n_unique : null;
    };

    // Для каждой пары — выбираем кандидата на дроп (less informative).
    // Стратегия: меньший MI > большая cardinality (вероятный ID) > алфавит.
    const decideVictim = (a, b) => {
      if (mi[a] != null && mi[b] != null) return (mi[a] < mi[b]) ? a : b;
      const ca = cardOf(a), cb = cardOf(b);
      if (ca != null && cb != null && ca !== cb) return (ca > cb) ? a : b;
      return b;
    };

    // Нормализуем + дедуп: если a уже выбран как victim в предыдущей паре, не предлагаем повторно.
    const proposed = [];
    const seenVictim = new Set();
    pairs.forEach(p => {
      const a = p.a, b = p.b, r = p.pearson;
      const victim = decideVictim(a, b);
      const keep = victim === a ? b : a;
      if (seenVictim.has(victim)) return;
      proposed.push({ a, b, r, victim, keep });
      seenVictim.add(victim);
    });

    if (!proposed.length) {
      toast('drop_correlated', 'не нашёл кандидатов на дроп');
      return null;
    }

    const fmtPair = (p) =>
      `<code>${p.a}</code> ↔ <code>${p.b}</code> · r=${Number(p.r).toFixed(2)} · ` +
      `<span style="color: var(--red);">drop ${p.victim}</span> · ` +
      `<span style="color: var(--fg-muted);">keep ${p.keep}</span>`;

    const initialHtml = `Найдено <strong>${pairs.length}</strong> пар с |r| > 0.9. ` +
      `Предлагаю удалить <strong>${proposed.length}</strong> колонк${proposed.length === 1 ? 'у' : 'и'} ` +
      `(менее информативную в каждой паре по MI/кардинальности):<div style="margin-top:6px; line-height:1.7;">` +
      proposed.map(fmtPair).join('<br>') + `</div>`;

    const values = await openModal({
      title: 'Удалить избыточные коррелированные',
      sub: 'Высокая корреляция (|r|>0.9) обычно означает дублирование информации. Уберём «лишнюю» из каждой пары — это переиспользует drop_column, колонки физически останутся на диске.',
      submitLabel: 'Удалить выбранные',
      fields: [
        { type: 'info', name: '_info', html: initialHtml,
          compute: (vals) => {
            const sel = Array.isArray(vals.pairs) ? vals.pairs.length : 0;
            return `Найдено <strong>${pairs.length}</strong> пар. Выбрано к удалению: <strong>${sel}</strong> колонк${sel === 1 ? 'а' : 'и'}.`;
          },
        },
        {
          type: 'checkbox-list',
          name: 'pairs',
          label: 'Пары (галочки = удалить «менее информативную»)',
          options: proposed.map((p, i) => ({
            value: String(i),
            label: `${p.victim} ← в паре с ${p.keep} (r=${Number(p.r).toFixed(2)})`,
          })),
          default: proposed.map((_, i) => String(i)),
          min: 1,
          required: true,
        },
      ],
    });
    if (!values) return null;
    const indices = (values.pairs || []).map(s => parseInt(s, 10)).filter(i => Number.isFinite(i));
    const cols = Array.from(new Set(indices.map(i => proposed[i].victim)));
    if (!cols.length) {
      toast('drop_correlated', 'ничего не выбрано');
      return null;
    }
    // Делегируем существующему drop_column action — он сам создаст версию, обновит lineage, и т.д.
    // ВАЖНО: возвращаем null чтобы dispatcher не зашёл повторно через [data-action="drop_correlated"].
    runAction('drop_column', { columns: cols }, `Удалить ${cols.length} избыточных`);
    return null;
  },
};

// ============== click dispatcher ==============

document.addEventListener('click', async (e) => {
  const target = e.target.closest('[data-action]');
  if (!target) return;
  e.preventDefault();
  const actionName = target.getAttribute('data-action');
  const handler = HANDLERS[actionName];
  if (!handler) {
    toast('действие неизвестно', actionName);
    return;
  }
  const params = await handler(target);
  if (params == null) return;  // user cancelled or validation failed
  const title = target.getAttribute('data-action-title') || actionName;
  runAction(actionName, params, title);
});
