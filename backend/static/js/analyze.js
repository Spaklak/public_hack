import { $ } from './utils.js';
import { API } from './api.js';
import { state } from './state.js';
import { toast } from './toast.js';
import { renderAll } from './sections/all.js';
import { openModal } from './modal.js';

export async function runAnalyze(overrides = {}) {
  const vid = state.versionId;
  if (!vid) return;
  const body = {
    sample_for_neighbors: 5000,
    include_mahalanobis: true,
    ...overrides,
  };
  try {
    const resp = await fetch(API + '/datasets/' + vid + '/analyze', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!resp.ok) {
      const txt = await resp.text();
      toast('анализ: ошибка', txt.slice(0, 200));
      return;
    }
    const meta = await resp.json();
    const ed = await (await fetch(API + '/datasets/' + vid + '/eda')).json();
    state.eda = ed;
    const elapsed = $('#hero-elapsed'); if (elapsed) elapsed.textContent = (meta.elapsed_ms / 1000).toFixed(1) + 'с';
    const elapsedDelta = $('#hero-elapsed-delta'); if (elapsedDelta) elapsedDelta.textContent = 'пайплайн завершён';
    renderAll(ed);
    if (overrides.epsilon_exact != null || overrides.epsilon_near != null) {
      toast('U4: пересчёт OK', `ε₁=${body.epsilon_exact ?? '—'} · ε₂=${body.epsilon_near ?? '—'}`);
    }
  } catch (e) {
    toast('анализ: ошибка', e.message || String(e));
  }
}

async function openU4Settings() {
  const u4 = (state.eda && state.eda.metrics && state.eda.metrics.U4) || {};
  // Дефолты соответствуют DEFAULT_EPSILON_EXACT / DEFAULT_EPSILON_NEAR в backend/app/config.py
  const values = await openModal({
    title: 'U4 · Настройки порогов дубликатов',
    sub: 'Пересчитывает kNN-дистанции и переразбивает строки на точные / почти-дубликаты. ε₂ должно быть строго больше ε₁.',
    submitLabel: 'Пересчитать',
    fields: [
      {
        type: 'info', name: '_info',
        html: `Сейчас: <code>${u4.exact_count || 0}</code> точных · <code>${u4.near_count || 0}</code> почти-дубликатов · σ = <code>${(u4.sigma != null ? Number(u4.sigma).toFixed(4) : '—')}</code>`,
      },
      {
        type: 'number',
        name: 'epsilon_exact',
        label: 'ε₁ (точные дубликаты)',
        default: 0.001,
        min: 0.00001,
        max: 1,
        step: 0.001,
        hint: 'значения ближе чем ε₁ считаются точными копиями. По умолчанию 0.001.',
        required: true,
      },
      {
        type: 'number',
        name: 'epsilon_near',
        label: 'ε₂ (почти-дубликаты)',
        default: 0.05,
        min: 0.001,
        max: 1,
        step: 0.01,
        hint: 'диапазон [ε₁, ε₂) — почти-дубликаты, требуют ручной проверки. По умолчанию 0.05.',
        required: true,
      },
    ],
  });
  if (!values) return;
  if (values.epsilon_near <= values.epsilon_exact) {
    toast('U4 settings', 'ε₂ должно быть строго больше ε₁');
    return;
  }
  await runAnalyze({
    epsilon_exact: values.epsilon_exact,
    epsilon_near: values.epsilon_near,
  });
}

const MODEL_LABELS = {
  logreg:   'LogReg',
  tree:     'Random Forest',
  catboost: 'CatBoost',
};

export async function runShadow(options) {
  const vid = state.versionId;
  if (!vid) return;
  const btn = $('#btn-run-shadow');
  const optsBtn = $('#btn-shadow-options');
  if (btn) { btn.disabled = true; btn.dataset.originalText = btn.textContent; btn.textContent = 'Считаем…'; }
  if (optsBtn) optsBtn.disabled = true;

  const body = {
    model: (options && options.model) || 'logreg',
    cv_folds: (options && options.cv_folds) || 5,
  };
  const modelLabel = MODEL_LABELS[body.model] || body.model;
  toast('теневая модель', `запуск · ${modelLabel} · ${body.cv_folds}-fold`);

  try {
    const resp = await fetch(API + '/datasets/' + vid + '/shadow', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!resp.ok) {
      const txt = await resp.text();
      toast('теневая модель: ошибка', txt.slice(0, 200));
      return;
    }
    const data = await resp.json();
    if (data.status && data.status !== 'ok') {
      toast('теневая модель: ' + data.status, JSON.stringify(data.shadow || {}).slice(0, 200));
      return;
    }
    const ed = await (await fetch(API + '/datasets/' + vid + '/eda')).json();
    state.eda = ed;
    renderAll(ed);
    const banner = $('#shadow-banner');
    if (banner) banner.style.display = 'none';
    const section = $('#b-shadow');
    if (section) section.scrollIntoView({ behavior: 'smooth', block: 'start' });
    const elapsedSec = (data.elapsed_ms / 1000).toFixed(1);
    toast('теневая модель OK', `${modelLabel} · ${body.cv_folds}-fold · ${elapsedSec}с`);
  } catch (e) {
    toast('теневая модель: ошибка', e.message || String(e));
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = btn.dataset.originalText || 'Запустить'; }
    if (optsBtn) optsBtn.disabled = false;
  }
}

async function openShadowOptions() {
  const u1 = (state.eda && state.eda.metrics && state.eda.metrics.U1) || {};
  const nClasses = u1.n_classes || 0;
  const nRows = u1.n_rows || 0;

  const values = await openModal({
    title: 'Углубить анализ · опции',
    sub: 'Теневая модель обучается на out-of-fold предсказаниях. По ним считаются P_err, margin, нормированная энтропия и важность признаков. На основе P_err Readiness получает честную «чистоту разметки».',
    submitLabel: 'Запустить с этими настройками',
    fields: [
      {
        type: 'radio',
        name: 'model',
        label: 'Модель',
        default: 'logreg',
        options: [
          {
            value: 'logreg',
            label: 'LogReg (логистическая регрессия)',
            hint: 'быстрая · линейная · отлично работает baseline-ом · даёт per-row SHAP',
          },
          {
            value: 'tree',
            label: 'Random Forest (200 деревьев)',
            hint: 'нелинейная · не требует scaling · устойчива к выбросам · только глобальная важность',
          },
          {
            value: 'catboost',
            label: 'CatBoost (300 итераций, depth=6)',
            hint: 'градиентный бустинг · обычно лучший baseline для табличных данных · только глобальная важность',
          },
        ],
      },
      {
        type: 'number',
        name: 'cv_folds',
        label: 'Число фолдов (StratifiedKFold)',
        default: 5,
        min: 2,
        max: 20,
        step: 1,
        hint: `5 — стандарт. Минимум обрезается до min(folds, размер_самого_маленького_класса). У вас сейчас ${nClasses} классов на ${nRows} строк.`,
        required: true,
      },
    ],
  });
  if (!values) return;
  const folds = Math.round(values.cv_folds);
  runShadow({ model: values.model, cv_folds: folds });
}

const btnRunShadow = $('#btn-run-shadow');
if (btnRunShadow) btnRunShadow.addEventListener('click', () => runShadow());

const btnShadowOptions = $('#btn-shadow-options');
if (btnShadowOptions) btnShadowOptions.addEventListener('click', openShadowOptions);

const btnU4Settings = $('#btn-u4-settings');
if (btnU4Settings) btnU4Settings.addEventListener('click', openU4Settings);
