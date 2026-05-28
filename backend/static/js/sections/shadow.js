import { $, el, fmtNum, clamp, escapeHtml } from '../utils.js';

export function renderShadow(shadow) {
  const section = $('#b-shadow');
  const note    = $('#a19-shadow-note');
  const banner  = $('#shadow-banner');
  if (!shadow || shadow.status !== 'ok') {
    if (section) section.style.display = 'none';
    if (note)    note.style.display    = '';
    if (banner)  banner.style.display  = '';
    return;
  }
  if (section) section.style.display = '';
  if (note)    note.style.display    = 'none';
  if (banner)  banner.style.display  = 'none';

  const cv     = shadow.cv     || {};
  const pErr   = shadow.p_err  || {};
  const margin = shadow.margin || {};
  const energy = shadow.energy || {};

  const MODEL_LABELS = {
    logreg: 'LogReg',
    tree: 'Random Forest',
    catboost: 'CatBoost',
  };
  const BACKEND_LABELS = {
    logreg: 'LogReg',
    random_forest: 'Random Forest',
    catboost: 'CatBoost',
    gradient_boosting: 'GradientBoosting (fallback)',
  };
  const modelLbl = MODEL_LABELS[shadow.model] || BACKEND_LABELS[shadow.backend] || shadow.model || 'LogReg';
  const enc = shadow.encoding || {};
  const encParts = [];
  if (enc.num)         encParts.push(`${enc.num} num`);
  if (enc.bool)        encParts.push(`${enc.bool} bool`);
  if (enc.cat_ohe)     encParts.push(`${enc.cat_ohe} OHE`);
  if (enc.cat_ord)     encParts.push(`${enc.cat_ord} ord`);
  if (enc.cat_target)  encParts.push(`${enc.cat_target} target`);
  if (enc.drop)        encParts.push(`${enc.drop} drop`);
  const encStr = encParts.length ? ` · ${encParts.join(' · ')}` : '';
  const nativeCat = enc.native_cat_features ? ` · ${enc.native_cat_features} cat_features (native)` : '';
  const cvSub = $('#shadow-cv-sub');
  if (cvSub) cvSub.textContent = `${modelLbl} · ${cv.folds || '—'}-fold · acc ${fmtNum(cv.accuracy, 3)} · F1 ${fmtNum(cv.macro_f1, 3)}${encStr}${nativeCat}`;
  const pErrMean = $('#shadow-perr-mean'); if (pErrMean) pErrMean.textContent = pErr.mean != null ? Number(pErr.mean).toFixed(3) : '—';
  const marginMean = $('#shadow-margin-mean'); if (marginMean) marginMean.textContent = margin.mean != null ? Number(margin.mean).toFixed(3) : '—';
  const energyMean = $('#shadow-energy-mean'); if (energyMean) energyMean.textContent = energy.mean != null ? Number(energy.mean).toFixed(3) : '—';
  const cvStat = $('#shadow-cv-stat'); if (cvStat) cvStat.textContent = `${fmtNum(cv.accuracy, 3)} / ${fmtNum(cv.macro_f1, 3)}`;
  const above085 = $('#shadow-above-085'); if (above085) above085.innerHTML = `${pErr.above_085 || 0} <span class="unit">объектов</span>`;

  const bars = $('#shadow-bars');
  if (bars) {
    bars.innerHTML = '';
    const counts = ((pErr.histogram && pErr.histogram.counts) || []);
    const max = Math.max(1, ...counts);
    counts.forEach((c, i) => {
      const ratio = (i + 1) / counts.length;
      const cls = ratio > 0.85 ? 'red' : (ratio > 0.5 ? 'amber' : '');
      const h = ((c / max) * 100).toFixed(1);
      const div = el('div', { class: 'bar ' + cls });
      div.appendChild(el('i', { style: 'height: ' + h + '%;' }));
      bars.appendChild(div);
    });
  }

  const fi = (shadow.feature_importance && shadow.feature_importance.global) || [];
  const fiHost = $('#shadow-shap');
  if (fiHost) {
    fiHost.innerHTML = '';
    const topFi = fi.slice(0, 10);
    const maxFi = Math.max(1e-9, ...topFi.map(f => Math.abs(f.importance)));
    topFi.forEach(f => {
      const pct = clamp(Math.abs(f.importance) / maxFi * 100, 0, 100);
      fiHost.appendChild(el('div', { class: 'mi-row', html:
        `<span class="col-name" title="${escapeHtml(f.feature)}">${escapeHtml(f.feature)}</span>` +
        `<div class="mi-bar"><i style="width: ${pct.toFixed(1)}%;"></i></div>` +
        `<span class="mi-val">${Number(f.importance).toFixed(3)}</span>`
      }));
    });
    const method = (shadow.feature_importance && shadow.feature_importance.method) || '';
    const sub = $('#shadow-shap-sub');
    if (sub) sub.textContent = `${method} · глобально · топ ${(fi.slice(0, 10)).length}`;
  }

  // shadow.top_hardest всё ещё считается на бэке — пригодится для очереди объектов,
  // но в текущей версии UI таблица «топ-20 сложнейших» убрана как непонятная без
  // карточки объекта рядом.
}
