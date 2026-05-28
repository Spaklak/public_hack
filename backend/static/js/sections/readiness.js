import { $, el, clamp } from '../utils.js';

// Композит готовности — свойства самого датасета (4 компонента).
// «Обучаемость модели» (бывшая «чистота» из P_err теневой модели) выведена в
// отдельный блок ниже, в композит не входит — мы не хотим смешивать
// статические свойства данных с метрикой обученной на них модели.
export const READINESS_COMPONENTS_RU = ['баланс', 'уникальность', 'качество', 'информатив.'];

// Информативность: гибрид силы топа и доли сигнальных признаков.
// Среднее top-K измеряет «есть ли сильные признаки», доля выше порога —
// «насколько чистый состав». Без второй части удаление шумовых фичей не
// сдвигает компоненту, что контринтуитивно для пользователя.
const INFO_TOP_K = 5;
const INFO_SIGNAL_THRESHOLD = 0.05;
const INFO_W_TOPK = 0.6;
const INFO_W_SHARE = 0.4;

function computeInformativeness(scoresNormalized) {
  const scores = Object.values(scoresNormalized || {});
  if (!scores.length) return 0;
  const sorted = scores.slice().sort((a, b) => b - a);
  const k = Math.min(INFO_TOP_K, sorted.length);
  const top = sorted.slice(0, k);
  const meanTop = top.reduce((a, b) => a + b, 0) / k;
  const share = scores.filter(v => v >= INFO_SIGNAL_THRESHOLD).length / scores.length;
  return clamp(INFO_W_TOPK * meanTop + INFO_W_SHARE * share, 0, 1);
}

export function renderReadinessSkeleton() {
  const num = $('#readiness-num'); if (num) num.textContent = '··';
  const badge = $('#readiness-badge');
  if (badge) {
    badge.textContent = 'считается';
    badge.className = 'badge';
  }
  const bars = $('#readiness-bars');
  if (!bars) return;
  bars.innerHTML = '';
  READINESS_COMPONENTS_RU.forEach(name => {
    const row = el('div', { class: 'rd-row' }, [
      el('span', { class: 'name' }, name),
      el('span', { class: 'bar' }, el('i', { style: 'width: 0%;' })),
      el('span', { class: 'val skeleton', style: 'width: 30px; height: 11px;' }, '0.00'),
    ]);
    bars.appendChild(row);
  });
}

export function renderReadiness(metrics) {
  const u4 = metrics.U4 || {};
  const u5 = metrics.U5 || {};
  const balance = metrics['B.balance'] || {};
  const mi = metrics['B.mutual_info'] || {};
  const u1 = metrics.U1 || {};

  // Balance score = 1 − максимальный дефицит класса относительно равномерной цели.
  // Более «честный» сигнал, чем entropy-index: реально отражает, насколько недопредставлен
  // самый дефицитный класс.
  const deficitVals = balance.deficit_per_class ? Object.values(balance.deficit_per_class) : [];
  const balanceScore = deficitVals.length ? clamp(1 - Math.max(...deficitVals), 0, 1) : 0;
  const uniqueness = u1.n_rows ? 1 - (u4.exact_count || 0) / u1.n_rows : 1;
  const qualityScore = u5.mean != null ? u5.mean : 0;
  const infoScore = computeInformativeness(mi.scores_normalized);

  // Обучаемость — отдельная метрика, не входит в композит. Считается только если
  // была обучена теневая модель. См. блок ниже по карточке A1.9.
  const shadow = metrics['B.shadow'] || {};
  const meanPerr = shadow.status === 'ok' ? (shadow.p_err && shadow.p_err.mean) : null;
  const trainability = (meanPerr != null) ? clamp(1 - Number(meanPerr), 0, 1) : null;

  // Веса в сумме = 1.0. Чистоты больше нет — её 0.30 распределили
  // равномерно между четырьмя оставшимися компонентами (+0.075 каждой).
  const W = { balance: 0.275, uniqueness: 0.225, quality: 0.275, informativ: 0.225 };
  // [имя, скор, вес, hint-id для popover]
  const components = [
    ['баланс',       balanceScore, W.balance,     'rd-balance'],
    ['уникальность', uniqueness,   W.uniqueness,  'rd-uniqueness'],
    ['качество',     qualityScore, W.quality,     'rd-quality'],
    ['информатив.',  infoScore,    W.informativ,  'rd-informativeness'],
  ];
  const score = components.reduce((acc, [_, v, w]) => acc + v * w * 100, 0);
  const scoreRound = Math.round(score);

  const rNum = $('#readiness-num'); if (rNum) rNum.textContent = scoreRound;
  const aNum = $('#a19-num'); if (aNum) aNum.textContent = scoreRound;
  const badge = scoreRound >= 80
    ? { c: 'badge-green', t: 'готов' }
    : (scoreRound >= 60 ? { c: 'badge-amber', t: 'требует работы' } : { c: 'badge-red', t: 'низкий' });
  const rBadge = $('#readiness-badge');
  if (rBadge) { rBadge.className = 'badge ' + badge.c; rBadge.textContent = badge.t; }
  const aBadge = $('#a19-badge');
  if (aBadge) { aBadge.className = 'badge ' + badge.c; aBadge.textContent = badge.t; }

  const rd = $('#readiness-bars');
  if (rd) {
    rd.innerHTML = '';
    components.forEach(([name, val, , hintId]) => {
      const pct = clamp(val * 100, 0, 100);
      rd.appendChild(el('div', { class: 'rd-row', html:
        `<span class="name" data-hint="${hintId}">${name}</span>` +
        `<span class="bar"><i style="width: ${pct.toFixed(1)}%;"></i></span>` +
        `<span class="val">${val.toFixed(2)}</span>`
      }));
    });
  }

  const tbody = $('#a19-tbody');
  if (tbody) {
    tbody.innerHTML = '';
    components.forEach(([name, val, w, hintId]) => {
      const pct = clamp(val * 100, 0, 100);
      const contrib = (val * w * 100).toFixed(1);
      const barCls = pct < 50 ? 'red' : (pct < 70 ? 'amber' : '');
      const tr = el('tr', null, [
        el('td', { 'data-hint': hintId }, name),
        el('td', { class: 'num' }, w.toFixed(2)),
        el('td', { class: 'num' }, val.toFixed(2)),
        el('td', { html:
          `<div class="cell-bar"><span class="num">${contrib}</span><span class="bar"><i class="${barCls}" style="width: ${pct.toFixed(1)}%;"></i></span></div>`
        })
      ]);
      tbody.appendChild(tr);
    });
  }

  const weakest = components.slice().sort((a, b) => a[1] - b[1])[0];
  const note = $('#a19-note');
  if (note) note.innerHTML = `Слабое место: <strong>${weakest[0]}</strong> · ${(weakest[1]*100).toFixed(0)}%.`;
  const forecast = Math.min(100, scoreRound + 15);
  const forecastEl = $('#a19-forecast');
  if (forecastEl) forecastEl.textContent = `${scoreRound} → ${forecast}`;

  // Обучаемость — отдельный опциональный блок, показывается только если
  // была обучена теневая модель. Не входит в композит готовности.
  const trainEl = $('#a19-trainability');
  if (trainEl) {
    if (trainability != null) {
      const pct = Math.round(trainability * 100);
      const lvl = pct >= 70 ? 'высокая' : (pct >= 50 ? 'средняя' : 'низкая');
      trainEl.innerHTML =
        `<span class="label-mono" data-hint="rd-trainability">обучаемость (после теневой модели)</span>` +
        `<span class="tabular" style="font-weight: 600;">${pct}%</span>` +
        `<span style="font-family: var(--font-mono); font-size: 11px; color: var(--fg-muted);">${lvl} · 1 − mean(P_err)</span>`;
      trainEl.style.display = 'flex';
    } else {
      trainEl.style.display = 'none';
    }
  }
}
