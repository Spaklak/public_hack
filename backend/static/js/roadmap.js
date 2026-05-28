// Roadmap modal — открывается из кнопки «Открыть дорожную карту» (A1.9).
//
// Flow:
//   1. Клик по #btn-roadmap → openRoadmap()
//   2. Показываем модалку с loading.
//   3. POST /datasets/{vid}/ai/roadmap → JSON {ui_steps, manual_steps, summary}
//   4. Рендерим два блока.
//      - ui_step: кнопка «Применить» → runAction(action_name, params, title).
//      - manual_step: кнопка «Спросить агента» → открыть панель + вставить подсказку.

import { $, el, escapeHtml } from './utils.js';
import { API } from './api.js';
import { state } from './state.js';
import { runAction } from './actions.js';

let modalRoot = null;

function close() {
  if (modalRoot) {
    modalRoot.remove();
    modalRoot = null;
  }
}

function openModal(content) {
  close();
  const backdrop = el('div', { class: 'modal-backdrop' });
  const modal = el('div', { class: 'modal roadmap-modal', role: 'dialog', 'aria-modal': 'true' });

  const head = el('div', { class: 'modal-head' });
  head.appendChild(el('h3', null, 'Дорожная карта'));
  const closeBtn = el('button', { class: 'modal-close', type: 'button', 'aria-label': 'Закрыть' }, '×');
  closeBtn.addEventListener('click', close);
  head.appendChild(closeBtn);
  modal.appendChild(head);

  const body = el('div', { class: 'modal-body' });
  body.appendChild(content);
  modal.appendChild(body);

  const foot = el('div', { class: 'modal-foot' });
  const regenBtn = el('button', { class: 'btn btn-sm', type: 'button' }, 'Перегенерировать');
  regenBtn.addEventListener('click', () => openRoadmap({ force: true }));
  const okBtn = el('button', { class: 'btn btn-sm btn-primary', type: 'button' }, 'Закрыть');
  okBtn.addEventListener('click', close);
  foot.appendChild(regenBtn);
  foot.appendChild(okBtn);
  modal.appendChild(foot);

  backdrop.appendChild(modal);
  document.body.appendChild(backdrop);
  modalRoot = backdrop;

  backdrop.addEventListener('click', (e) => {
    if (e.target === backdrop) close();
  });
  document.addEventListener('keydown', escListener);
}

function escListener(e) {
  if (e.key === 'Escape') {
    close();
    document.removeEventListener('keydown', escListener);
  }
}

function renderLoading() {
  const wrap = el('div');
  wrap.innerHTML = `<div class="roadmap-loading">
    <span class="agent-typing-dot"></span>
    <span class="agent-typing-dot"></span>
    <span class="agent-typing-dot"></span>
    LLM считает приоритеты…
  </div>`;
  return wrap;
}

function renderUiStep(step) {
  const node = el('div', { class: 'roadmap-step' });

  const head = el('div', { class: 'roadmap-step-head' });
  head.appendChild(el('div', { class: 'roadmap-step-title' }, step.title));
  if (step.expected_gain) {
    head.appendChild(el('span', { class: 'roadmap-step-gain' }, step.expected_gain));
  }
  node.appendChild(head);

  if (step.rationale) {
    node.appendChild(el('div', { class: 'roadmap-step-rationale' }, step.rationale));
  }

  node.appendChild(el('div', { class: 'roadmap-step-params' },
    `${step.action_name}(${JSON.stringify(step.params)})`));

  const actions = el('div', { class: 'roadmap-step-actions' });
  const applyBtn = el('button', { class: 'btn btn-sm btn-primary', type: 'button' }, 'Применить');
  applyBtn.addEventListener('click', async () => {
    applyBtn.disabled = true;
    applyBtn.textContent = 'Выполняется…';
    try {
      await runAction(step.action_name, step.params || {}, step.title);
      applyBtn.textContent = 'Применено ✓';
      applyBtn.disabled = true;
    } catch (e) {
      applyBtn.disabled = false;
      applyBtn.textContent = 'Повторить';
    }
  });
  actions.appendChild(applyBtn);
  node.appendChild(actions);

  return node;
}

function renderManualStep(step) {
  const node = el('div', { class: 'roadmap-step' });

  const head = el('div', { class: 'roadmap-step-head' });
  head.appendChild(el('div', { class: 'roadmap-step-title' }, step.title));
  if (step.expected_gain) {
    head.appendChild(el('span', { class: 'roadmap-step-gain' }, step.expected_gain));
  }
  node.appendChild(head);

  if (step.rationale) {
    node.appendChild(el('div', { class: 'roadmap-step-rationale' }, step.rationale));
  }
  if (step.code_hint) {
    node.appendChild(el('div', { class: 'roadmap-step-code' }, step.code_hint));
  }

  const actions = el('div', { class: 'roadmap-step-actions' });
  const askBtn = el('button', { class: 'btn btn-sm', type: 'button' }, 'Спросить агента');
  askBtn.addEventListener('click', () => {
    // Разворачиваем правую панель агента (если свёрнута) и пред-заполняем input.
    const app = $('#app');
    if (app) app.classList.remove('rail-collapsed');
    const input = $('#rail-input');
    if (input) {
      const hint = step.code_hint
        ? `${step.title}. Подскажи как сделать (пример: ${step.code_hint}).`
        : step.title;
      input.value = hint;
      setTimeout(() => input.focus(), 50);
    }
    close();
  });
  actions.appendChild(askBtn);
  node.appendChild(actions);

  return node;
}

function renderPayload(data) {
  const wrap = el('div');

  if (data.status !== 'ok') {
    wrap.appendChild(el('div', { class: 'roadmap-summary' },
      data.summary || `LLM не отдал план: ${data.status}`));
    return wrap;
  }

  if (data.summary) {
    wrap.appendChild(el('div', { class: 'roadmap-summary' }, data.summary));
  }

  // UI block
  const ui = el('div', { class: 'roadmap-block' });
  const uiHead = el('div', { class: 'roadmap-block-head' });
  uiHead.appendChild(el('div', { class: 'roadmap-block-title' }, 'Через UI — одной кнопкой'));
  uiHead.appendChild(el('div', { class: 'roadmap-block-sub' }, `${(data.ui_steps || []).length} шаг(ов)`));
  ui.appendChild(uiHead);
  if (!data.ui_steps || !data.ui_steps.length) {
    ui.appendChild(el('div', { class: 'roadmap-empty' }, 'Нет готовых шагов через UI — всё уже хорошо или нужен ручной подход.'));
  } else {
    data.ui_steps.forEach(s => ui.appendChild(renderUiStep(s)));
  }
  wrap.appendChild(ui);

  // Manual block
  const manual = el('div', { class: 'roadmap-block' });
  const manualHead = el('div', { class: 'roadmap-block-head' });
  manualHead.appendChild(el('div', { class: 'roadmap-block-title' }, 'Через агента или руками'));
  manualHead.appendChild(el('div', { class: 'roadmap-block-sub' }, `${(data.manual_steps || []).length} шаг(ов)`));
  manual.appendChild(manualHead);
  if (!data.manual_steps || !data.manual_steps.length) {
    manual.appendChild(el('div', { class: 'roadmap-empty' }, 'Нет ручных шагов — кнопок достаточно.'));
  } else {
    data.manual_steps.forEach(s => manual.appendChild(renderManualStep(s)));
  }
  wrap.appendChild(manual);

  return wrap;
}

export async function openRoadmap(opts = {}) {
  if (!state.versionId) {
    alert('Сначала загрузи датасет.');
    return;
  }
  openModal(renderLoading());

  try {
    const resp = await fetch(
      `${API}/datasets/${state.versionId}/ai/roadmap`,
      { method: 'POST', headers: { 'content-type': 'application/json' }, body: '{}' },
    );
    const data = await resp.json();
    if (!modalRoot) return;  // user closed
    const body = modalRoot.querySelector('.modal-body');
    if (body) {
      body.innerHTML = '';
      body.appendChild(renderPayload(data));
    }
  } catch (e) {
    if (!modalRoot) return;
    const body = modalRoot.querySelector('.modal-body');
    if (body) {
      body.innerHTML = '';
      body.appendChild(el('div', { class: 'roadmap-summary' },
        `Не получилось: ${e.message || e}`));
    }
  }
}

// Wire up the button.
function wire() {
  const btn = $('#btn-roadmap');
  if (btn && !btn._roadmapWired) {
    btn._roadmapWired = true;
    btn.addEventListener('click', () => openRoadmap());
  }
}
document.addEventListener('DOMContentLoaded', wire);
if (document.readyState !== 'loading') wire();
