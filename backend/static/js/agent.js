// Pandas-агент — теперь живёт в правой панели (#rail).
//
// SSE-streaming flow:
//   send → POST /agent/chat/stream (Server-Sent Events)
//     → {type: "thread", thread_id}        — сохраняем
//     → {type: "intent", intent}           — показываем «думаю...»
//     → {type: "plan", steps, ...}         — рендерим план
//     → {type: "exec_step", ...}           — добавляем шаг в trace по одному
//     → {type: "verify", verdict, reason}  — badge accept/replan/reject
//     → {type: "done", kind, payload}      — финальный текст / write-кнопки / ошибка
//
// Применение pending write:
//   apply → POST /agent/confirm → меняет state.versionId, перерисовка EDA.
//   cancel → POST /agent/cancel.

import { $, escapeHtml } from './utils.js';
import { API } from './api.js';
import { state, STORAGE_KEY_VID } from './state.js';

let threadId = null;
let sending = false;

const INTENT_LABELS = {
  smalltalk:      'small talk',
  read_query:     'read query',
  write_request:  'write request',
  mixed:          'mixed',
};

const STEP_ICONS = {
  enrich:       '🔍',
  final_read:   '📊',
  write:        '📝',
  done_no_code: '💬',
};

function refs() {
  return {
    messages: $('#rail-messages'),
    input:    $('#rail-input'),
    send:     $('#rail-send'),
    status:   $('#rail-status'),
    badge:    $('#rail-badge'),
  };
}

function scrollToBottom() {
  const msgs = $('#rail-messages');
  if (msgs && msgs.lastElementChild) {
    msgs.lastElementChild.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }
}

// Иконка ассистента (та же, что у DataForge в шапке rail).
const ASSISTANT_ICON =
  '<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">' +
  '<circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M5 5l2 2M17 17l2 2M2 12h3M19 12h3M5 19l2-2M17 7l2-2"/></svg>';

function appendMsg({ role, html, isError = false }) {
  const msgs = $('#rail-messages');
  if (!msgs) return null;
  const node = document.createElement('div');
  node.className = 'rail-msg' + (isError ? ' rail-msg-error' : '');
  const authorLabel = role === 'user'
    ? '<span class="dot"></span>Вы'
    : `${ASSISTANT_ICON} DataForge`;
  node.innerHTML = `<div class="author">${authorLabel}</div>${html}`;
  msgs.appendChild(node);
  scrollToBottom();
  return node;
}

function setBadge(text) {
  const b = $('#rail-badge');
  if (b) b.textContent = text;
}

async function postJSON(url, payload) {
  const resp = await fetch(url, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    const detail = data.detail || JSON.stringify(data) || resp.statusText;
    throw new Error(detail);
  }
  return data;
}

async function reloadEda(versionId) {
  state.versionId = versionId;
  localStorage.setItem(STORAGE_KEY_VID, versionId);
  try {
    const ed = await (await fetch(API + '/datasets/' + versionId + '/eda')).json();
    state.eda = ed;
    const mod = await import('./sections/all.js');
    if (mod && mod.renderAll) mod.renderAll(ed);
  } catch (e) {
    console.warn('agent: reloadEda failed', e);
  }
}

// ---------- Progress card (план + trace + verify) ----------

function buildProgressCard() {
  // Скелет: 4 секции, каждая со spinner-ом и пустым контейнером.
  const wrap = document.createElement('div');
  wrap.className = 'agent-progress';
  wrap.innerHTML = `
    <div class="agent-progress-section" data-section="plan" hidden>
      <div class="agent-progress-label"><span class="agent-spinner"></span>План</div>
      <ol class="agent-plan-list" data-plan-list></ol>
      <div class="agent-plan-criteria" data-plan-criteria hidden></div>
    </div>
    <div class="agent-progress-section" data-section="trace" hidden>
      <div class="agent-progress-label"><span class="agent-spinner"></span>Выполнение</div>
      <ul class="agent-trace-list" data-trace-list></ul>
    </div>
    <div class="agent-progress-section" data-section="verify" hidden>
      <div class="agent-progress-label"><span class="agent-spinner"></span>Верификация</div>
      <div class="agent-verify-row" data-verify-row></div>
    </div>
    <div class="agent-progress-section" data-section="final" hidden>
      <div class="agent-progress-label is-done"><span class="agent-spinner"></span>Ответ</div>
      <div class="agent-final-text" data-final-body></div>
    </div>
  `;
  return wrap;
}

function showSection(card, name) {
  const sec = card.querySelector(`[data-section="${name}"]`);
  if (sec) sec.hidden = false;
}

function markDone(card, name) {
  const sec = card.querySelector(`[data-section="${name}"]`);
  if (!sec) return;
  const lbl = sec.querySelector('.agent-progress-label');
  if (lbl) lbl.classList.add('is-done');
}

function renderPlan(card, evt) {
  showSection(card, 'plan');
  const list = card.querySelector('[data-plan-list]');
  if (!list) return;
  list.innerHTML = '';
  (evt.steps || []).forEach((step, i) => {
    const li = document.createElement('li');
    li.className = 'agent-plan-step';
    const tag = step.expected_intent_label || '';
    li.innerHTML = `
      <span class="agent-plan-step-num">${i + 1}</span>
      <span class="agent-plan-step-goal">${escapeHtml(step.goal || '')}${tag ? `<span class="agent-plan-step-tag">${escapeHtml(tag)}</span>` : ''}</span>
    `;
    list.appendChild(li);
  });
  const crit = card.querySelector('[data-plan-criteria]');
  if (crit) {
    if (evt.success_criteria) {
      crit.textContent = 'критерий успеха: ' + evt.success_criteria;
      crit.hidden = false;
    } else {
      crit.hidden = true;
    }
  }
  scrollToBottom();
}

function renderExecStep(card, evt) {
  showSection(card, 'trace');
  const list = card.querySelector('[data-trace-list]');
  if (!list) return;
  const icon = STEP_ICONS[evt.intent_label] || '•';
  const tag = evt.intent_label || '';
  const hyp = evt.observation_hypothesis || '';
  const code = evt.code || '';
  const obs = evt.observation_repr || '';
  const err = evt.error || '';

  const li = document.createElement('li');
  li.className = 'agent-trace-item';
  let bodyHtml = '';
  if (hyp || tag) {
    bodyHtml += `<div class="agent-trace-hyp"><span class="agent-trace-tag">${escapeHtml(tag)}</span>${escapeHtml(hyp)}</div>`;
  }
  if (code) {
    bodyHtml += `<pre class="agent-trace-code">${escapeHtml(code)}</pre>`;
  }
  if (err) {
    bodyHtml += `<pre class="agent-trace-obs agent-trace-error">${escapeHtml(err)}</pre>`;
  } else if (obs) {
    bodyHtml += `<pre class="agent-trace-obs">${escapeHtml(obs)}</pre>`;
  }
  li.innerHTML = `
    <span class="agent-trace-icon">${icon}</span>
    <div class="agent-trace-body">${bodyHtml}</div>
  `;
  list.appendChild(li);
  scrollToBottom();
}

function renderVerify(card, evt) {
  showSection(card, 'verify');
  const row = card.querySelector('[data-verify-row]');
  if (!row) return;
  const verdict = evt.verdict || '';
  const badgeClass =
    verdict === 'accept' ? 'is-accept' :
    verdict === 'replan' ? 'is-replan' :
    verdict === 'reject' ? 'is-reject' : '';
  row.innerHTML = `
    <span class="agent-verify-badge ${badgeClass}">${escapeHtml(verdict)}</span>
    <span class="agent-verify-reason">${escapeHtml(evt.reason || '')}</span>
  `;
}

function renderFinal(card, msgNode, evt) {
  markDone(card, 'plan');
  markDone(card, 'trace');
  markDone(card, 'verify');
  showSection(card, 'final');
  const body = card.querySelector('[data-final-body]');
  if (!body) return;
  const kind = evt.kind || 'error';
  const p = evt.payload || {};

  if (kind === 'answer') {
    body.innerHTML = `<p>${escapeHtml(p.text || '')}</p>`;
    return;
  }
  if (kind === 'read_result') {
    let html = `<p>${escapeHtml(p.text || '')}</p>`;
    // code и result уже видны в trace — здесь только финальный текст.
    body.innerHTML = html;
    return;
  }
  if (kind === 'write_pending') {
    let html = `<p>${escapeHtml(p.text || p.summary || '')}</p>`;
    if (p.code) html += `<pre>${escapeHtml(p.code)}</pre>`;
    html += `<div class="followup">
      <button class="btn btn-sm btn-primary" data-agent-apply type="button">Применить</button>
      <button class="btn btn-sm" data-agent-cancel type="button" style="margin-left:6px;">Отменить</button>
    </div>`;
    body.innerHTML = html;
    setBadge('AI · pending');
    body.querySelector('[data-agent-apply]')?.addEventListener('click', () => applyPending(msgNode));
    body.querySelector('[data-agent-cancel]')?.addEventListener('click', () => cancelPending(msgNode));
    return;
  }
  // error
  const extra = p.error ? `<br><span style="color: var(--fg-muted); font-family: var(--font-mono); font-size: 11px;">${escapeHtml(p.error)}</span>` : '';
  body.innerHTML = `<p style="color: var(--red);">${escapeHtml(p.text || 'Ошибка')}${extra}</p>`;
}

// ---------- SSE parser ----------

async function readSse(response, onEvent) {
  if (!response.body || !response.body.getReader) {
    throw new Error('streaming not supported by browser');
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buffer.indexOf('\n\n')) !== -1) {
      const raw = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      const dataLine = raw.split('\n').find(l => l.startsWith('data:'));
      if (!dataLine) continue;
      const json = dataLine.slice(5).trim();
      if (!json) continue;
      try {
        onEvent(JSON.parse(json));
      } catch (e) {
        console.warn('agent: bad SSE chunk', json, e);
      }
    }
  }
  // tail flush — на случай если последний event без \n\n
  buffer = buffer.trim();
  if (buffer.startsWith('data:')) {
    const json = buffer.slice(5).trim();
    if (json) {
      try { onEvent(JSON.parse(json)); } catch {}
    }
  }
}

// ---------- main send ----------

async function sendMessage(prefill) {
  if (sending) return;
  const r = refs();
  if (!state.versionId) {
    appendMsg({ role: 'assistant', html: '<p>Сначала загрузи датасет — без него мне нечего читать.</p>', isError: true });
    return;
  }
  const text = (prefill ?? r.input?.value ?? '').trim();
  if (!text) return;

  appendMsg({ role: 'user', html: `<p>${escapeHtml(text)}</p>` });
  if (r.input) r.input.value = '';
  sending = true;
  if (r.send) r.send.disabled = true;

  // Один общий .rail-msg на весь turn. Внутри — карточка прогресса.
  const card = buildProgressCard();
  const html = card.outerHTML;
  const msgNode = appendMsg({ role: 'assistant', html });
  // забираем актуальную ссылку на card после appendMsg (innerHTML парсит заново)
  const realCard = msgNode?.querySelector('.agent-progress');

  let gotDone = false;

  try {
    const resp = await fetch(`${API}/datasets/${state.versionId}/agent/chat/stream`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ message: text, thread_id: threadId }),
    });
    if (!resp.ok) {
      throw new Error('stream HTTP ' + resp.status);
    }

    await readSse(resp, (evt) => {
      if (!realCard) return;
      switch (evt.type) {
        case 'thread':
          threadId = evt.thread_id || threadId;
          break;
        case 'intent':
          // intent сам по себе пользователю не показываем — он отразится в плане.
          // Но если smalltalk — следующий event сразу done.
          break;
        case 'plan':
          renderPlan(realCard, evt);
          markDone(realCard, 'plan');
          break;
        case 'exec_step':
          renderExecStep(realCard, evt);
          break;
        case 'verify':
          markDone(realCard, 'trace');
          renderVerify(realCard, evt);
          markDone(realCard, 'verify');
          break;
        case 'done':
          gotDone = true;
          renderFinal(realCard, msgNode, evt);
          break;
        default:
          break;
      }
      scrollToBottom();
    });

    if (!gotDone) {
      // поток закрылся без done — суррогатная ошибка
      renderFinal(realCard, msgNode, {
        kind: 'error',
        payload: { text: 'Поток оборвался без финального события.' },
      });
    }
  } catch (e) {
    if (realCard) {
      renderFinal(realCard, msgNode, {
        kind: 'error',
        payload: { text: String(e.message || e), error: 'stream_failure' },
      });
    } else {
      appendMsg({ role: 'assistant', html: `<p>${escapeHtml(String(e.message || e))}</p>`, isError: true });
    }
  } finally {
    sending = false;
    if (r.send) r.send.disabled = false;
    r.input?.focus();
  }
}

// ---------- apply / cancel (после write_pending) ----------

async function applyPending(node) {
  if (!threadId || !state.versionId) return;
  node.querySelectorAll('button').forEach(b => { b.disabled = true; });
  try {
    const data = await postJSON(
      `${API}/datasets/${state.versionId}/agent/confirm`,
      { thread_id: threadId },
    );
    setBadge('AI');
    if (data.kind === 'ok' && data.new_version_id) {
      appendMsg({
        role: 'assistant',
        html: `<p>Готово. Новая версия: <code>${escapeHtml(data.new_version_id.slice(0, 8))}…</code> · ${data.n_rows} строк × ${data.n_cols} колонок.</p>`,
      });
      await reloadEda(data.new_version_id);
    } else {
      appendMsg({
        role: 'assistant',
        html: `<p>${escapeHtml(data.text || data.error || 'не удалось применить')}</p>`,
        isError: true,
      });
    }
  } catch (e) {
    setBadge('AI');
    appendMsg({ role: 'assistant', html: `<p>${escapeHtml(String(e.message || e))}</p>`, isError: true });
  }
}

async function cancelPending(node) {
  if (!threadId || !state.versionId) return;
  node.querySelectorAll('button').forEach(b => { b.disabled = true; });
  try {
    await postJSON(
      `${API}/datasets/${state.versionId}/agent/cancel`,
      { thread_id: threadId },
    );
    setBadge('AI');
    appendMsg({ role: 'assistant', html: '<p>Операция отменена.</p>' });
  } catch (e) {
    appendMsg({ role: 'assistant', html: `<p>${escapeHtml(String(e.message || e))}</p>`, isError: true });
  }
}

// ---------- wiring ----------

function wire() {
  const r = refs();
  r.send?.addEventListener('click', () => sendMessage());
  r.input?.addEventListener('keydown', (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
      e.preventDefault();
      sendMessage();
    }
  });
}
document.addEventListener('DOMContentLoaded', wire);
if (document.readyState !== 'loading') wire();
