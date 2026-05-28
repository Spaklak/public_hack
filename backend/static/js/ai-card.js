import { $ } from './utils.js';
import { API } from './api.js';
import { state, STORAGE_KEY_VID } from './state.js';
import { toast } from './toast.js';

export function resetAiCardUi() {
  const box = $('#ai-card-content');
  const status = $('#ai-card-status');
  if (box) { box.style.display = 'none'; box.innerHTML = ''; }
  if (status) { status.style.display = 'none'; status.textContent = ''; }
  const regen = $('#btn-ai-card-regen');
  const gen = $('#btn-ai-card');
  if (regen) regen.style.display = 'none';
  if (gen) gen.style.display = '';
}

export async function generateAiCard(force) {
  const vid = state.versionId;
  if (!vid) {
    toast('AI-карточка', 'нет активного датасета');
    return;
  }
  const btn = $('#btn-ai-card');
  const btnRegen = $('#btn-ai-card-regen');
  const box = $('#ai-card-content');
  const status = $('#ai-card-status');
  if (btn) { btn.disabled = true; btn.textContent = 'Генерация…'; }
  if (btnRegen) btnRegen.disabled = true;
  try {
    const resp = await fetch(
      API + '/datasets/' + vid + '/ai/card' + (force ? '?force=true' : ''),
      { method: 'POST' }
    );
    if (!resp.ok) {
      const txt = await resp.text();
      toast('AI-карточка: ошибка', txt.slice(0, 280));
      return;
    }
    const data = await resp.json();
    if (box) {
      box.innerHTML = renderMarkdown(data.markdown || '');
      box.style.display = '';
    }
    if (status) {
      const tag = data.cached ? '⌛ из кэша' : '✓ свежий';
      const model = data.model ? (' · модель: ' + data.model) : '';
      let stTxt = 'статус: ' + data.status + ' · ' + tag + model;
      if (data.status !== 'ok') {
        stTxt += ' · резервный markdown из метрик';
        if (data.error) stTxt += ' (' + data.error.slice(0, 80) + ')';
      }
      status.textContent = stTxt;
      status.style.display = '';
    }
    if (btnRegen) btnRegen.style.display = '';
    if (btn) btn.style.display = 'none';
  } catch (e) {
    toast('AI-карточка: ошибка', e.message || String(e));
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = 'Сгенерировать'; }
    if (btnRegen) btnRegen.disabled = false;
  }
}

// Minimal markdown renderer (headings, bold, code, lists).
function escHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function renderInlineMd(s) {
  let out = escHtml(s);
  out = out.replace(/`([^`]+)`/g, (_, t) => '<code class="mono">' + t + '</code>');
  out = out.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  out = out.replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>');
  return out;
}

export function renderMarkdown(md) {
  const lines = String(md || '').split(/\r?\n/);
  const out = [];
  let inList = null;
  let inCode = false;
  function closeList() {
    if (inList) { out.push('</' + inList + '>'); inList = null; }
  }
  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i];
    if (raw.startsWith('```')) {
      if (!inCode) {
        closeList();
        inCode = true;
        out.push('<pre class="md-pre"><code>');
      } else {
        inCode = false;
        out.push('</code></pre>');
      }
      continue;
    }
    if (inCode) {
      out.push(escHtml(raw));
      continue;
    }
    const line = raw.trimEnd();
    if (!line.trim()) { closeList(); continue; }
    let m;
    if ((m = line.match(/^(#{1,6})\s+(.*)$/))) {
      closeList();
      const level = m[1].length;
      out.push('<h' + level + ' class="md-h md-h' + level + '">' + renderInlineMd(m[2]) + '</h' + level + '>');
      continue;
    }
    if ((m = line.match(/^(\d+)[.)]\s+(.*)$/))) {
      if (inList !== 'ol') { closeList(); out.push('<ol class="md-ol">'); inList = 'ol'; }
      out.push('<li>' + renderInlineMd(m[2]) + '</li>');
      continue;
    }
    if ((m = line.match(/^[-*]\s+(.*)$/))) {
      if (inList !== 'ul') { closeList(); out.push('<ul class="md-ul">'); inList = 'ul'; }
      out.push('<li>' + renderInlineMd(m[1]) + '</li>');
      continue;
    }
    closeList();
    out.push('<p class="md-p">' + renderInlineMd(line) + '</p>');
  }
  closeList();
  if (inCode) out.push('</code></pre>');
  return out.join('\n');
}

// Wire up buttons + preload cached card on restore.
const btnAiCard = $('#btn-ai-card');
const btnAiCardRegen = $('#btn-ai-card-regen');
if (btnAiCard) btnAiCard.addEventListener('click', () => generateAiCard(false));
if (btnAiCardRegen) btnAiCardRegen.addEventListener('click', () => generateAiCard(true));

(async function preloadAiCard() {
  try {
    const lastVid = localStorage.getItem(STORAGE_KEY_VID);
    if (!lastVid) return;
    await new Promise(r => setTimeout(r, 50));
    const resp = await fetch(API + '/datasets/' + lastVid + '/ai/card', { method: 'GET' });
    if (!resp.ok) return;
    const data = await resp.json();
    if (data.markdown && data.status === 'ok') {
      const box = $('#ai-card-content');
      const status = $('#ai-card-status');
      const btn = $('#btn-ai-card');
      const btnRegen = $('#btn-ai-card-regen');
      if (box) { box.innerHTML = renderMarkdown(data.markdown); box.style.display = ''; }
      if (status) { status.textContent = 'статус: из кэша · модель: ' + (data.model || '—'); status.style.display = ''; }
      if (btnRegen) btnRegen.style.display = '';
      if (btn) btn.style.display = 'none';
    }
  } catch (_) { /* noop */ }
})();
