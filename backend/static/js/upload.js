import { $, el, fmtInt, fmtSize, humanizeTitle, translateTaskType } from './utils.js';
import { API } from './api.js';
import { state, STORAGE_KEY_VID } from './state.js';
import { toast } from './toast.js';
import { renderU1 } from './sections/u1.js';
import { renderReadinessSkeleton } from './sections/readiness.js';
import { renderAll } from './sections/all.js';

const uploadScreen = $('#upload-screen');
const mainScreen = $('#main');
const dropzone = $('#dropzone');
const fileInput = $('#file-input');
const uploadStatus = $('#upload-status');
const btnDemo = $('#btn-demo');
const btnNewUpload = $('#btn-new-upload');

function setUploadStatus(text, kind) {
  if (!uploadStatus) return;
  uploadStatus.textContent = text;
  uploadStatus.className = kind || 'sub';
}

if (dropzone) {
  ['dragenter', 'dragover'].forEach(evt => dropzone.addEventListener(evt, (e) => {
    e.preventDefault(); dropzone.classList.add('drag-over');
  }));
  ['dragleave', 'drop'].forEach(evt => dropzone.addEventListener(evt, (e) => {
    e.preventDefault(); dropzone.classList.remove('drag-over');
  }));
  dropzone.addEventListener('drop', (e) => {
    const f = e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) uploadFile(f);
  });
}
if (fileInput) {
  fileInput.addEventListener('change', (e) => {
    const f = e.target.files && e.target.files[0];
    if (f) uploadFile(f);
  });
}
if (btnDemo) {
  btnDemo.addEventListener('click', () => {
    toast('демо-датасет', 'Загрузка примерного датасета будет автоматизирована позже — пока перетащите ai_student_impact_dataset (1).csv в окно загрузки.');
  });
}
if (btnNewUpload) {
  btnNewUpload.addEventListener('click', () => {
    if (mainScreen) mainScreen.classList.add('hidden');
    if (uploadScreen) uploadScreen.classList.remove('hidden');
    setUploadStatus('Готов к загрузке.', 'sub');
    if (fileInput) fileInput.value = '';
  });
}

function showMain() {
  if (uploadScreen) uploadScreen.classList.add('hidden');
  if (mainScreen) mainScreen.classList.remove('hidden');
}

async function uploadFile(file) {
  setUploadStatus('Загрузка ' + file.name + '...', 'sub');
  const fd = new FormData();
  fd.append('file', file);
  try {
    const resp = await fetch(API + '/upload', { method: 'POST', body: fd });
    if (!resp.ok) {
      const err = await resp.text();
      setUploadStatus('Ошибка: ' + err.slice(0, 200), 'err');
      return;
    }
    const data = await resp.json();
    state.versionId = data.version_id;
    state.fileName = file.name;
    state.fileSize = file.size;
    state.u1 = data.u1;
    localStorage.setItem(STORAGE_KEY_VID, data.version_id);

    setUploadStatus('OK · режим ' + data.detected_mode + ' · метка = ' + (data.detected_label || '—'), 'ok');
    showMain();
    renderUpload(data);
    // Lazy import to avoid circular dep at module top
    const { runAnalyze } = await import('./analyze.js');
    runAnalyze();
  } catch (e) {
    setUploadStatus('Ошибка сети: ' + (e.message || e), 'err');
  }
}

export function renderUpload(uploadResp) {
  const u1 = uploadResp.u1;
  document.title = 'DataForge · ' + (state.fileName || 'dataset');

  const bcName = $('#bc-dataset-name'); if (bcName) bcName.textContent = state.fileName || 'dataset';
  const bcVer = $('#bc-version'); if (bcVer) bcVer.textContent = 'v1 · ' + new Date().toLocaleDateString('ru-RU', { day: '2-digit', month: 'short' });
  const navMode = $('#nav-mode-badge'); if (navMode) navMode.textContent = uploadResp.detected_mode || '—';

  const heroMode = $('#hero-mode'); if (heroMode) heroMode.textContent = uploadResp.detected_mode === 'B' ? 'B · Bootstrap' : (uploadResp.detected_mode || '—');
  const heroTask = $('#hero-task'); if (heroTask) heroTask.textContent = translateTaskType(u1.task_type);
  const heroClasses = $('#hero-classes'); if (heroClasses) heroClasses.textContent = (u1.n_classes ? (u1.n_classes <= 2 ? 'бинарная · ' : 'мультикласс · ') + u1.n_classes + ' классов' : '— классов');
  const heroFile = $('#hero-filechip'); if (heroFile) heroFile.textContent = (state.fileName || 'dataset') + ' · ' + fmtSize(state.fileSize);

  const heroTitle = $('#hero-title'); if (heroTitle) heroTitle.textContent = humanizeTitle(state.fileName || 'dataset');
  const heroSub = $('#hero-sub');
  if (heroSub) {
    if (uploadResp.detected_mode === 'B') {
      heroSub.textContent = 'Размеченный датасет без модели. Дополнительный анализ доступен через теневую модель (LogReg, 5-fold CV).';
    } else {
      heroSub.textContent = 'Детектирован режим ' + uploadResp.detected_mode + '. В этой итерации полностью поддерживается только режим B (Bootstrap).';
    }
  }

  const heroRows = $('#hero-rows'); if (heroRows) heroRows.textContent = fmtInt(u1.n_rows);
  const heroRowsDelta = $('#hero-rows-delta'); if (heroRowsDelta) heroRowsDelta.textContent = (uploadResp.needs_confirmation ? 'требуется выбор колонки-метки' : 'метка: ' + (uploadResp.detected_label || '—'));
  const heroCols = $('#hero-cols'); if (heroCols) heroCols.textContent = fmtInt(u1.n_columns_total);
  const heroColsDelta = $('#hero-cols-delta'); if (heroColsDelta) heroColsDelta.textContent = `${u1.n_numeric} числ · ${u1.n_categorical} катег · ${u1.n_bool} bool · ${u1.n_text} текст`;
  const heroNcls = $('#hero-nclasses'); if (heroNcls) heroNcls.textContent = fmtInt(u1.n_classes || 0);
  const heroClsDelta = $('#hero-classes-delta'); if (heroClsDelta) heroClsDelta.textContent = (u1.classes || []).join(' · ') || '—';

  const heroElapsed = $('#hero-elapsed'); if (heroElapsed) heroElapsed.textContent = 'анализ…';
  const heroElapsedDelta = $('#hero-elapsed-delta'); if (heroElapsedDelta) heroElapsedDelta.textContent = 'фоновый расчёт метрик';

  renderU1(u1);
  renderReadinessSkeleton();
}

export { showMain };
