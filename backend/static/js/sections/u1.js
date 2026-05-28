import { $, el, fmtSize, escapeHtml, translateTaskType } from '../utils.js';

export function renderU1(u1) {
  const tbody = $('#u1-tbody');
  if (!tbody) return;
  tbody.innerHTML = '';
  const rows = [
    ['Файл', `${u1.file && u1.file.name} · ${fmtSize(u1.file && u1.file.size_bytes)} · ${(u1.file && u1.file.uploaded_at ? new Date(u1.file.uploaded_at).toLocaleString() : '')}`, 'загружено'],
    ['Тип задачи', `${translateTaskType(u1.task_type)}${u1.n_classes && u1.n_classes <= 2 ? ' · бинарная' : (u1.n_classes ? ' · мультикласс' : '')}`, 'автоопределение'],
    ['Колонка-метка', u1.label_column ? u1.label_column : '— не выбрана —', 'автоопределение'],
    ['Подкейс', `${u1.detected_mode} · ${u1.detected_mode === 'B' ? 'Bootstrap — есть метки, нет предсказаний' : '—'}`, 'автоопределение'],
    ['Строки · колонки', `${u1.n_rows} × ${u1.n_columns_total}`, ''],
    ['Память', `${u1.memory_mb} МБ в pandas`, ''],
    ['Классы', (u1.classes || []).join(' / ') || '—', ''],
    ['Игнорируемые колонки', (u1.ignore_columns || []).join(', ') || '—', 'предложено'],
  ];
  rows.forEach(([k, v, src]) => {
    const tr = el('tr');
    tr.appendChild(el('td', null, k));
    const td = el('td');
    td.innerHTML = `<span class="mono">${escapeHtml(String(v))}</span>`;
    tr.appendChild(td);
    const tds = el('td');
    if (src) {
      const c = el('span', { class: 'chip' }, src);
      tds.appendChild(c);
    }
    tr.appendChild(tds);
    tbody.appendChild(tr);
  });
}
