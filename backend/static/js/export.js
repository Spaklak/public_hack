// Экспорт текущей версии датасета. Версия = state.versionId, то есть та,
// что сейчас отображается на фронте (не последняя по lineage и не последняя
// версия в STORE — а именно текущая в UI).

import { $ } from './utils.js';
import { API } from './api.js';
import { state } from './state.js';
import { openModal } from './modal.js';

async function exportDataset() {
  if (!state.versionId) {
    alert('Сначала загрузи датасет.');
    return;
  }

  const u1 = (state.eda && state.eda.metrics && state.eda.metrics.U1) || {};
  const nRows = u1.n_rows;
  const nFeatures = u1.n_features;
  const ignored = (u1.ignore_columns || []).length;
  const versionShort = state.versionId.slice(0, 8);

  const info =
    `Версия: <code>${versionShort}…</code>` +
    (nRows ? ` · ${nRows} строк × ${nFeatures || '—'} активных колонок` : '') +
    (ignored ? ` · игнорируется ${ignored} колонок (по умолчанию исключаются из выгрузки)` : '');

  const values = await openModal({
    title: 'Экспорт датасета',
    sub: 'Скачается именно та версия, что сейчас отображается на странице.',
    submitLabel: 'Скачать',
    fields: [
      { type: 'info', name: '_info', html: info },
      {
        type: 'radio',
        name: 'format',
        label: 'Формат',
        options: [
          { value: 'csv',     label: 'CSV (utf-8-sig, для Excel)' },
          { value: 'parquet', label: 'Parquet (компактнее, для pandas/Spark)' },
        ],
        default: 'csv',
      },
      {
        type: 'radio',
        name: 'apply_ignore',
        label: 'Игнорируемые колонки',
        options: [
          { value: 'true',  label: 'Исключить (как видно в UI)' },
          { value: 'false', label: 'Включить все колонки' },
        ],
        default: 'true',
      },
    ],
  });
  if (!values) return;

  const params = new URLSearchParams({
    format: values.format,
    apply_ignore: values.apply_ignore,
  });
  const url = `${API}/datasets/${state.versionId}/download?${params.toString()}`;

  // Триггерим скачивание через скрытую <a download>. Фоновых запросов не нужно —
  // Content-Disposition: attachment делает всю работу.
  const a = document.createElement('a');
  a.href = url;
  a.rel = 'noopener';
  // Имя файла придёт из Content-Disposition; download="" даёт браузеру намёк
  // не открывать вкладку.
  a.download = '';
  document.body.appendChild(a);
  a.click();
  a.remove();
}

function wire() {
  const btn = $('#btn-export');
  if (btn && !btn._exportWired) {
    btn._exportWired = true;
    btn.addEventListener('click', exportDataset);
  }
}
document.addEventListener('DOMContentLoaded', wire);
if (document.readyState !== 'loading') wire();
