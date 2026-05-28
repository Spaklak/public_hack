import { $, el, fmtInt, fmtNum } from '../utils.js';

export function renderU4(u4, u1) {
  const stats = $('#u4-stats');
  if (!stats) return;
  stats.innerHTML = '';
  const n = (u1 && u1.n_rows) || u4.n || 1;
  const uniqueness = 1 - (u4.exact_count || 0) / n;
  [
    { num: fmtInt(u4.exact_count), lbl: 'точных дубликатов', sub: 'dist < 0.001', hint: 'u4-exact' },
    { num: fmtInt(u4.near_count), lbl: 'почти-дубликатов', sub: '0.001 ≤ d < 0.05', hint: 'u4-near' },
    { num: uniqueness.toFixed(2), lbl: 'уникальность · готовность', sub: '→ 1.00 после удаления', hint: 'u4-uniq' },
  ].forEach(s => {
    stats.appendChild(el('div', { class: 'dup-stat', html:
      `<div class="num tabular">${s.num}</div>` +
      `<div class="lbl" data-hint="${s.hint}">${s.lbl}</div>` +
      `<div class="sub">${s.sub}</div>`
    }));
  });

  const tbody = $('#u4-pairs');
  if (tbody) {
    tbody.innerHTML = '';
    (u4.top10_pairs || []).forEach((p, i) => {
      const tr = el('tr');
      tr.appendChild(el('td', { class: 'num' }, String(i + 1)));
      tr.appendChild(el('td', { class: 'mono' }, '#' + p.idx_a));
      tr.appendChild(el('td', { class: 'mono' }, '#' + p.idx_b));
      tr.appendChild(el('td', { class: 'num' }, fmtNum(p.distance, 6)));
      const act = el('td');
      const btn = el('button', { class: 'btn btn-sm', 'data-coming-soon': 'Открыть карточки объектов рядом с подсветкой различий по фичам.' }, 'Открыть');
      act.appendChild(btn);
      tr.appendChild(act);
      tbody.appendChild(tr);
    });
    if (!(u4.top10_pairs || []).length) {
      tbody.appendChild(el('tr', null, el('td', { colspan: '5', style: 'text-align:center; color: var(--fg-muted); padding: 18px;' }, 'Близких пар не найдено (расстояние ≥ ε₂)')));
    }
  }
  const foot = $('#u4-foot');
  if (foot) foot.textContent = (u4.exact_count || 0) + ' точных · ' + (u4.near_count || 0) + ' почти-дубликатов · σ = ' + fmtNum(u4.sigma, 4);

  renderFullDuplicates(u4);
}

function renderFullDuplicates(u4) {
  const full = u4.full_duplicates || {};
  const num = $('#u4-full-num');
  const sub = $('#u4-full-sub');
  const footP = $('#u4-full-foot');
  const footSummary = $('#u4-full-foot-summary');
  const dropBtn = $('#u4-full-drop');
  const groupsTbody = $('#u4-full-groups');
  const checkbox = $('#u4-full-include-ids');
  if (!num || !sub || !groupsTbody || !checkbox) return;

  const groups = full.groups_without_ids || [];
  const idLike = full.id_like_columns || [];

  function paint() {
    const withIds = !!checkbox.checked;
    const value = withIds ? (full.with_ids || 0) : (full.without_ids || 0);
    num.textContent = String(value);
    const nCols = withIds ? full.n_cols_used_with_ids : full.n_cols_used_without_ids;
    const idsHint = idLike.length
      ? ` · ID-колонки: ${idLike.slice(0, 5).map(c => `«${c}»`).join(', ')}${idLike.length > 5 ? '…' : ''}`
      : ' · ID-колонок не обнаружено';
    sub.textContent = `сравниваем ${nCols ?? '—'} колонок${withIds ? ' (включая ID)' : ' (без ID)'}${idsHint}`;

    if (footP) {
      if (groups.length) {
        footP.textContent = withIds
          ? 'Группы ниже считаются БЕЗ ID — переключи флажок чтобы увидеть нижнюю границу. С ID совпадений обычно меньше: ID уникальны.'
          : `Группы дубликатов (без ID-колонок): ${groups.length} ${groups.length === 1 ? 'группа' : 'групп'} показано. Внутри группы все объекты идентичны по всем не-ID колонкам.`;
      } else {
        footP.textContent = value > 0
          ? 'Дубликаты есть, но группы для отображения не построены — попробуй обновить анализ.'
          : 'Полных совпадений по значениям не обнаружено.';
      }
    }

    if (footSummary) {
      footSummary.innerHTML = value > 0
        ? `<strong>${value}</strong> строк${value === 1 ? 'а' : ''} к удалению (${withIds ? 'с учётом ID' : 'без ID'})`
        : 'удалять нечего';
    }
    if (dropBtn) {
      dropBtn.disabled = value === 0;
      // Прокидываем актуальное состояние в data-атрибуты — handler в actions.js
      // прочитает их в момент клика и сможет открыть модалку.
      dropBtn.dataset.fullCount = String(value);
      dropBtn.dataset.fullWithIds = withIds ? '1' : '0';
      dropBtn.dataset.fullIdLike = JSON.stringify(idLike);
    }

    groupsTbody.innerHTML = '';
    if (!groups.length) {
      groupsTbody.appendChild(
        el('tr', null,
          el('td', {
            colspan: '3',
            style: 'text-align:center; color: var(--fg-muted); padding: 14px;',
          }, value > 0 ? 'Группы не вычислены' : 'Полных совпадений нет')
        )
      );
      return;
    }
    groups.forEach((idxs, i) => {
      const tr = el('tr');
      tr.appendChild(el('td', { class: 'num' }, String(i + 1)));
      tr.appendChild(el('td', { class: 'num mono' }, String(idxs.length)));
      tr.appendChild(el('td', { class: 'mono', style: 'color: var(--fg-secondary);' },
        idxs.map(x => '#' + x).join(', ')));
      groupsTbody.appendChild(tr);
    });
  }

  paint();
  // onchange перезаписывается на каждом renderAll, поэтому замыкание `full`
  // всегда свежее. С addEventListener старый listener держал устаревший
  // snapshot и тык-отжатие возвращало «пропавшие» значения.
  checkbox.onchange = paint;
}
