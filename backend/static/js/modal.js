// Generic modal dialog system. Replaces window.prompt / window.confirm.
//
// Usage:
//   const values = await openModal({
//     title: 'Удалить колонки',
//     sub: 'Описание действия.',
//     submitLabel: 'Удалить',
//     fields: [
//       { type: 'checkbox-list', name: 'columns', label: 'Колонки',
//         options: [{ value: 'col_a', label: 'col_a' }], min: 1 },
//     ],
//   });
//   if (values === null) return; // user cancelled
//   // values.columns is the array of selected column names
//
// Field types: text, number, select, radio, checkbox-list.
// Each field supports optional `default`, `hint`, `required`, `min`, `max`.
// Number-only: `step`.
// A field can have `dependsOn: { otherFieldName: value | [values] }` —
// it's shown only when sibling field has matching value.

import { el } from './utils.js';

let activeModal = null;

export function openModal(spec) {
  return new Promise((resolve) => {
    if (activeModal) {
      activeModal.cleanup();
      activeModal = null;
    }

    const backdrop = el('div', { class: 'modal-backdrop' });
    const modal = el('div', { class: 'modal', role: 'dialog', 'aria-modal': 'true' });
    backdrop.appendChild(modal);

    // Head
    const head = el('div', { class: 'modal-head' });
    head.appendChild(el('h3', null, spec.title || 'Действие'));
    const closeBtn = el('button', { class: 'modal-close', type: 'button', 'aria-label': 'Закрыть' }, '×');
    head.appendChild(closeBtn);
    modal.appendChild(head);

    // Body + form
    const body = el('div', { class: 'modal-body' });
    if (spec.sub) body.appendChild(el('p', { class: 'modal-sub' }, spec.sub));

    const form = el('form', { class: 'modal-form', novalidate: 'true' });
    const refs = {};
    (spec.fields || []).forEach(field => {
      const row = buildField(field, refs);
      form.appendChild(row);
    });
    body.appendChild(form);
    modal.appendChild(body);

    // Foot
    const foot = el('div', { class: 'modal-foot' });
    const cancelBtn = el('button', { class: 'btn btn-sm', type: 'button' }, spec.cancelLabel || 'Отмена');
    const submitBtn = el('button', { class: 'btn btn-sm btn-primary', type: 'submit' }, spec.submitLabel || 'Применить');
    submitBtn.addEventListener('click', (e) => {
      e.preventDefault();
      form.requestSubmit ? form.requestSubmit() : form.dispatchEvent(new Event('submit', { cancelable: true }));
    });
    foot.appendChild(cancelBtn);
    foot.appendChild(submitBtn);
    modal.appendChild(foot);

    function cleanup() {
      backdrop.remove();
      document.removeEventListener('keydown', onKey);
      activeModal = null;
    }

    function updateDependsOn() {
      (spec.fields || []).forEach(f => {
        if (!f.dependsOn) return;
        const row = refs[f.name]?.row;
        if (!row) return;
        const matches = Object.entries(f.dependsOn).every(([dn, dv]) => {
          const otherField = spec.fields.find(x => x.name === dn);
          const otherVal = readField(otherField, refs[dn]);
          return Array.isArray(dv) ? dv.includes(otherVal) : otherVal === dv;
        });
        row.style.display = matches ? '' : 'none';
      });
    }

    function readAllValues() {
      const values = {};
      for (const f of (spec.fields || [])) {
        values[f.name] = readField(f, refs[f.name]);
      }
      return values;
    }

    // Динамический пересчёт `info`-полей с колбэком `compute(values) -> html`.
    // Это даёт превью «при k=1.5 затронуто 200 строк» в живом режиме без сабмита.
    function updateComputedInfo() {
      const values = readAllValues();
      (spec.fields || []).forEach(f => {
        if (f.type !== 'info' || typeof f.compute !== 'function') return;
        const ref = refs[f.name];
        if (!ref?.infoEl) return;
        try {
          const html = f.compute(values);
          ref.infoEl.innerHTML = html != null ? String(html) : '';
        } catch (e) {
          ref.infoEl.innerHTML = '<span style="color: var(--red);">ошибка превью: ' + (e.message || e) + '</span>';
        }
      });
    }

    form.addEventListener('change', () => { updateDependsOn(); updateComputedInfo(); });
    form.addEventListener('input',  () => { updateDependsOn(); updateComputedInfo(); });
    updateDependsOn();
    updateComputedInfo();

    form.addEventListener('submit', (e) => {
      e.preventDefault();
      const values = {};
      const errors = {};
      for (const f of (spec.fields || [])) {
        if (f.dependsOn) {
          const matches = Object.entries(f.dependsOn).every(([dn, dv]) => {
            const otherField = spec.fields.find(x => x.name === dn);
            const otherVal = readField(otherField, refs[dn]);
            return Array.isArray(dv) ? dv.includes(otherVal) : otherVal === dv;
          });
          if (!matches) continue;
        }
        const v = readField(f, refs[f.name]);
        const err = validate(f, v);
        if (err) errors[f.name] = err;
        values[f.name] = v;
      }
      clearErrors(refs);
      if (Object.keys(errors).length) {
        showErrors(errors, refs);
        return;
      }
      cleanup();
      resolve(values);
    });

    cancelBtn.addEventListener('click', () => { cleanup(); resolve(null); });
    closeBtn.addEventListener('click', () => { cleanup(); resolve(null); });
    backdrop.addEventListener('mousedown', (e) => {
      if (e.target === backdrop) { cleanup(); resolve(null); }
    });

    function onKey(e) {
      if (e.key === 'Escape') { cleanup(); resolve(null); }
    }
    document.addEventListener('keydown', onKey);

    document.body.appendChild(backdrop);
    setTimeout(() => {
      const first = form.querySelector('input:not([type="hidden"]), select, textarea');
      if (first) first.focus();
    }, 30);

    activeModal = { cleanup };
  });
}

function buildField(field, refs) {
  const row = el('div', { class: 'form-row' });
  const ref = { row };
  refs[field.name] = ref;

  if (field.label) row.appendChild(el('label', { class: 'form-label' }, field.label));

  if (field.type === 'text' || field.type === 'number') {
    const input = el('input', {
      type: field.type,
      name: field.name,
      class: 'form-input',
      value: field.default != null ? String(field.default) : '',
      placeholder: field.placeholder || '',
    });
    if (field.min != null) input.min = String(field.min);
    if (field.max != null) input.max = String(field.max);
    if (field.step != null) input.step = String(field.step);
    row.appendChild(input);
    ref.input = input;
  } else if (field.type === 'select') {
    const sel = el('select', { name: field.name, class: 'form-input' });
    (field.options || []).forEach(o => {
      const opt = el('option', { value: String(o.value) }, o.label != null ? o.label : String(o.value));
      if (field.default != null && String(o.value) === String(field.default)) opt.selected = true;
      sel.appendChild(opt);
    });
    row.appendChild(sel);
    ref.input = sel;
  } else if (field.type === 'radio') {
    const group = el('div', { class: 'radio-group' });
    (field.options || []).forEach(o => {
      const opt = el('label', { class: 'radio-option' });
      const inp = el('input', { type: 'radio', name: field.name, value: String(o.value) });
      if (field.default != null && String(o.value) === String(field.default)) inp.checked = true;
      opt.appendChild(inp);
      const wrap = el('div', { class: 'opt-text' });
      wrap.appendChild(el('span', { class: 'opt-label' }, o.label != null ? o.label : String(o.value)));
      if (o.hint) wrap.appendChild(el('span', { class: 'opt-hint' }, o.hint));
      opt.appendChild(wrap);
      group.appendChild(opt);
    });
    row.appendChild(group);
    ref.group = group;
  } else if (field.type === 'checkbox-list') {
    const list = el('div', { class: 'checkbox-list' });
    (field.options || []).forEach(o => {
      const lab = el('label', { class: 'checkbox-option' });
      const inp = el('input', { type: 'checkbox', name: field.name, value: String(o.value) });
      if (Array.isArray(field.default) && field.default.map(String).includes(String(o.value))) inp.checked = true;
      lab.appendChild(inp);
      lab.appendChild(el('span', { class: 'opt-label' }, o.label != null ? o.label : String(o.value)));
      list.appendChild(lab);
    });
    row.appendChild(list);
    ref.group = list;
  } else if (field.type === 'info') {
    // Чисто информационная строка без инпута. Если задан `field.compute(values) → html`,
    // содержимое перерасчитывается при изменении формы (через updateComputedInfo).
    const initialHtml = field.html != null ? field.html
                      : field.text != null ? field.text : '';
    const infoEl = el('div', { class: 'form-info', html: initialHtml });
    row.appendChild(infoEl);
    ref.infoEl = infoEl;
  }

  if (field.hint) row.appendChild(el('span', { class: 'form-hint' }, field.hint));
  ref.errorEl = el('span', { class: 'form-error', style: 'display:none' });
  row.appendChild(ref.errorEl);

  return row;
}

function readField(field, ref) {
  if (!ref) return null;
  if (field.type === 'info') return null;
  if (field.type === 'text') return ref.input ? ref.input.value : '';
  if (field.type === 'number') {
    if (!ref.input) return null;
    if (ref.input.value === '') return null;
    const v = parseFloat(ref.input.value);
    return Number.isFinite(v) ? v : null;
  }
  if (field.type === 'select') return ref.input ? ref.input.value : null;
  if (field.type === 'radio') {
    if (!ref.group) return null;
    const checked = ref.group.querySelector('input:checked');
    return checked ? checked.value : null;
  }
  if (field.type === 'checkbox-list') {
    if (!ref.group) return [];
    return Array.from(ref.group.querySelectorAll('input:checked')).map(i => i.value);
  }
  return null;
}

function validate(field, v) {
  if (field.type === 'info') return null;
  const empty = v === null || v === '' || (Array.isArray(v) && !v.length);
  if (field.required !== false && empty) {
    return 'обязательное поле';
  }
  if (empty) return null;
  if (field.type === 'number') {
    if (field.min != null && v < field.min) return `минимум ${field.min}`;
    if (field.max != null && v > field.max) return `максимум ${field.max}`;
  }
  if (field.type === 'checkbox-list' && field.min != null) {
    if (!Array.isArray(v) || v.length < field.min) {
      return field.min === 1 ? 'выберите хотя бы один' : `выберите минимум ${field.min}`;
    }
  }
  return null;
}

function showErrors(errors, refs) {
  Object.entries(errors).forEach(([name, msg]) => {
    const ref = refs[name];
    if (!ref?.errorEl) return;
    ref.errorEl.textContent = msg;
    ref.errorEl.style.display = '';
    ref.row?.classList.add('has-error');
  });
}

function clearErrors(refs) {
  Object.values(refs).forEach(ref => {
    if (ref.errorEl) ref.errorEl.style.display = 'none';
    ref.row?.classList.remove('has-error');
  });
}
