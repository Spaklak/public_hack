export const $ = (sel, root) => (root || document).querySelector(sel);
export const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));

export const el = (tag, attrs, children) => {
  const e = document.createElement(tag);
  if (attrs) {
    for (const k in attrs) {
      if (k === 'class') e.className = attrs[k];
      else if (k === 'style') e.style.cssText = attrs[k];
      else if (k === 'html') e.innerHTML = attrs[k];
      else if (k.startsWith('on') && typeof attrs[k] === 'function') e.addEventListener(k.slice(2), attrs[k]);
      else e.setAttribute(k, attrs[k]);
    }
  }
  if (children) {
    (Array.isArray(children) ? children : [children]).forEach(c => {
      if (c == null) return;
      if (typeof c === 'string' || typeof c === 'number') e.appendChild(document.createTextNode(c));
      else e.appendChild(c);
    });
  }
  return e;
};

export const fmtPct = (v) => (Number.isFinite(v) ? (v * 100).toFixed(1) + '%' : '—');
export const fmtNum = (v, d) => (Number.isFinite(v) ? Number(v).toFixed(d == null ? 4 : d) : '—');
export const fmtInt = (v) => (Number.isFinite(v) ? String(Math.round(v)) : '—');
export const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

export function fmtSize(bytes) {
  if (!bytes) return '—';
  const kb = bytes / 1024;
  if (kb < 1024) return kb.toFixed(0) + ' KB';
  return (kb / 1024).toFixed(1) + ' MB';
}

export function humanizeTitle(filename) {
  let base = (filename || '').replace(/\.[^.]+$/, '');
  base = base.replace(/[_\-]+/g, ' ');
  base = base.replace(/\s+\(\d+\)\s*$/, '');
  base = base.trim();
  return base.charAt(0).toUpperCase() + base.slice(1);
}

export function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({ '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;' })[c]);
}

export function translateTaskType(t) {
  if (t === 'classification') return 'классификация';
  if (t === 'regression') return 'регрессия';
  if (t === 'none') return 'без метки';
  return t || '—';
}
