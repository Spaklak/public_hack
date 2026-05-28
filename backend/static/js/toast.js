import { $, el } from './utils.js';

export function toast(label, detail) {
  const host = $('#toast-host');
  if (!host) return;
  const t = el('div', { class: 'toast' }, [
    el('div', { class: 'label' }, label),
    el('div', { class: 'detail' }, detail),
  ]);
  host.appendChild(t);
  setTimeout(() => {
    t.style.transition = 'opacity 240ms';
    t.style.opacity = '0';
    setTimeout(() => t.remove(), 250);
  }, 3500);
}

// Global handler for [data-coming-soon] elements — pops a toast on click.
document.addEventListener('click', (e) => {
  const target = e.target.closest('[data-coming-soon]');
  if (!target) return;
  e.preventDefault();
  toast('появится позже', target.getAttribute('data-coming-soon'));
});
