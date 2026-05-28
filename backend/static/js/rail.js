import { $ } from './utils.js';
import { STORAGE_KEY_RAIL } from './state.js';

const app = $('#app');
const toggleBtn = $('#rail-toggle');
const closeBtn = $('#rail-close');
const fab = $('#rail-fab');

if (app && localStorage.getItem(STORAGE_KEY_RAIL) === '1') {
  app.classList.add('rail-collapsed');
}

function setCollapsed(v) {
  if (!app) return;
  app.classList.toggle('rail-collapsed', v);
  localStorage.setItem(STORAGE_KEY_RAIL, v ? '1' : '0');
}

function toggleRail() {
  if (!app) return;
  setCollapsed(!app.classList.contains('rail-collapsed'));
}

toggleBtn && toggleBtn.addEventListener('click', toggleRail);
closeBtn && closeBtn.addEventListener('click', () => setCollapsed(true));
fab && fab.addEventListener('click', () => setCollapsed(false));

document.addEventListener('keydown', (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === '/') { e.preventDefault(); toggleRail(); }
});
