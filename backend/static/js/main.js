// Entry point. Side-effect imports wire up DOM listeners; boot() restores last session.
import { $ } from './utils.js';
import { API } from './api.js';
import { state, STORAGE_KEY_VID } from './state.js';

import './toast.js';      // global [data-coming-soon] handler
import './hints.js';      // popover system + mountHintIcons on initial load
import './rail.js';       // AI panel toggle + ⌘/ shortcut
import { renderUpload, showMain } from './upload.js';
import './analyze.js';    // wires shadow button
import './actions.js';    // wires [data-action] dispatcher
import './ai-card.js';    // wires AI card buttons + cached preload
import './history.js';    // wires #btn-history → openHistoryModal
import './agent.js';      // floating pandas-agent panel
import './roadmap.js';    // wires #btn-roadmap → openRoadmap (LLM-generated plan)
import './export.js';     // wires #btn-export → download current version

import { renderAll } from './sections/all.js';

(async function boot() {
  const lastVid = localStorage.getItem(STORAGE_KEY_VID);
  if (!lastVid) return;
  try {
    const resp = await fetch(API + '/datasets/' + lastVid + '/eda');
    if (!resp.ok) return;
    const ed = await resp.json();
    state.versionId = lastVid;
    state.eda = ed;
    if (ed.metrics && ed.metrics.U1) {
      const u1 = ed.metrics.U1;
      state.u1 = u1;
      state.fileName = (u1.file && u1.file.name) || 'dataset';
      state.fileSize = (u1.file && u1.file.size_bytes) || 0;
      showMain();
      renderUpload({
        version_id: lastVid,
        u1: u1,
        detected_mode: u1.detected_mode,
        detected_label: u1.label_column,
      });
      const elapsed = $('#hero-elapsed'); if (elapsed) elapsed.textContent = 'восстановлено';
      const elapsedDelta = $('#hero-elapsed-delta'); if (elapsedDelta) elapsedDelta.textContent = 'из прошлой сессии';
      renderAll(ed);
    }
  } catch (e) {
    // ignore — start fresh
  }
})();
