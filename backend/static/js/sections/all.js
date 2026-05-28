import { renderU1 } from './u1.js';
import { renderU2 } from './u2.js';
import { renderU3 } from './u3.js';
import { renderU4 } from './u4.js';
import { renderU5 } from './u5.js';
import { renderU6 } from './u6.js';
import { renderU7 } from './u7.js';
import { renderU8 } from './u8.js';
import { renderShadow } from './shadow.js';
import { renderBalance } from './balance.js';
import { renderMI } from './mi.js';
import { renderAnomaly } from './anomaly.js';
import { renderReadiness } from './readiness.js';
import { mountHintIcons } from '../hints.js';

// Bug 1 fix: each render is wrapped in try/catch so an exception in one section
// doesn't break the rest (notably U7, which used to fall off when an earlier
// renderer threw). U7 is also called unconditionally — defensive guard inside.
function safeRender(name, fn) {
  try { fn(); } catch (e) { console.error(`render ${name} failed:`, e); }
}

export function renderAll(ed) {
  const m = ed.metrics || {};
  safeRender('U1',        () => m.U1 && renderU1(m.U1));
  safeRender('U2',        () => m.U2 && renderU2(m.U2, m.U1));
  safeRender('U3',        () => m.U3 && renderU3(m.U3, m.U1));
  safeRender('U4',        () => m.U4 && renderU4(m.U4, m.U1));
  safeRender('U5',        () => m.U5 && renderU5(m.U5));
  safeRender('U6',        () => m.U6 && renderU6(m.U6, m.U1, m['B.mutual_info']));
  safeRender('Balance',   () => m['B.balance'] && renderBalance(m['B.balance']));
  safeRender('MI',        () => m['B.mutual_info'] && renderMI(m['B.mutual_info']));
  safeRender('Anomaly',   () => m['B.anomaly'] && renderAnomaly(m['B.anomaly']));
  safeRender('U7',        () => renderU7(m['U7']));      // unconditional, defensive
  safeRender('U8',        () => renderU8(m['U8']));      // unconditional, defensive
  safeRender('Shadow',    () => renderShadow(m['B.shadow']));
  safeRender('Readiness', () => renderReadiness(m));
  mountHintIcons();
}
