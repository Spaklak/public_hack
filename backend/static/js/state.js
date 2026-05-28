export const STORAGE_KEY_RAIL = 'dataforge.rail.collapsed';
export const STORAGE_KEY_VID = 'dataforge.last_vid';

export const state = {
  versionId: null,
  fileName: null,
  fileSize: 0,
  u1: null,
  eda: null,
  parentVersionId: null,
  // Per-column overrides для apply_encoding (col → strategy).
  // Сбрасывается при загрузке новой версии (actions.js: runAction).
  u7Overrides: {},
};
