// Local, pure-JS LightGBM inference -- no Python process, no network hop.
// Each model was exported from its trained .joblib via m2cgen (a direct
// if/else transliteration of the tree logic, not a semantic re-encoding
// like ONNX's TreeEnsemble op) and verified bit-for-bit identical to the
// original Python predictions across 200 real reference rows per model,
// including NaN/missing-value routing -- see web/generate_js_models.py and
// backend/src/models/__fixtures__/verify.mjs. Re-run both after any model
// retrain (Script 23) to regenerate these files and re-confirm parity
// before trusting a new set.
import { fileURLToPath } from 'url';
import path from 'path';
import fs from 'fs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

const featureColumns = JSON.parse(fs.readFileSync(path.join(__dirname, 'feature_columns.json'), 'utf-8'));

// 'level' (default) models output log1p(price at t+h). 'delta' models output the
// log CHANGE from the origin-week log price, so the origin log_price is added
// back before expm1. Written by Script 23, copied here by generate_js_models.py.
// A missing file means every model is 'level' (pre-2026-12-03 behaviour).
const targetModesPath = path.join(__dirname, 'target_modes.json');
const targetModes = fs.existsSync(targetModesPath)
  ? JSON.parse(fs.readFileSync(targetModesPath, 'utf-8'))
  : {};

const modelCache = new Map();

async function loadModel(key) {
  if (modelCache.has(key)) return modelCache.get(key);
  const modPath = path.join(__dirname, `${key}.js`);
  if (!fs.existsSync(modPath)) return null;
  const mod = await import(`file://${modPath.replace(/\\/g, '/')}`);
  const fn = mod[`predict_${key}`];
  modelCache.set(key, fn);
  return fn;
}

function toNumeric(v) {
  // FIXED 2026-09-13 (train/serve skew, same class of bug as Script 24's
  // dashboard predict()): every training row had fillna(0) applied before
  // LightGBM ever fit, so the model was never trained to see a real NaN
  // for "no value" -- it was trained to see 0. reference_rows.csv
  // genuinely carries NaN in feature columns (price/arrival lags, rolling
  // stats, wage_agri_men/women) for markets with insufficient history --
  // confirmed live, not theoretical: every one of 1,737 rows in
  // web/data/production_models/reference_rows.csv has at least one NaN
  // feature. Returning NaN here fed that straight into the m2cgen tree
  // code's native NaN-routing, which was never exercised at training
  // time and has no relationship to what the model actually learned.
  if (v === null || v === undefined || v === '') return 0;
  const n = Number(v);
  return Number.isFinite(n) ? n : 0;
}

function buildInput(cols, features) {
  return cols.map((c) => toNumeric(features[c]));
}

async function predictOne(crop, horizon, features) {
  const key = `${crop}_${horizon}w`;
  const predict = await loadModel(key);
  if (!predict) throw new Error(`No model loaded for ${key}`);
  const cols = featureColumns[key];
  if (!cols) throw new Error(`No feature columns for ${key}`);
  const input = buildInput(cols, features);
  let logPred = predict(input);
  if (targetModes[key] === 'delta') {
    // A change model needs the origin-week price. Markets with no recent price
    // (reference_rows sufficient_history=False) have none: give no forecast
    // (NaN) rather than a number built on a made-up origin of 0.
    const origin = features.log_price === null || features.log_price === undefined || features.log_price === ''
      ? NaN : Number(features.log_price);
    if (!Number.isFinite(origin)) return NaN;
    logPred += origin;
  }
  return Math.expm1(logPred);
}

/**
 * items: [{ id, crop, horizon, features }]
 * returns: { [id]: price }
 */
export async function predictBatch(items) {
  const out = {};
  for (const item of items) {
    out[item.id] = await predictOne(item.crop, item.horizon, item.features);
  }
  return out;
}

export async function inferenceHealth() {
  // Warm-load every model once so a health check also verifies every file
  // is present and parses -- cheap after the first call (cached).
  try {
    const keys = Object.keys(featureColumns);
    let loaded = 0;
    for (const key of keys) {
      const fn = await loadModel(key);
      if (fn) loaded += 1;
    }
    return { ok: loaded === keys.length, status: 'ok', models_loaded: loaded };
  } catch (err) {
    return { ok: false, status: String(err.message || err) };
  }
}
