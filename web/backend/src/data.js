import fs from 'fs';
import path from 'path';
import { parse } from 'csv-parse/sync';
import { MODEL_DIR, DOW_PATTERN_FILE, DIRECTIONAL_ACCURACY_FILE, MODEL_COMPARISON_FILE, HORIZON_RELIABILITY_FILE, MARKET_ACCURACY_FILE, SHAP_LAYER_FILE, SHAP_FEATURES_FILE } from './config.js';

function readJSON(file) {
  const p = path.join(MODEL_DIR, file);
  return fs.existsSync(p) ? JSON.parse(fs.readFileSync(p, 'utf-8')) : {};
}

function readCSV(fullPath) {
  const raw = fs.readFileSync(fullPath, 'utf-8');
  return parse(raw, { columns: true, skip_empty_lines: true });
}

// Numeric/boolean coercion — csv-parse gives everything as strings.
const NUMERIC_HINT = /^-?\d+(\.\d+)?(e-?\d+)?$/i;
function coerceRow(row) {
  const out = {};
  for (const [k, v] of Object.entries(row)) {
    if (v === '' || v === undefined) { out[k] = null; continue; }
    if (v === 'True') { out[k] = true; continue; }
    if (v === 'False') { out[k] = false; continue; }
    if (NUMERIC_HINT.test(v)) { out[k] = Number(v); continue; }
    out[k] = v;
  }
  return out;
}

// The source portal renamed Kerala to Keralam in 2026; the two labels are one state (scripts/section2_common.py does the same for the analysis).
// Display label only: model inputs are numeric and unaffected.
const canonicalState = (s) => (s === 'Keralam' ? 'Kerala' : s);

export function loadAll() {
  if (!fs.existsSync(MODEL_DIR)) {
    throw new Error(`Production models not found at ${MODEL_DIR}. Run scripts/23_Train_Production_Models.py first.`);
  }

  const featureColumns = readJSON('feature_columns.json');
  const featureRanges = readJSON('feature_ranges.json');
  const uncertainty = readJSON('model_uncertainty.json');
  const staleness = readJSON('macro_climate_staleness.json');

  const referenceRaw = readCSV(path.join(MODEL_DIR, 'reference_rows.csv'));
  const reference = referenceRaw.map(coerceRow).map((r) => ({ ...r, state: canonicalState(r.state) }));

  const historyRaw = readCSV(path.join(MODEL_DIR, 'price_history.csv'));
  const history = historyRaw.map(coerceRow);

  let dailyNoise = {};
  if (fs.existsSync(DOW_PATTERN_FILE)) {
    const dowRaw = readCSV(DOW_PATTERN_FILE).map(coerceRow);
    const sums = {}, counts = {};
    for (const r of dowRaw) {
      if (r.crop == null || r.factor_std == null) continue;
      sums[r.crop] = (sums[r.crop] || 0) + r.factor_std;
      counts[r.crop] = (counts[r.crop] || 0) + 1;
    }
    for (const crop of Object.keys(sums)) dailyNoise[crop] = sums[crop] / counts[crop];
  }

  // Backtest skill of M1 (price + arrivals) and M6 (full layers) vs a no-change guess, from Model_Output/table_horizon_skill.csv.
  let modelComparison = [];
  if (fs.existsSync(MODEL_COMPARISON_FILE)) {
    modelComparison = readCSV(MODEL_COMPARISON_FILE).map(coerceRow);
  }

  // Backtest skill vs no-change of the model now in production, per crop x horizon (Model_Output/_selection_test_2026-12-04/).
  let horizonReliability = [];
  if (fs.existsSync(HORIZON_RELIABILITY_FILE)) {
    horizonReliability = readCSV(HORIZON_RELIABILITY_FILE).map(coerceRow);
  }

  let directionalAccuracy = [];
  if (fs.existsSync(DIRECTIONAL_ACCURACY_FILE)) {
    directionalAccuracy = readCSV(DIRECTIONAL_ACCURACY_FILE).map(coerceRow);
  }

  // Script 47's hierarchical per-market/state WAPE (M6 variant, from real
  // backtest predictions -- distinct from model_uncertainty.json's
  // crop+horizon-wide figure, which is the same for every market by
  // construction since one shared model serves all markets for a given
  // crop/horizon). Two shrinkage tiers: market shrinks toward its own
  // state's (already-shrunk) estimate, state shrinks toward the crop-wide
  // mean -- see scripts/47_Market_Level_Accuracy.py for the formula.
  // WAPE, not MAPE, since 2026-09-02 (see that script's docstring and
  // scripts/50_MAPE_vs_WAPE_Comparison.py for why). Indexed for O(1)
  // lookup per /simulate request.
  const marketAccuracy = new Map();
  if (fs.existsSync(MARKET_ACCURACY_FILE)) {
    const rows = readCSV(MARKET_ACCURACY_FILE).map(coerceRow);
    for (const r of rows) {
      marketAccuracy.set(`${r.crop}_${r.market_id}_${r.horizon_weeks}`, {
        state: canonicalState(r.state),
        marketWapeRaw: r.market_wape_raw,
        marketN: r.market_n,
        marketWapeShrunk: r.market_wape_shrunk,
        stateWapeRaw: r.state_wape_raw,
        stateN: r.state_n,
        stateWapeShrunk: r.state_wape_shrunk,
        cropWapeRaw: r.crop_wape_raw,
      });
    }
  }

  // Script 25's SHAP feature-importance analysis -- crop+horizon level ONLY
  // (computed on a training-time sample per crop, not per state/market; the
  // shared model itself doesn't vary by market, so a genuine per-market SHAP
  // breakdown would need a whole new analysis, not just a different slice of
  // this file). Two tables: layer-level composition (Price/Macro/Climate/...)
  // and the top individual features within each (crop, horizon).
  let shapLayers = [];
  if (fs.existsSync(SHAP_LAYER_FILE)) {
    shapLayers = readCSV(SHAP_LAYER_FILE).map(coerceRow);
  }
  let shapFeatures = [];
  if (fs.existsSync(SHAP_FEATURES_FILE)) {
    shapFeatures = readCSV(SHAP_FEATURES_FILE).map(coerceRow);
  }

  console.log(
    `[data] Loaded ${reference.length} reference rows, ${history.length} history rows, ` +
    `${Object.keys(featureColumns).length} feature-column specs, ${directionalAccuracy.length} directional-accuracy rows, ` +
    `${marketAccuracy.size} market-accuracy cells, ${shapLayers.length} SHAP layer rows, ${shapFeatures.length} SHAP feature rows.`
  );

  return { featureColumns, featureRanges, uncertainty, staleness, reference, history, dailyNoise, directionalAccuracy, modelComparison, horizonReliability, marketAccuracy, shapLayers, shapFeatures };
}
