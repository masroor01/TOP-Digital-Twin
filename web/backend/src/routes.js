import express from 'express';
import fs from 'fs';
import { fileURLToPath } from 'url';
import { predictBatch, inferenceHealth } from './inference.js';
import { pchip } from './pchip.js';
import {
  CROPS, HORIZONS, FEATURE_INFO, POLICY_FIELDS, CLIMATE_FIELDS, MACRO_FIELDS, INFRA_FIELDS,
  SEASON_LABEL, SEASON_COLOR, seasonFor,
} from './config.js';

const WEEK_MS = 7 * 24 * 3600 * 1000;
const DAY_MS = 24 * 3600 * 1000;

// The real, exposed scenario controls in the sidebar top out at ~45 fields
// (5 policy + 17 climate/satellite + 18 macro + 5 infrastructure, at most --
// raised from ~11 on 2026-09-21 when every M6 layer column got its own
// control, mirroring the Streamlit dashboard's same expansion, commit
// 0b759e5). Anything past a generous multiple of that in a single request's
// `overrides` object isn't a real user interaction -- it's either a bug or
// an attempt to force the server into computing thousands of isolated-effect
// predictions in one synchronous request (confirmed exploitable: 500 garbage
// keys measured at ~1.1s live; linear scaling means a 2MB body full of short
// keys could block the single-threaded Node process for minutes). Reject
// rather than silently truncate, so a real bug upstream doesn't get masked.
const MAX_OVERRIDE_KEYS = 60;

// Checks the shape of the scenario inputs as well as their number.
function overridesError(overrides, allowed) {
  if (overrides === null || typeof overrides !== 'object' || Array.isArray(overrides)) return 'overrides must be an object';
  const entries = Object.entries(overrides);
  if (entries.length > MAX_OVERRIDE_KEYS) return `too many override fields (max ${MAX_OVERRIDE_KEYS})`;
  if (entries.some(([k]) => !allowed.has(k))) return 'unknown override field';
  if (entries.some(([, v]) => !Number.isFinite(v))) return 'override values must be numbers';
  return null;
}

// Export-policy inputs are NOT applied to any forecast: their price effect is not identified (one escalating episode;
// Scripts 66-68 and 83), and the page shows historical analogues instead. Models retrained from 4 Dec 2026 do split on
// these columns, so they are held at zero here, for a user's switch AND for a restriction already in force in the latest
// data (which would otherwise move the baseline: up to about 27% down on the 26-week onion forecast under a ban).
const NOT_APPLIED = ['export_banned', 'mep_usd_per_tonne', 'export_duty_pct'];
const HELD_AT_ZERO = Object.fromEntries(NOT_APPLIED.map((k) => [k, 0]));

// FIXED 2026-09-02 (audit finding): /multi-history's marketIds query param
// had no cap, unlike every other list-type input in this file -- a
// comma-separated list of thousands of ids would filter store.history that
// many times over in one synchronous request. Same defensive-cap pattern
// as MAX_OVERRIDE_KEYS above.
const MAX_MARKET_IDS = 40;

// Rolling features the models train on (scripts/23_Train_Production_Models.py roll_specs): sums for heat days and rain,
// means for NDVI/LST, each built from the PREVIOUS weeks (current week excluded). The sidebar only exposes the raw
// weekly series, so overriding a raw value never reached these derived columns and the weather what-ifs were damped or
// inert (2026-10-28). A weather override is therefore treated as a sustained shift: the rolling sum moves by
// window x (new - baseline), the rolling mean by (new - baseline). An explicit override of a derived column wins.
const ROLLING_DERIVED = {
  era5_heat_35: [['era5_heat_35_roll4', 4, true], ['era5_heat_35_roll8', 8, true]],
  chirps_rain_mm: [['chirps_rain_mm_roll4', 4, true], ['chirps_rain_mm_roll8', 8, true]],
  s2_ndvi: [['s2_ndvi_roll4', 4, false]],
  s2_ndvi_anom: [['s2_ndvi_anom_roll4', 4, false]],
  modis_lst_mean: [['modis_lst_mean_roll4', 4, false]],
};
function buildScenario(baseRow, overrides) {
  const scenario = { ...baseRow, ...overrides, ...HELD_AT_ZERO };
  for (const [raw, derived] of Object.entries(ROLLING_DERIVED)) {
    const nv = Number(overrides[raw]), bv = Number(baseRow[raw]);
    if (overrides[raw] === undefined || !Number.isFinite(nv) || !Number.isFinite(bv) || nv === bv) continue;
    for (const [col, win, isSum] of derived) {
      if (overrides[col] !== undefined || !Number.isFinite(Number(baseRow[col]))) continue;
      const shifted = Number(baseRow[col]) + (isSum ? win : 1) * (nv - bv);
      scenario[col] = isSum ? Math.max(0, shifted) : shifted;
    }
  }
  return scenario;
}

// Plain statement of what was moved and what the model did, so the sentence never contradicts the direction of the move.
// The stored mechanism text describes the general channel; its "{dir}" slot used to be filled with the direction of the
// price effect, which read as the opposite of the move when a field was lowered (2026-12-22).
function describeMove(template, before, after, effect, rng) {
  const b = Number(before); const a = Number(after);
  const num = (x) => String(parseFloat(Number(x).toPrecision(4)));
  let lead = '';
  if (Number.isFinite(b) && Number.isFinite(a) && a !== b) {
    lead = `Moved ${a > b ? 'up' : 'down'} (${num(b)} to ${num(a)}): the model's forecast goes ${effect > 0 ? 'higher' : 'lower'} by Rs ${Math.abs(Math.round(effect)).toLocaleString('en-IN')}/quintal. `;
    if (rng && rng.max > rng.min && Math.abs(a - b) > 0.25 * (rng.max - rng.min)) {
      lead += 'This is a large move, so read it as a stress test: part of the response may reflect the period this value is typical of, not only the channel below. ';
    }
  }
  return lead + 'General channel: ' + template.replace('{dir}', 'up or down');
}

export function buildRouter(store) {
  const router = express.Router();
  const allowedOverrides = new Set([
    ...POLICY_FIELDS, ...CLIMATE_FIELDS, ...MACRO_FIELDS, ...INFRA_FIELDS, ...Object.values(store.featureColumns).flat(),
  ]);

  // ── Metadata ────────────────────────────────────────────────────────────
  router.get('/meta', (req, res) => {
    res.json({
      crops: CROPS,
      horizons: HORIZONS,
      featureInfo: FEATURE_INFO,
      featureRanges: store.featureRanges,
      staleness: store.staleness,
      policyFields: POLICY_FIELDS,
      climateFields: CLIMATE_FIELDS,
      macroFields: MACRO_FIELDS,
      infraFields: INFRA_FIELDS,
      seasonLabel: SEASON_LABEL,
      seasonColor: SEASON_COLOR,
      marketCounts: countByCrop(store.reference),
    });
  });

  router.get('/health', async (req, res) => {
    res.json({ ok: true, inference: await inferenceHealth() });
  });

  // Script 46's per-market directional (up/down) accuracy test -- static
  // validation results, not computed live. See Model_Output/MANIFEST.md.
  router.get('/horizon-reliability', (req, res) => {
    res.json({ rows: store.horizonReliability });
  });

  router.get('/model-comparison', (req, res) => {
    res.json({ rows: store.modelComparison });
  });

  router.get('/directional-accuracy', (req, res) => {
    res.json({ rows: store.directionalAccuracy });
  });

  // Script 25's SHAP feature-importance analysis -- static, crop+horizon
  // level (the shared model doesn't vary by market/state, so there is no
  // per-market SHAP to serve here; see the tab's own disclosure copy).
  router.get('/shap', (req, res) => {
    res.json({ layers: store.shapLayers, features: store.shapFeatures });
  });

  // ── Market selection ────────────────────────────────────────────────────
  router.get('/states', (req, res) => {
    const { crop } = req.query;
    if (!CROPS.includes(crop)) return res.status(400).json({ error: 'invalid crop' });
    const states = [...new Set(
      store.reference.filter((r) => r.crop === crop && r.state).map((r) => r.state)
    )].sort();
    res.json(states);
  });

  router.get('/markets', (req, res) => {
    const { crop, state } = req.query;
    if (!CROPS.includes(crop)) return res.status(400).json({ error: 'invalid crop' });
    const rows = store.reference.filter((r) => r.crop === crop && (!state || r.state === state));
    const markets = rows
      .map((r) => ({ marketId: r.market_id, market: r.market, state: r.state }))
      .sort((a, b) => a.market.localeCompare(b.market));
    res.json(markets);
  });

  router.get('/reference', (req, res) => {
    const row = findBaseRow(store.reference, req.query.crop, req.query.marketId);
    if (!row) return res.status(404).json({ error: 'no baseline row for this crop/market' });
    res.json(row);
  });

  router.get('/history', (req, res) => {
    const { crop, marketId } = req.query;
    const mid = Number(marketId);
    const rows = store.history
      .filter((r) => r.crop === crop && r.market_id === mid)
      .sort((a, b) => new Date(a.week_start) - new Date(b.week_start))
      .map((r) => ({ weekStart: r.week_start, price: r.modal_price_weighted }));
    res.json(rows);
  });

  router.get('/benchmarks', (req, res) => {
    const { crop } = req.query;
    const rows = store.reference.filter((r) => r.crop === crop);
    const TOP_N = 15;
    const priceTop = rows
      .filter((r) => r.last_observed_price != null)
      .sort((a, b) => b.last_observed_price - a.last_observed_price)
      .slice(0, TOP_N)
      .map((r) => ({ marketId: r.market_id, market: r.market, state: r.state, value: r.last_observed_price }))
      .reverse();
    const arrTop = rows
      .filter((r) => r.log_arr != null)
      .map((r) => ({ ...r, arrivalsTonnes: Math.expm1(r.log_arr) }))
      .sort((a, b) => b.arrivalsTonnes - a.arrivalsTonnes)
      .slice(0, TOP_N)
      .map((r) => ({ marketId: r.market_id, market: r.market, state: r.state, value: r.arrivalsTonnes }))
      .reverse();
    res.json({ priceTop: disambiguate(priceTop), arrTop: disambiguate(arrTop) });
  });

  router.get('/multi-history', (req, res) => {
    const { crop, marketIds } = req.query;
    const ids = new Set(String(marketIds || '').split(',').filter(Boolean).map(Number));
    if (ids.size > MAX_MARKET_IDS) {
      return res.status(400).json({ error: `too many marketIds (max ${MAX_MARKET_IDS})` });
    }
    const nameById = new Map();
    for (const r of store.reference) {
      if (r.crop === crop) nameById.set(r.market_id, { market: r.market, state: r.state });
    }
    const series = [...ids].map((mid) => {
      const rows = store.history
        .filter((r) => r.crop === crop && r.market_id === mid)
        .sort((a, b) => new Date(a.week_start) - new Date(b.week_start));
      const meta = nameById.get(mid) || { market: '?', state: '?' };
      return {
        marketId: mid,
        market: meta.market,
        state: meta.state,
        points: rows.map((r) => ({ weekStart: r.week_start, price: r.modal_price_weighted })),
      };
    });
    res.json(series);
  });

  // Descriptive price history around real export-policy actions (scripts/83_Policy_Analogues.py); not a model output.
  const ANALOGUES_FILE = fileURLToPath(new URL('../../data/policy_analogues.json', import.meta.url));
  router.get('/policy-analogues', (req, res) => {
    try {
      res.json(JSON.parse(fs.readFileSync(ANALOGUES_FILE, 'utf-8')));
    } catch (e) {
      res.status(404).json({ error: 'policy analogues not available' });
    }
  });

  // Price-regime outcomes (scripts/88_Regime_Outcomes_and_Bands.py): what happened after similar past situations, and the outcome band.
  const REGIME_FILE = fileURLToPath(new URL('../../data/regime_outcomes.json', import.meta.url));
  let REGIME = null;
  try { REGIME = JSON.parse(fs.readFileSync(REGIME_FILE, 'utf-8')); } catch (e) { REGIME = null; }

  // level of the market's price at the origin = price / median of the previous 52 weeks (same definition as Script 88; needs at least 26 weeks)
  function marketLevel(crop, marketId, asOf, price) {
    const prev = store.history
      .filter((r) => r.crop === crop && r.market_id === marketId && new Date(r.week_start) < asOf && r.modal_price_weighted != null)
      .sort((a, b) => new Date(a.week_start) - new Date(b.week_start))
      .slice(-52)
      .map((r) => r.modal_price_weighted)
      .sort((a, b) => a - b);
    if (prev.length < 26 || !(price > 0)) return null;
    const mid = prev.length >> 1;
    const med = prev.length % 2 ? prev[mid] : (prev[mid - 1] + prev[mid]) / 2;
    return { level: price / med, med52: med };
  }
  function regimeRecord(crop, h, level) {
    const list = REGIME?.crops?.[crop]?.[String(h)];
    if (!list || level == null) return null;
    return list.find((r) => level >= r.levelLow && (r.levelHigh == null || level < r.levelHigh)) || null;
  }

  // ── Core simulation ─────────────────────────────────────────────────────
  router.post('/simulate', async (req, res) => {
    try {
      const { crop, marketId, horizon, overrides = {} } = req.body || {};
      if (!CROPS.includes(crop)) return res.status(400).json({ error: 'invalid crop' });
      if (!HORIZONS.includes(horizon)) return res.status(400).json({ error: 'invalid horizon' });
      const badOverrides = overridesError(overrides, allowedOverrides);
      if (badOverrides) return res.status(400).json({ error: badOverrides });

      const baseRow = findBaseRow(store.reference, crop, marketId);
      if (!baseRow) return res.status(404).json({ error: 'no baseline row for this crop/market' });

      const scenario = buildScenario(baseRow, overrides);
      const baseline = buildScenario(baseRow, {}); // every forecast goes through buildScenario, so none sees export policy
      // No recent price for this market means no forecast at all (see models/index.js).
      const noForecast = baseRow.log_price == null;
      const diffCols = Object.keys(overrides).filter((c) => !valuesEqual(overrides[c], baseRow[c]));

      const asOf = new Date(baseRow.week_start);

      // Build every predict() call this simulation needs, batched in one
      // round-trip to the inference service.
      const items = [];
      for (const h of HORIZONS) {
        items.push({ id: `base_${h}`, crop, horizon: h, features: baseline });
        items.push({ id: `scenario_${h}`, crop, horizon: h, features: scenario });
      }
      for (const col of diffCols) {
        items.push({ id: `isolated_${col}`, crop, horizon, features: buildScenario(baseRow, { [col]: overrides[col] }) });
      }
      const preds = await predictBatch(items);

      // Ticker: 4-horizon baseline forecasts
      const recentHist = store.history
        .filter((r) => r.crop === crop && r.market_id === baseRow.market_id && new Date(r.week_start) <= asOf)
        .sort((a, b) => new Date(a.week_start) - new Date(b.week_start))
        .slice(-12)
        .map((r) => r.modal_price_weighted)
        .filter((v) => v != null);

      const originPrice = baseRow.log_price != null ? Math.expm1(baseRow.log_price) : null;
      const lv = marketLevel(crop, baseRow.market_id, asOf, originPrice);
      const outcomeRange = (h, price) => {
        const rec = regimeRecord(crop, h, lv?.level);
        if (!rec) return null;
        return { lo: price * Math.exp(rec.residLog.q10), hi: price * Math.exp(rec.residLog.q90) };
      };
      const ticker = HORIZONS.map((h) => {
        const fdate = new Date(asOf.getTime() + h * WEEK_MS);
        const price = preds[`base_${h}`];
        const err = store.uncertainty[`${crop}_${h}w`] || {};
        return {
          horizon: h,
          date: fdate.toISOString().slice(0, 10),
          price,
          rmse: err.rmse ?? null,
          wape: err.wape ?? null,
          season: seasonFor(crop, fdate),
          spark: recentHist.length && Number.isFinite(price) ? [...recentHist, price] : null,
          outcomeRange: outcomeRange(h, price),
        };
      });

      const baselinePred = preds[`base_${horizon}`];
      const scenarioPred = preds[`scenario_${horizon}`];
      const delta = scenarioPred - baselinePred;
      const deltaPct = noForecast ? null : baselinePred ? (100 * delta) / baselinePred : 0;
      const err = store.uncertainty[`${crop}_${horizon}w`] || {};
      // This market's OWN backtested accuracy (Script 47), distinct from the
      // crop+horizon-wide figure above -- see the KPI's help text for why
      // they can differ. Every market gets a number now (no hidden cells) --
      // thin-history markets get a shrinkage-blended figure (pulled toward
      // their state's own estimate) instead of a noisy raw one or nothing.
      // WAPE, not MAPE, since 2026-09-02 -- see Script 47's docstring.
      const marketErr = store.marketAccuracy.get(`${crop}_${baseRow.market_id}_${horizon}`);
      const marketWape = marketErr ? marketErr.marketWapeShrunk : null;
      const marketWapeN = marketErr ? marketErr.marketN : null;
      const marketWapeRaw = marketErr ? marketErr.marketWapeRaw : null;
      const stateWape = marketErr ? marketErr.stateWapeShrunk : null;
      const stateWapeN = marketErr ? marketErr.stateN : null;

      const isolatedEffects = (noForecast ? [] : diffCols)
        .map((col) => {
          const effect = preds[`isolated_${col}`] - baselinePred;
          const direction = effect > 0 ? 'higher' : 'lower';
          // A tree ensemble only responds when a value crosses one of its split points. A zero effect therefore
          // means "the model does not separate these two values", NOT "the lever has no real-world effect".
          // Say so, and say whether the new value is beyond what the model was trained on (2026-11-10).
          const noResponse = Math.abs(effect) < 1e-9;
          const rng = store.featureRanges?.[col];
          const nv = Number(scenario[col]);
          const outsideObserved = !!(rng && Number.isFinite(nv) && (nv < rng.min || nv > rng.max));
          const mechanism = NOT_APPLIED.includes(col)
            ? 'Not applied to the forecast: the price effect of onion export policy could not be identified. See the historical analogues.'
            : noResponse
            ? 'No model response at this horizon: the forecast does not change for this move. '
              + (outsideObserved
                ? 'The new value lies outside the range the model was trained on, so it cannot respond. '
                : 'The new value falls in the same decision region of the model as the baseline value. ')
              + 'This is not evidence that the lever has no real-world effect, only that the model has not learned one here.'
            : (FEATURE_INFO[col]?.mechanism ? describeMove(FEATURE_INFO[col].mechanism, baseRow[col], scenario[col], effect, rng) : null);
          return {
            field: col,
            label: FEATURE_INFO[col]?.label || col,
            before: baseRow[col],
            after: NOT_APPLIED.includes(col) ? overrides[col] : scenario[col],
            effect,
            noResponse,
            outsideObserved,
            mechanism,
          };
        })
        .sort((a, b) => Math.abs(b.effect) - Math.abs(a.effect));
      const sumIsolated = isolatedEffects.reduce((s, e) => s + e.effect, 0);
      const interactionGap = delta - sumIsolated;

      // Main chart series: full historical line + baseline/scenario forecast
      // curves across all 4 horizons + RMSE uncertainty band.
      const mktHistory = store.history
        .filter((r) => r.crop === crop && r.market_id === baseRow.market_id)
        .sort((a, b) => new Date(a.week_start) - new Date(b.week_start));
      const lastActual = mktHistory.length ? mktHistory[mktHistory.length - 1] : null;
      const lastActualDate = lastActual ? new Date(lastActual.week_start) : asOf;
      const lastActualPrice = lastActual ? lastActual.modal_price_weighted : baselinePred;

      const fcDates = [lastActualDate, ...HORIZONS.map((h) => new Date(asOf.getTime() + h * WEEK_MS))];
      const baselineCurve = [lastActualPrice, ...HORIZONS.map((h) => preds[`base_${h}`])];
      const scenarioCurve = [lastActualPrice, ...HORIZONS.map((h) => preds[`scenario_${h}`])];
      const useOutcomeBand = HORIZONS.every((h) => outcomeRange(h, preds[`base_${h}`]) != null);
      const bandUpper = [lastActualPrice, ...HORIZONS.map((h) => useOutcomeBand ? outcomeRange(h, preds[`base_${h}`]).hi : preds[`base_${h}`] + (store.uncertainty[`${crop}_${h}w`]?.rmse || 0))];
      const bandLower = [lastActualPrice, ...HORIZONS.map((h) => useOutcomeBand ? outcomeRange(h, preds[`base_${h}`]).lo : preds[`base_${h}`] - (store.uncertainty[`${crop}_${h}w`]?.rmse || 0))];
      // regime notice: how unusual the price level is and what followed similar past situations, per horizon
      const regime = lv ? {
        level: lv.level, med52: lv.med52, price: originPrice,
        byHorizon: Object.fromEntries(HORIZONS.map((h) => {
          const rec = regimeRecord(crop, h, lv.level);
          return [h, rec ? { ...rec, forecastChange: originPrice ? preds[`base_${h}`] / originPrice - 1 : null } : null];
        })),
        notable: lv.level >= 1.75 || lv.level < 0.8,
      } : null;

      const targetDate = new Date(asOf.getTime() + horizon * WEEK_MS);

      const dataWeeksStale = Math.floor((Date.now() - asOf.getTime()) / WEEK_MS);
      const dataQuality = {
        dataWeeksStale,
        noForecast,
        sufficientHistory: baseRow.sufficient_history ?? null,
        staleReference: baseRow.stale_reference ?? null,
        pctImputedLast52w: baseRow.pct_imputed_last_52w ?? null,
      };

      res.json({
        baseRow,
        asOf: asOf.toISOString().slice(0, 10),
        targetDate: targetDate.toISOString().slice(0, 10),
        dataQuality,
        ticker,
        kpis: {
          baseline: baselinePred,
          scenario: scenarioPred,
          delta,
          deltaPct,
          rmse: err.rmse ?? null,
          wape: err.wape ?? null,
          marketWape,
          marketWapeN,
          marketWapeRaw,
          stateWape,
          stateWapeN,
          lastObservedPrice: baseRow.last_observed_price ?? null,
          lastObservedDate: baseRow.last_observed_date ?? null,
        },
        isolatedEffects,
        sumIsolated,
        interactionGap,
        diffCols,
        regime,
        chart: {
          bandKind: useOutcomeBand ? 'outcome' : 'rmse',
          history: mktHistory.map((r) => ({ weekStart: r.week_start, price: r.modal_price_weighted })),
          dates: fcDates.map((d) => d.toISOString().slice(0, 10)),
          baselineCurve,
          scenarioCurve,
          bandUpper,
          bandLower,
        },
      });
    } catch (err) {
      console.error(err);
      res.status(500).json({ error: 'internal error' });
    }
  });

  // ── Daily disaggregation (PCHIP through the weekly ticker points) ──────
  router.post('/daily-curve', async (req, res) => {
    try {
      const { crop, marketId, overrides = {} } = req.body || {};
      const badOverrides = overridesError(overrides, allowedOverrides);
      if (badOverrides) return res.status(400).json({ error: badOverrides });
      const baseRow = findBaseRow(store.reference, crop, marketId);
      if (!baseRow) return res.status(404).json({ error: 'no baseline row' });
      if (!(crop in store.dailyNoise)) return res.json({ points: [], note: 'no daily-noise factor for this crop' });

      const scenario = buildScenario(baseRow, overrides);
      const asOf = new Date(baseRow.week_start);
      const items = HORIZONS.map((h) => ({ id: `h${h}`, crop, horizon: h, features: scenario }));
      const preds = await predictBatch(items);

      const basePrice = baseRow.log_price != null ? Math.expm1(baseRow.log_price) : null;
      const xs = [0, ...HORIZONS.map((h) => h * 7)];
      const ys = [basePrice, ...HORIZONS.map((h) => preds[`h${h}`])].map((p) => Math.log1p(p));
      if (ys.some((v) => v == null || Number.isNaN(v))) return res.json({ points: [] });

      const interp = pchip(xs, ys);
      const maxDay = HORIZONS[HORIZONS.length - 1] * 7;
      const today = new Date();
      const noise = store.dailyNoise[crop];

      const points = [];
      for (let day = 0; day <= maxDay; day++) {
        const date = new Date(asOf.getTime() + day * DAY_MS);
        if (date < (today > asOf ? today : asOf)) continue;
        const price = Math.expm1(interp(day));
        points.push({
          date: date.toISOString().slice(0, 10),
          price,
          band: price * noise,
          season: seasonFor(crop, date),
        });
      }
      res.json({ points });
    } catch (err) {
      console.error(err);
      res.status(500).json({ error: 'internal error' });
    }
  });

  return router;
}

function findBaseRow(reference, crop, marketId) {
  const mid = Number(marketId);
  return reference.find((r) => r.crop === crop && r.market_id === mid) || null;
}

function valuesEqual(a, b) {
  if (a == null && b == null) return true;
  return a === b;
}

function countByCrop(reference) {
  const counts = {};
  for (const r of reference) counts[r.crop] = (counts[r.crop] || 0) + 1;
  return counts;
}

function disambiguate(rows) {
  const counts = {};
  for (const r of rows) counts[r.market] = (counts[r.market] || 0) + 1;
  return rows.map((r) => ({ ...r, label: counts[r.market] > 1 ? `${r.market} (${r.state})` : r.market }));
}
