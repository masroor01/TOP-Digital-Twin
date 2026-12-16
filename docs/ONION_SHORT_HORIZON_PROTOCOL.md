# Onion short-horizon test: frozen protocol

Frozen 2026-10-10, before any model was trained or scored (Script 75). Motivation: the live track record (Script 74) showed the production onion model forecasting falls of 10-25 % a week through the Aug-Sep 2026 price spike (national median Rs 2,800 -> 4,500 per quintal). The backtest shows the same weakness (M6 skill vs persistence: -80 % at 1 wk, -17 % at 4 wk). Hypothesis: a model that predicts the price LEVEL regresses toward typical levels, so in a trending market it lags; predicting the CHANGE from the last price, or shrinking toward persistence, should help at short horizons.

## Variants (onion only; all use the production M6 feature set, Script 15's LightGBM parameters, monotone policy constraints and early stopping)
- **A, M6 level (current):** target = log price at t+h.
- **B, M6 change target:** target = log price at t+h minus log price at t; forecast = log price at t + predicted change.
- **C, A shrunk toward persistence:** forecast = log price at t + a x (A's forecast - log price at t); a chosen from {0, 0.25, 0.5, 0.75, 1} on the VALIDATION window only (lowest absolute log error), per fold and horizon.
- **P, persistence:** last price carried forward (reference).

## Design
Same five rolling-origin folds, training and validation rows chosen by target date (the corrected rule), test = following calendar year (fold 5: 2026 weeks with an observed target). Horizons 1, 4, 13, 26 weeks. One seed (Script 15's). No parameter, threshold or blend weight is chosen on a test year.

## Metrics
Per horizon and fold: WAPE in price space, skill vs persistence = (1 - WAPE_model / WAPE_persistence) x 100, mean signed error (bias), and directional accuracy vs the last price. Strata, both reported:
- **Regime at origin (known at the time):** "rising" if the national median 4-week price return at the origin week is >= +15 %, otherwise "calm".
- **Realised outcome (hindsight, diagnostic only):** target-week price >= +30 % above the origin price, versus not.

## Evidence standard (fixed)
At each horizon, B (or C) **improves on A** only if all hold: (1) skill vs persistence higher than A's in at least 4 of the 5 folds; (2) a 13-week block bootstrap over calendar weeks (2,000 resamples) puts the 90 % interval of WAPE(A) - WAPE(variant) above zero on the pooled test rows; (3) in calm-regime weeks the variant's pooled WAPE is not more than 5 % (relative) worse than A's. A variant that passes at a horizon is described as a candidate for that horizon only. Four horizons x two variants = 8 comparisons, so a general claim ("improves onion") needs passes at 3 or more horizons. Nothing is wired into production on this result alone; a pass leads to a confirmatory step on the live track record (Script 74) and the same test on tomato and potato, run as a separate pre-registered step.

## Limits stated up front
One crop; few independent spike episodes (2019-20, 2023-24, 2026); the fold-5 test window contains the 2026 spike, which is also what motivated the test, so fold 5 is not a clean surprise; one seed; market-weeks within a week are correlated (block bootstrap).

## Results (run 2026-10-10; Script 75; tables `table_onion_short_horizon_*.csv`)
Scoring fix made after the first run and before reading any result: 272 of 401,004 rows had no origin-week price (no persistence or change forecast possible) and produced NaN bootstrap intervals; they are now dropped for all variants (same sample). A parallel launch also crashed Script 15's re-import on the second horizon; the script now loads it once per process.

**Pass standard (B, change target, vs A, current level target):** passes at 1, 4 and 26 weeks; not at 13 weeks (interval spans zero, 3 of 5 folds). Three horizons, which meets the general-claim bar. C (shrink toward persistence) passes at 1 and 4 weeks only; its weight was chosen as 0 (pure persistence) in 15 of 20 fold-horizons, so C is essentially persistence and is worse than A at 13 and 26 weeks.
| Horizon | WAPE A / B / persistence | Skill vs persistence A / B | Bias A / B | B better than A in folds |
|---|---|---|---|---|
| 1 wk | 14.7 / 8.7 / 8.0 % | -85 / -9 % | -5.0 / -1.5 % | 5 of 5 |
| 4 wk | 21.1 / 17.8 / 18.0 % | -17 / +1 % | -6.4 / -0.6 % | 4 of 5 |
| 13 wk | 31.7 / 30.6 / 34.9 % | +9 / +12 % | -17.4 / -10.9 % | 3 of 5 (not passed) |
| 26 wk | 32.4 / 28.4 / 40.9 % | +21 / +31 % | -16.7 / -10.8 % | 4 of 5 |
Rising-regime weeks at origin, 1 wk: skill A -128 % to B -16 %, bias -16.5 % to -4.0 %. Fold 5 (the 2026 spike), 1 wk: -132 % to -25 %.

**What it does and does not show.** The change target removes most of the level model's mean-reversion error (the false forecasts of falls) and improves long-horizon skill. It does not beat persistence at 1 week (-9 %), and it does NOT forecast the spikes: in weeks where the price rose >= 30 % within the horizon, every variant has WAPE close to persistence and bias around -32 % to -42 % (hindsight stratum, diagnostic). So the improvement is "fewer wrong falls", not "spike foresight". Spike risk remains a job for the event models (Scripts 71-72) and the forward test (Script 73).
Limits: onion only, one seed, the fold-5 window contains the spike that motivated the test, market-weeks are correlated (block bootstrap), no production change made.

## Addendum, 2026-10-10: same test on tomato and potato (frozen before running)
Script 75 now takes a crop argument. The design, variants A/B/C, metrics, strata (regime at origin: national median 4-week return >= +15 %), evidence standard and bootstrap are exactly as above, with the crop's own M6 feature set and Script 15's settings. Evidence standard per crop and horizon unchanged; a crop claim needs passes at 3 or more horizons for that crop. Cross-crop reading: the change-target method is described as a general improvement only if it passes in all three crops; otherwise as crop-specific. Onion's result is not re-tested. One seed; nothing is wired into production on this result.

### Addendum results (run 2026-10-10; tables `table_tomato_short_horizon_*.csv`, `table_potato_short_horizon_*.csv`)
Pass standard, change target B vs level model A (C = shrink toward persistence in brackets): **Tomato**: 1 wk pass (C pass), 4 wk not passed for B (interval spans zero; C passes), 13 wk and 26 wk NOT passed and B is much WORSE (WAPE 49 vs 36 % at 13 wk, 0 of 5 folds; skill vs persistence 37 -> 14 % and 45 -> 36 %). **Potato**: passes at 1, 4 and 13 wk; 26 wk not passed. **Onion** (earlier): passes at 1, 4, 26 wk.
Skill vs persistence, A -> B: tomato 1 wk -62 -> -3 %, 4 wk +5 -> +10 %, 13 wk +37 -> +14 %, 26 wk +45 -> +36 %; potato 1 wk -138 -> -4 %, 4 wk -36 -> -5 %, 13 wk -36 -> +6 %, 26 wk +6 -> +19 %. Rising-price weeks at 1 wk: tomato -75 -> -5 %, potato -128 -> +1 %.
Crop claims (3 or more passing horizons): onion yes, potato yes, tomato no. General claim across all three crops: not met. Common to all three: at 1 week the change target removes the large false-fall error (skill roughly -3 % to -9 %, i.e. close to, not better than, persistence). Tomato's strong 13-26 wk results come from the level model and would be damaged by a wholesale switch.
Practical reading (post hoc, needs confirmation before use): a horizon-wise choice (change target or persistence blend for 1-4 wk, level model kept for tomato 13-26 wk) is suggested by the results; it was chosen after seeing them and is therefore a hypothesis for a forward check (Script 74 live record), not a validated design.

## Decision, 2026-10-10 (Dr. Masroor)
The change-target model (variant B) and the persistence-blend variant (C) are DISCARDED for all three crops. The production models stay on the level target (Script 23 unchanged); no hybrid by horizon will be built. The scripts and result tables are kept as a documented side result, not as part of the active pipeline.
