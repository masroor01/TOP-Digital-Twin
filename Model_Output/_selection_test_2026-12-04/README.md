# Per-cell model choice, change target and shrinkage toward no-change (2026-12-04)

Question: can the forecasts be strengthened by (1) choosing the feature set per (crop, horizon),
(2) predicting the change from the origin price, (3) shrinking the forecast toward no-change?
Rules written before any result was seen.

## Data and variants
Script 15's five rolling-origin folds (train/val/test windows unchanged, targets selected by target date,
early stopping on the fold's validation window), 12 cells (3 crops x horizons 1/4/13/26 weeks).
Feature sets: M0 price only, M1 price + arrivals, M6 full (Script 23's list). Targets: `level` = log1p(price at t+h)
(predictions taken from `Model_Output/ablation_market_predictions.parquet`, the 26 Nov run) and `delta` = that minus the
origin-week log price (fitted here, same LightGBM parameters, CPU). Candidates: 6 models x shrink alpha in {0.25, 0.5, 0.75, 1}
(forecast log price = origin log price + alpha x (model log price - origin log price)) plus plain no-change (alpha = 0).
Only market-weeks that have an origin price and a target are scored, and only those present for every variant.

## Metric
Per fold: MAE of the forecast price over the MAE of the no-change forecast (origin price carried forward), in price space,
over market-weeks. Skill = (1 - ratio) x 100, averaged over the five folds (same convention as the earlier delta test; it
is not the MASE-based figure in `table_horizon_skill.csv`, so absolute values differ from that table).

## Strategies compared (all scored on the same test folds)
- A  current production: M6 level, alpha 1.
- B  item 1: best of {M0, M1, M6} level, alpha 1.
- C  item 2: M6 delta, alpha 1.
- D  items 1+2: best of the 6 models, alpha 1.
- E  items 1+2+3: best of the 6 models x alpha grid, or no-change.
"Best" is chosen per cell by nested leave-one-fold-out: for test fold f, pick the candidate with the highest mean skill on the
other four folds, then score it on fold f. Secondary, time-causal check: for folds 3-5 choose from earlier folds only.
No candidate sees its own test fold when it is selected.

## Decision rule
Adopt a strategy for production only for cells where its nested score beats A by at least 3 skill points AND is not worse
than A in more than 2 of 5 folds. Cells that fail stay as they are. Report every cell, including losses. Nothing is
changed in production by this test; it only decides what to propose.

## Results (run 2026-12-04; 1,081,680 market-weeks)
Mean skill over the 12 cells: A current -10.3, B -9.6, C M6 change target +3.9, D +3.0, E +7.0.
- Item 1 (feature set per cell): not supported. B ~ A; D < C (selection among 3 feature sets adds noise from 5 folds).
- Item 2 (change target): +14 points on average; passes the decision rule in 8 of 12 cells (onion 1/4/26, potato 1/4/13/26, tomato 1);
  worse for tomato 4/13/26 (12.1 -> 9.2, 33.5 -> 18.6, 34.0 -> 28.5), which stay on the level target. Onion 13w +5.0 -> +7.6 (under the 3-point bar).
- Item 3 (shrink / no-change fallback): adds ~3 points by pulling losing cells toward 0 (potato 1w -30.6 -> -3.9); costs a little where the
  model has skill (onion 26w 25.1 -> 22.7; tomato 13w 33.5 -> 27.3 vs current). Not adopted as a model change; the dashboard flags the
  cells instead (`web/data/table_horizon_reliability.csv`).
- Time-causal check (folds 3-5, earlier folds only): E beats A in 9 of 12 cells; tomato 13/26 about equal or worse, onion 13 worse.
Files: `cell_results.csv`, `nested_choices.csv`, `skill_by_candidate_fold.csv`. The fitted delta predictions (`delta_preds_*.parquet`, 47 MB) are
not committed; `fit_delta_variants.py` regenerates them (about 30 minutes on 4 threads) and `evaluate.py` reads the level predictions
for M0/M1/M6 from `Model_Output/ablation_market_predictions.parquet` (extract variants M0, M1, M6 to `%TEMP%\level_preds_m016.parquet`).
