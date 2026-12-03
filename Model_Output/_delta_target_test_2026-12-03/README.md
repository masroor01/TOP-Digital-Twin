# Change target vs level target, long-horizon potato and onion (2026-12-03)

Problem: the production potato 13w/26w and onion 13w models early-stopped at 1-10 trees
(`diag_val.py`). Script 23 validates on the last 26 weeks, which is a level regime shift
(potato mean log price 7.04 -> 6.64, onion 7.54 -> 8.05), and trees cannot extrapolate a level.

Test (`delta_test.py`, output `delta_test.csv`): Script 15's five rolling-origin folds, M6 features,
same LightGBM params and early stopping, scored by MAE in price space vs the no-change forecast.
`level` predicts log1p(price at t+h); `delta` predicts that minus the origin log price. Both variants
are scored on identical rows (rows with no origin price dropped from both). Horizons 1/4/13/26.

Mean skill vs no-change over the 5 folds:

| crop | h | level | delta |
|---|---|---|---|
| potato | 13 | -73.6 | +2.8 |
| potato | 26 | -33.7 | +17.4 |
| onion | 13 | +1.2 | +7.9 |
| onion | 26 | +15.7 | +25.1 |
| potato | 1 / 4 | -50.3 / -31.4 | -28.4 / -16.9 |
| onion | 1 / 4 | -32.1 / -15.7 | -4.0 / -7.8 |

Applied to production only for potato 13/26 and onion 13/26 (`DELTA_MODELS` in Script 23). The 1/4-week
potato and onion models and all tomato models stay on the level target: not decided here.
Fold-level spread is large (e.g. potato 26w: +42, +32, +43, +9, -40); see the CSV. Fold 5 (2026) is
negative for potato at both horizons.
