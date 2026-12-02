# Origin-week price fix: frozen protocol (2026-10-27)

Frozen before training any model with the new feature. Finding that prompted it: Script 15 / 23 feature sets contain price lags starting one week BEFORE the origin week (price_lag_1 = p(t-1)) and never the origin-week price p(t) itself (`log_price` is excluded), so a forecast labelled "h weeks ahead" sees prices only up to t-1, while the persistence baseline uses p(t). A probe (Script 80, M0 only, one seed) showed that adding log_price raised 1-week skill from -57/-88/-118 % to -7/-20/-30 % (tomato/onion/potato) and 4-week skill by 7-15 points, with little change at 13 weeks.

## Variants (all crops, horizons 1, 4, 13, 26 wk, the same five rolling-origin folds and Script 15's LightGBM settings and seed)
- **M0, M6:** current models (predictions already saved from Script 15; not retrained).
- **M0P:** M0 + log_price (the price in the origin week).
- **M6P:** M6 + log_price.
Nothing else changes (training and validation rows chosen by target date, early stopping on the validation window, monotone policy constraints, imputed values kept as in the panel).

## Metrics
Skill vs persistence = (1 - MAE_model / MAE_persistence) x 100 on pooled test rows; accuracy = 100 - WAPE; directional accuracy vs the origin price. Per crop and horizon, with 13-week block-bootstrap (2,000 resamples) 90 % intervals over calendar weeks.

## Evidence standard (fixed)
1. **The feature helps** at a crop-horizon cell if (a) skill is higher than the current model's in at least 4 of 5 folds and (b) the bootstrap 90 % interval of WAPE(current) - WAPE(with feature) is above zero. Tested for M0P vs M0 and M6P vs M6 (24 comparisons).
2. **Beats "no change"** at a cell if pooled skill > 0 and positive in at least 4 of 5 folds.
3. **Layers help** (M6P vs M0P) at a cell only if M6P beats M0P in 5 of 5 folds (binomial p = 0.031) and the bootstrap interval is above zero; a general claim needs at least 3 of 12 cells (about 0.4 false passes expected). Otherwise "not shown".
4. Nothing in production, the dashboard or any document changes until this result is read and a decision is taken.

## Limits stated up front
One seed (the seed of Script 15), so the M6P vs M0P comparison is exposed to the seed sensitivity found in the stability study (Script 69); the origin-week price may itself be an imputed value in about 5 % of rows; the fold-5 test window includes the 2026 onion spike.

## Results (run 2026-10-27; Script 81; tables `table_origin_price_fix_*.csv`; 1,074,412 test rows scored for all four variants)
1. **Feature helps:** passes in 8 of 12 cells for M0P vs M0 and 8 of 12 for M6P vs M6. Passes at every crop at 1 and 4 weeks (error down 1.8 to 7.7 points, 5 of 5 folds); also M6P at onion 13 wk and potato 13 wk, M0P at onion and potato 26 wk. No effect at tomato 13 and 26 wk (changes within noise). M6P is slightly worse at potato 26 wk (-2.4 pp, interval below zero) and not better at onion 26 wk.
2. **Beats "no change":** M0P in 3 of 12 cells (tomato 4, 13, 26 wk); M6P in 5 of 12 (tomato 4, 13, 26 wk; onion 13, 26 wk). At 1 week no model beats it: best is tomato M0P -6.7 %; M6P -14.7 % (tomato), -32.5 % (onion), -48.6 % (potato).
3. **Layers (M6P vs M0P):** 0 of 12 cells certified. At 1 week the six layers make forecasts significantly worse than price-only (tomato -1.2 pp, onion -1.0 pp, potato -0.9 pp; better in 0 or 1 of 5 folds). Onion 13 and 26 wk show gains of 7.9 and 10.5 pp for the layers but in only 3 of 5 folds.
Skill vs persistence M6 -> M6P (1/4/13/26 wk): tomato -62/+5/+37/+45 -> -15/+11/+37/+45 %; onion -85/-17/+9/+21 -> -33/-7/+15/+19 %; potato -138/-36/-36/+6 -> -49/-19/-31/0 %. Accuracy (100 - WAPE) at 1 wk, M0 -> M0P: tomato 76 -> 84, onion 85 -> 91, potato 89 -> 93 %.
Not changed: no production model, dashboard figure or document. Decision pending (Dr. Masroor).
