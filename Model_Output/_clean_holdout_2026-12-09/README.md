# Clean holdout check of the change-target choice (written 2026-12-09, BEFORE any result was computed)

Question: the choice between the change target (delta) and the price-level target was made on 4 Dec using all five test years
(2022-2026), and the same years were then used to report skill. Does the choice still pay off on years it did not see?

## Design (no refit; uses the saved per-fold skill table skill_by_candidate_fold.csv)
Folds 1-5 = test years 2022-2026 (verified from week_start in the saved predictions).
- Selection years: folds 1-3 (2022-2024). Holdout years: folds 4-5 (2025, 2026). The holdout years are used only to score.
- Candidates per (crop, horizon) cell: M6 level, alpha 1 (the earlier production method) and M6 delta, alpha 1.
- Rule (the 4 Dec rule scaled from 5 folds to 3): choose delta only if its mean skill on folds 1-3 beats level by at least 3 points
  AND delta is worse than level in at most 1 of those 3 folds. Otherwise level.
- Skill = 1 - MAE / MAE(no-change), per fold, as in the 4 Dec test.

## Strategies scored on folds 4-5
L: level for all 12 cells. D: delta for all 12 cells. R: the rule above. N: no-change (skill 0).
Also reported: the cells the rule picks vs the 9 cells deployed on the full-sample choice.

## Success criteria (fixed now)
1. R beats L on the holdout mean over 12 cells by at least 3 skill points.
2. R's holdout mean skill is above 0 (it beats carrying the price forward).
3. Report per cell and per holdout year, including losses. If 1 or 2 fails, the dashboard/paper claim that the change target
   strengthens the forecasts is not supported by a clean test and must be reworded.

## Limits (to be stated in the paper)
Only two holdout years, one of them (2026) partial and poor; LightGBM settings, early stopping and the candidate list were fixed
before this check but not independently of earlier looks at the data; skill averaged over market-weeks pools correlated markets.

## Result (run 2026-12-09; table in holdout_cells.csv, code holdout.py)
Rule picked delta for 9 cells, level for tomato 4/13/26: identical to the 9 cells deployed (12 of 12 agree), so the choice does not
depend on the 2025-26 years.
Holdout mean skill over 12 cells, 2025-26: level for all -29.6; delta for all -12.5; rule -10.5 (2025: -1.6, 2026: -19.3).
Criterion 1 (rule beats level by >= 3 points): MET (+19). Criterion 2 (rule mean above 0): NOT MET (-10.5).
Cells above no-change on the holdout mean: 4 of 12 (onion 26w, tomato 4/13/26); tomato 26w is +42 in 2025 but -23 in 2026.
Potato is far below no-change in both years (1w -65, 4w -52); onion 1/4/13w also negative.
Reading: the change target is a real improvement on the level target and its choice is not an artefact of peeking, but on unseen years
the model as a whole does not beat carrying the current price forward except for tomato and onion 26w.
