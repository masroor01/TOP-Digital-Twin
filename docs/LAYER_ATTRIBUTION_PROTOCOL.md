# Layer attribution run: protocol (written 16 Dec 2026, before any model is fitted)

**Status:** specification only. No result of this run exists when this file is committed. The commit hash of this file is the record that
the rules below were fixed first. Anything done differently from it must be reported as a deviation.

## 1. Question
Earlier tests added the data layers cumulatively (M0 to M6) or compared only three variants under the change target (M0, M1, M6). A layer's
effect can be hidden by the order of addition or by noisy neighbours. This run asks, for each layer separately: does it improve the forecast
on its own, and does removing it from the full model make the forecast worse? And if the onion 26-week gain of the full model is real, which layer carries it?

## 2. What the folds can and cannot show
The five test years (2022 to 2026) were used to choose the target, the model settings and several design details, and many comparisons have
been run on them. The result of this run is therefore a **screen**. A layer that passes is a hypothesis for a forward test, not a finding.
A layer that fails is evidence against the layer on these data, subject to the noise limits in section 7.

## 3. Layers and variants
Layer sizes (columns, from Script 23): price and calendar 30 (the base, always included), arrivals 6, macro-economic 18, climate 13,
satellite 12, infrastructure and wages 5, policy and trade 5; full model M6 = 89.

| Design | Variants (each = base + ...) | Reference |
|---|---|---|
| Reference | M0 = base only; M6 = all six layers | |
| A. Single layer | base + one layer, for each of the six layers (6 variants; arrivals = the earlier M1) | M0 |
| B. Leave one out | M6 minus one layer, for each of the six layers (6 variants) | M6 |

Total 14 variants (M0, M6, 6 single, 6 leave-one-out), 3 crops, 4 horizons (1, 4, 13, 26 weeks), 5 folds, 3 seeds = 2,520 fits.
The existing single-seed M0, M1 and M6 predictions are not reused; all 14 variants are refitted with the same three seeds so that references and variants carry equal noise.

## 4. Fixed settings (nothing is tuned)
- Code path: the loop of `Model_Output/_selection_test_2026-12-04/fit_delta_variants.py` (Script 23 features, `LGBM_PARAMS`, monotone constraints for the policy columns whenever they are present, early stopping 50 rounds on the validation weeks), with the feature list replaced by the variant's list.
- Target: **change target** (log price at t+h minus log price at t) for every crop and horizon. Production uses the level target for tomato at 4, 13 and 26 weeks; those cells are screened under the change target here and the difference is stated in the report. No level-target fits are run.
- Folds, rows and training/validation rules: as in `fit_delta_variants.py` (five folds; training rows whose target week is on or before the train end).
- Seeds: `random_state` = 42, 43, 44; the three predictions are averaged before scoring (the models use row and feature subsampling, so seeds differ).
- Panel and input files: the versions in the working tree at the time of the run; their checksums are written to the output folder.
- No variant, layer definition, threshold or test below may be changed after the first fit. If a bug is found, the run is repeated in full.

## 5. Metrics and tests (per crop x horizon cell)
- Skill = 100 x (1 - MAE / MAE of the no-change forecast), market-weeks pooled, computed per test year and averaged (as in the manuscript).
- **Layer effect, design A:** skill(base + layer) - skill(M0). **Design B:** skill(M6) - skill(M6 minus layer). Positive means the layer helps.
- **Years rule:** in each test year, compare mean absolute error of the variant with its reference; count years in which the layer helps (0 to 5).
- **Interval and p-value:** paired bootstrap over calendar weeks in blocks of 13 weeks, 2,000 resamples, seed 20261216, resampling within each fold; the statistic is the layer effect above. Two-sided p-value from the bootstrap distribution.
- **Multiplicity:** within each design, the 72 tests (6 layers x 12 cells) are corrected by the Benjamini-Hochberg procedure at a false-discovery rate of 10 %.

## 6. Decision rules (frozen)
A layer **helps in a cell** under a design if all three hold: (i) mean effect of at least +1.0 skill point; (ii) the layer helps in at least 4 of 5 years; (iii) the corrected test is significant.
A layer is **certified in a cell** if it helps in that cell under **both** designs.
A layer is **supported in general** if it is certified in at least 4 of the 12 cells and in at least two crops.
A layer certified in one to three cells is reported as a **cell-level lead**. A layer not certified anywhere is reported as **not supported on these data**.
For the onion 26-week cell, the report gives the effect of every layer under both designs, whatever the outcome.

Expected false positives: with 72 tests per design and a 10 % rate, a few cells can pass by chance under one design; requiring both designs, four years of five and the +1-point floor
is meant to make a pass under both unlikely by chance, but not impossible. The report states the number of passes under each design alongside the certified ones.

## 7. Noise limits
Earlier seed repeats gave a standard deviation of cell skill of up to 2.6 points for tomato and onion and up to 5.4 for potato with a single seed. Averaging three seeds reduces this by about a
factor of 1.7. Effects smaller than the noise cannot be told apart, and the report says so; the +1-point floor is not a claim that 1 point is detectable in every cell.
Interactions between layers are not examined beyond design B. Feature selection within a layer is not examined.

## 8. After the run
1. Outputs go to `Model_Output/_layer_attribution_2026-12-16/`: fold-level and cell-level tables, the test table, checksums of inputs, and the run log. Raw predictions are git-ignored.
2. The manuscript gets one short subsection (Results 4.6) and a sentence in the Discussion; every number is asserted against the output files as elsewhere. Section 3 gets the design in two sentences.
3. Any certified cell-level lead is written to a frozen list (crop, horizon, layer, direction, effect) with its date, for scoring on origins after the freeze date. Nothing is retuned.
4. A run that finds nothing is reported as such.

## 9. Cost and handling
About 2,500 LightGBM fits at 1 to 6 seconds each, a few hours on this machine. The run is started only after this protocol has been read and approved.
