# Onion spike onset: leading-indicator event study (frozen protocol)

Frozen 2026-10-10 before any driver was examined. Question: does any available driver move in the weeks BEFORE an unusual onion price spike starts, strongly enough to give an early warning? Motivation: Script 75 diagnostics showed price momentum has no predictive power for spike onset (P(spike | prior 4-wk rise >= 15 %) ~ base rate; about 74 % of spikes start from calm prices).

## Unit and sample
National weekly onion series from `data/master_weekly_panel_all_layers.csv` (2017-01 to 2026-08, observed rows only, weeks with >= 100 reporting markets). National price = cross-market median of the weighted modal price; arrivals = sum of weekly arrivals; climate and satellite drivers = arrival-weighted mean over onion markets.

## Episode (onset) definition
Onset week t0 = a week where (i) the 8-week forward return of the national price is >= +30 %; (ii) it exceeds the typical seasonal 8-week return for that iso-week (median over the OTHER years) by >= 20 percentage points, so ordinary lean-season rises are not counted; (iii) the prior 8-week return is < +10 % (calm start). Consecutive qualifying weeks within 12 weeks form one episode; t0 is its first week. The Aug-2026 spike is described but excluded from the driver test (forward return and climate layers not complete).

## Drivers (a-priori sign for a spike; z = anomaly versus the same iso-week in prior years only, >= 3 prior years; signal = z beyond 1 in the stated direction)
1. arrivals shortfall (-); 2. 4-week change in arrivals (-); 3. 26-week cumulative arrivals shortfall, a stock-depletion proxy (-); 4. 4-week rainfall excess (+) and 5. 4-week rainfall deficit (-) (reported separately, both counted in the multiplicity); 6. heat-day anomaly, era5_heat_35 (+); 7. vegetation anomaly s2_ndvi_anom (-); 8. 13-week diesel change (+); 9. price-only comparator: national price z vs the same iso-week (low price = -). Nine to ten drivers.

## Test
Warning window = weeks t0-8 to t0-2. A driver "fires" in a week if its signal is on. Episode hit = fires at least once in the warning window. False-alarm rate = share of non-episode weeks (excluding t0-12 to t0+8 around every episode) in which the driver fired at least once in the preceding 7-week window. Lift = hit rate / false-alarm rate. Significance: permutation test (5,000 shuffles of episode dates among eligible weeks, same count); Bonferroni across drivers. 

## Evidence standard
A driver is a **candidate leading indicator** only if: hits in at least 2/3 of episodes, lift >= 2, and a Bonferroni-adjusted permutation p < 0.05. With ~10 episodes a single driver passing is weak evidence; the next step would be a forward test, not a production change. If no driver qualifies, the finding is "onset is not predictable from these drivers" and spike risk is delivered only as probability alerts once momentum has begun.

## Limits
About 8-12 episodes, many weeks correlated (permutation uses episode-level shuffles); national-level drivers (no state-level shocks); layer data stale at the end of the panel; anomalies need a 3-year history so 2017-2019 onsets use short baselines.

## Results (run 2026-10-10; Script 77; tables `table_onion_spike_episodes.csv`, `table_onion_spike_drivers.csv`)
**Verdict: no candidate leading indicator.** 12 unusual-spike episodes were found (2017-06, 2017-09, 2018-05, 2019-04, 2020-07, 2020-12, 2021-04, 2021-08, 2023-05, 2024-04, 2025-10, 2026-05; the Aug-2026 spike is outside the panel's 8-week forward window). Because anomalies need three prior years, only 8 (9 for diesel, 6 for vegetation) were testable. No driver met the standard (hit >= 2/3 of episodes, lift >= 2, Bonferroni p < 0.05).
Closest: arrivals shortfall (4-wk mean) and the 26-wk arrivals shortfall: hit 3 of 8 episodes (38 %), false-alarm rate 2-3 %, Bonferroni p < 0.01: a rare, specific signal that fails the hit-rate bar. All three hits are the earliest testable episodes (2020-07, 2020-12, 2021-04: COVID-era arrival collapse, with only 3 prior years as baseline, so z-scores are inflated, e.g. -7.5); in the five later episodes (2021-08 onward) arrivals were normal or ABOVE normal before onset. So it does not generalise. Rainfall excess/deficit, heat, vegetation, diesel change and the price-only comparator all show no lift (0.7 to 2.2, none significant after correction).
Reading: from national price, arrivals, weather, satellite and diesel data, the onset of an unusual onion spike is not predictable 2-8 weeks ahead. Caveats: about 8 testable episodes; national-level drivers (state-level shocks, stock and storage-release data, sowing area and export-policy announcements are not tested); a negative result with this power cannot prove no signal exists.
