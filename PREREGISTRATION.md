# Pre-registered hypotheses for the v2 observing-system experiment

Written on 2 December 2026, after the v1 review and before any v2 fusion run on
the study data. `scripts/run_fusion_sweep.sh` runs the design below once;
`scripts/07_preregistration.py` evaluates every hypothesis from
`results/tables/fusion_v2_runs.csv` and writes `results/tables/preregistration.csv`.
Failures are reported the same way as passes. These criteria are not edited after
the run; a better-posed check would be added under a new id and labelled post hoc.

Notation: for one setting, `gain = 1 - mean(fused RMSE) / mean(ground RMSE)` over
the realisations, on the whole domain or on the gap region (grid nodes more than
400 km from any ground pierce point). Block letters refer to the sweep script.

| id | hypothesis | passes when |
|---|---|---|
| H1 | The v1 setup overstated the gain | On 2024-05-10 with all stations and white error 3 TECU, the whole-domain gain in block A is larger than in block C with no track error |
| H2 | Weighting by the stated error removes the "threshold" | In blocks B to D, no setting has a fused whole-domain RMSE more than 2 % above the ground-only RMSE; in block A, the fused RMSE at 100 TECU is above the ground-only RMSE |
| H3 | Relative GNSS-R TEC helps where the ground network is sparse | Block B, 2024-05-10, sparse3 and sparse6, white error 3 TECU, track error 30 TECU: gap-region gain of at least 10 % for both networks |
| H4 | The assumed layer height matters for a receiver flying near the F2 peak | 2024-05-10, all networks, white error 3 TECU, no track error: the whole-domain gain in block D (true layer height) is larger than in block C (climatological) for at least three of the four networks |
| H5 | The nominal error budget is good enough to help | Block B, 2024-05-10, sparse6, white error 3 TECU (closest to the nominal 3.9 TECU of `results/tables/error_budget.csv`), track error 30 TECU: whole-domain gain of at least 5 % |

H1, H2 and H4 are expected to pass. H3 and H5 are open: an uncalibrated delay
measurement gives only relative TEC along short tracks, and it is not known in
advance whether that constrains a sparse network.
