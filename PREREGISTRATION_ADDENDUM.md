# Addendum 1: multi-day extension of the v2 experiment

Written on 2 December 2026, before any fusion run on the four additional days
listed below. `PREREGISTRATION.md` is unchanged. This addendum adds one
hypothesis (H6) and states the design of the multi-day run; the H1 to H5
criteria stay exactly as written and are still evaluated only on the study days
named in them.

## Days

The day set is the one fixed in `config/config.yaml` before this work began; no
day was added, dropped or moved after seeing a result. Two of the six had been
run already (`2024-05-05`, `2024-05-10`). The four days added here are:

| day | class in config | Kp max | Dst min (nT) |
|---|---|---|---|
| 2024-05-11 | storm | 9.0 | -406 |
| 2024-10-05 | quiet | 2.3 | +2 |
| 2024-10-10 | storm | 8.7 | -303 |
| 2024-10-11 | storm | 8.3 | -333 |

For reference, the two days already run: `2024-05-05` Kp max 4.3, Dst min -39;
`2024-05-10` Kp max 8.7, Dst min -339.

Indices are the OMNI2 hourly product (`omni2_2024.dat`, NASA/SPDF), which
carries the GFZ Kp and the WDC Kyoto Dst; they are read from the same file the
pipeline already fetches and are quoted here only to say which days are
disturbed, not as an input to any fit. Note that `2024-05-05` is only weakly
disturbed by the Dst criterion and `2024-10-05` is the one genuinely quiet day
in the set: the extension therefore tests the storm side more heavily than the
quiet side, which is a property of the day set chosen in advance, not of this
addendum.

## Design

Identical to the study run in every respect except the day: the same stations,
the same four networks (all, sparse6, sparse3, sparse1), the same error sweep,
the same blocks A to D, the same NeQuick-G truth, the same 5 realisations per
setting as the original run. Only the day changes, so a difference between days
is attributable to the ionosphere and the constellation geometry of that day and
not to a change of design.

Realisation count: 5 per setting, the same as the study days, as decided when
the extension was scoped. This is stated here so that a later reader does not
have to infer it from the output.

Block D's layer height is the value `config/config.yaml` assigns to the day's
class (`ionosphere.hmf2_storm_km` 380 km for a storm day, `ionosphere.hmf2_km`
320 km for a quiet day), which is exactly how the two study days were treated:
the truth profile and the oracle both take that number, so block D differs from
block C only in whether the inversion is told the layer height.

## H6

| id | hypothesis | passes when |
|---|---|---|
| H6 | The v2 conclusions are a property of the method, not of one day | On each of the four added days, with all stations and white error 3 TECU: (a) the whole-domain gain in block A (no track error) is larger than in block C, as in H1, and (b) the block D gain (true layer height) is larger than the block C gain (climatological) for at least three of the four networks, as in H4. |

H6 passes only if both parts hold on every one of the four days. It is a
reproduction test: it asks whether the two effects that passed on 2024-05-10 are
still there on other days, not whether the magnitude is the same. H2, H3 and H5
are evaluated and reported per day for completeness but are not part of H6 and
do not change its verdict.

A per-day table of every hypothesis is written to
`results/tables/multiday_hypotheses.csv`; the underlying sweep rows go to
`results/tables/fusion_v2_multiday.csv`.
