# Delay-based GNSS-R TEC for a ground ionosphere map: what the error budget allows

**Result.** A delay-based GNSS-R TEC observation from a CYGNSS-class 17-bin delay-Doppler map carries
about **100 TECU of white error**, not the 10 to 18 TECU a waveform simulator predicts: measured
against 2.7 million real maps, the along-track delay scatter is 140 TECU at 2 dB SNR and 105 TECU at
12 dB, nearly flat in SNR, and the real waveform is twice as broad as the simulated one. Ten maps
average that to about 33 TECU, which sits at the no-gain end of a fusion experiment run with real
ground data, real CODE maps and real CYGNSS specular points: over six days from quiet to Kp 9, the
calibrated fusion gains 0.001 to 0.004 of the ground-map RMSE, and on the storm day it loses ground.
The large gains reported for GNSS-R fusion in simulation come from equal weighting, from a
propagated rather than real geometry, and from a truth built by rescaling the map used for scoring.

## What is in here

A complete observing-system experiment over the Mediterranean and North Africa, built on real data
at every step that can be real:

- **Ground**: RINEX 3 observations from IGS and EUREF stations, CODE final VTEC maps and satellite
  biases, a thin-shell inversion with elevation weighting and regularisation, scored against CODE.
- **GNSS-R**: CYGNSS Level 1 v3.2 granules from NASA PO.DAAC (14 granules, 16 GB, md5 checked),
  their specular points, and their zero-Doppler delay-Doppler maps. A delay-waveform forward model
  for the four study days that have no downloaded Level 1 data, kept beside the real geometry so the
  two can be compared.
- **Truth**: a three-dimensional Chapman layer and plasmasphere scaled to CODE and integrated along
  the real rays, so the thin-shell inversion does not share the truth's model; and, as an
  independent check, a NeQuick-G truth driven by the day's F10.7.
- **Design**: four blocks (the v1 setup; relative TEC with per-track biases; calibrated TEC;
  calibrated TEC with the true layer height), four ground networks fixed before any result existed,
  five paired noise realisations, six days, and hypotheses written down before the runs.

## Findings

1. **The delay estimate is not the bottleneck.** Fitting the waveform shape gives 10 to 21 TECU per
   second; peak picking stays at the quantisation limit of a 451-TECU delay bin. Ten maps average the
   white part down by about three.
2. **The simulator is optimistic by about eight times.** Measured along real tracks, the delay
   scatter is 140 TECU at 2 dB and 105 at 12 dB against the simulator's 18 and 10. All four
   estimators agree on the same file (lsfit 215, parabolic 244, centroid 298, peak 291 TECU), so
   this is the data, not one estimator. The fitted delay spread is 130 to 140 m above 12 dB against
   the 70 m assumed.
3. **The real SNR distribution is low.** Over 2.7 million maps: median 2.2 dB, 5th to 95th
   percentile 0.5 to 8.7 dB, maximum 27 dB.
4. **The v1 headline gain was geometry and weighting.** With equal weights the fusion gains 0.349 and
   0.461 whole-domain on the propagated geometry and 0.128 and 0.173 on the real specular points;
   under error weighting the same days give 0.042 and 0.024. Thinning the real observations to the
   propagated density moves the answer by hundredths, so the difference is the geometry, not the
   sampling.
5. **The assumed layer height dominates the track budget.** At 377 km the receiver sits near the F2
   peak, so the share of the column below it is sensitive to hmF2; knowing the layer height beats
   every other single change tested, in all four networks and on every day.
6. **The answer depends on the truth.** Against a climatological NeQuick-G truth the same fusion
   recovers 10 to 29 % of the ground error on the storm day, because that truth has structure the
   thin shell cannot see; against a truth rescaled from the scoring map it recovers nothing.

## The numbers behind that

Estimator error on synthetic waveforms from the forward model, in TECU, 400 trials per cell
(`results/tables/estimator_error_v2.csv`). The peak estimator is limited by the 451-TECU delay bin;
the model fit is not, and it is what the pipeline uses:

| Peak SNR (dB) | Peak | Parabolic | Centroid | Model fit |
|---|---|---|---|---|
| 2 | 133 | 51 | 41 | 21 |
| 4 | 130 | 45 | 37 | 16 |
| 8 | 129 | 39 | 30 | 12 |
| 10 | 128 | 37 | 29 | 11 |
| 14 | 128 | 36 | 27 | 10 |

The same estimator on real maps, for one file of each SNR class, agrees to within the spread of the
simulator for the model fit and not for the others: lsfit 215, parabolic 244, centroid 298, peak 291
TECU. That the four disagree by a factor of 1.4 and all exceed 200 TECU is the point: the real
waveform is not the simulated one.

Per-observation error budget, in TECU, from `results/tables/error_budget.csv`. `sourced` uses the
values the literature supports; the `assumed_*` rows are the three SNR and integration settings the
v1 study used, kept so the comparison is possible:

| Scenario | SNR (dB) | Seconds per observation | White (TECU) | Waveform shape (TECU) | Surface and orbit (TECU) | Track total (TECU) |
|---|---|---|---|---|---|---|
| sourced | 8 | 10 | 3.9 | 4.7 | 0.7 | 4.7 |
| assumed_optimistic | 14 | 10 | 3.3 | 1.0 | 1.1 | 1.4 |
| assumed_nominal | 8 | 10 | 3.9 | 4.7 | 3.2 | 5.7 |
| assumed_pessimistic | 4 | 1 | 16.8 | 10.6 | 10.6 | 15.0 |

Simulator against real maps, along-track delay error binned by SNR
(`results/tables/ddm_validation_summary.csv`):

| DDM SNR (dB) | Simulator, RMS error (TECU) | Measured along a track (TECU) | Ratio |
|---|---|---|---|
| 2-4 | 18 | 140 | 7.8 |
| 4-6 | 15 | 113 | 7.7 |
| 6-8 | 13 | 111 | 8.7 |
| 8-10 | 11 | 107 | 9.4 |
| 10-12 | 10 | 105 | 9.8 |
| 12-14 | 10 | 105 | 10.5 |

Fusion gain on the two days with real geometry, whole-domain RMSE, error-weighted
(`results/tables/realgeom_compare.csv`). Positive means the fused map is closer to the truth:

| Block | Day | TLE geometry | Real geometry |
|---|---|---|---|
| A (v1 setup) | 2024-05-05 | +0.349 | +0.128 |
| A | 2024-05-10 | +0.461 | +0.173 |
| C (assumed 350 km) | 2024-05-05 | -0.454 | +0.123 |
| C | 2024-05-10 | -0.305 | -0.105 |
| D (correct layer height) | 2024-05-05 | -0.119 | +0.042 |
| D | 2024-05-10 | -0.118 | +0.024 |

![Estimator error](results/figures/fig3_estimators_v2.png)

![Fusion map](results/figures/fig2_fusion_v2.png)

![Diurnal comparison](results/figures/fig4_diurnal.png)

![Delay-Doppler validation](results/figures/fig5_ddm_validation.png)

## Scoring convention

The v1 inversion was scored as the mean of per-latitude RMSEs, 5.84 and 4.25 TECU. Pooled over all
nodes and hours the same v1 maps give 6.55 and 4.65 TECU, and that is the number used everywhere
here.

## Limits

- No delay-Doppler map is inverted to TEC. The maps supply their specular points and, in the
  validation, the waveform shape and the delay scatter.
- Two of the six days carry real CYGNSS geometry; the other four use specular points propagated from
  orbital elements of 15 November 2026, because historical elements are not openly distributed. The
  constellation has decayed to about 377 km. Every table says which geometry it used.
- The 3D truth inherits the horizontal structure of the CODE map, which is itself smooth and poorly
  constrained over the Sahara. It tests the observation operator, not small-scale structure.
- One region, six days. Nothing here is a global statement.
- Part of the measured 100 TECU is template mismatch moving the delay estimate along a track rather
  than independent noise, so averaging may do better than the square-root law over long stretches.
  The averaging figure is stated as an estimate, not as a measurement.

## Reproduce

```sh
pip install -r requirements.txt
python -m pytest                      # 39 tests, synthetic data only (one skips without NeQuick-G)
python scripts/06_budget.py           # estimator and budget tables, no downloads
python scripts/01_fetch.py            # RINEX, CODE maps and biases, orbital elements
python scripts/02_ground.py           # ground slant TEC per station-day
python scripts/03_invert.py           # regional maps, scored against CODE
sh scripts/run_fusion_sweep.sh        # the fusion experiment and the pre-registered hypotheses
```

The two parts that need external data:

```sh
# real CYGNSS geometry and delay-Doppler maps (needs a NASA Earthdata login for the token)
export EARTHDATA_TOKEN_FILE=$HOME/.earthdata_token
python scripts/16_fetch_cygnss.py     # seven Level 1 v3.2 granules per study day, md5 checked
python scripts/17_cygnss_geometry.py  # specular points read from the files
python scripts/18_realgeom_blocks.py  # the same fusion settings on those points
python scripts/21_realgeom_tle_twin.py
python scripts/20_realgeom_compare.py
python scripts/22_realgeom_matched_density.py
python scripts/23_matched_compare.py

# the simulator against the real maps
python scripts/19_validate_ddm.py
python scripts/24_validate_scatter_by_snr.py
python scripts/25_part3_summary.py
```

The NeQuick-G blocks need a separate environment with `numpy<2`; set `NEQUICK_PYTHON` to its
interpreter.

## Layout

```
config/config.yaml     every parameter, network and budget scenario
scripts/               01-25, the pipeline in order; each script states what it reads and writes
src/gnssr_tec/         the modules: geometry, IONEX, inversion, fusion, DDM, budget, truth models
tests/                 39 tests, synthetic data only
results/tables/        every table, CSV, with the columns the README quotes
results/figures/       the figures
results/v1/            the earlier version's outputs, kept unchanged for comparison
docs/budget_sources.md the citation behind every error-budget term, and the two that could not be sourced
paper/draft.md         a one-page summary of the whole study
PREREGISTRATION.md     what the experiment should show, written before it ran
```

## Data and references

Ground data: IGS and EUREF RINEX 3, CODE final products (AIUB). CYGNSS Level 1 v3.2: NASA PO.DAAC
collection `C2832195379-POCLOUD`. Space weather: GFZ Niemegk Kp, NASA OMNI2 F10.7. NeQuick-G: the
JRC/ESA implementation (PyPI `nequick`).

- Liu, L., Morton, Y. J., Wang, Y., Wu, K.-B., "Arctic TEC Mapping Using Integrated LEO-Based GNSS-R
  and Ground-Based GNSS Observations: A Simulation Study", IEEE TGRS, 2022,
  doi:10.1109/TGRS.2021.3138692.
- Wang, Y., Morton, Y. J., "Ionospheric Total Electron Content and Disturbance Observations From
  Space-Borne Coherent GNSS-R Measurements", IEEE TGRS, 60, 2022, doi:10.1109/TGRS.2021.3093328.
- Ren, X., Liu, H., Zhang, J., Mei, D., Zhang, X., "An Improved Method for Ionospheric TEC Estimation
  Using the Spaceborne GNSS-R Observations", IEEE TGRS, 60, 2022.
- CYGNSS Level 1 raw IF and DDM algorithm theoretical basis document, UM 148-0397-01.
