# Changelog

## 2.1.0 - 2026-12-02

The experiment run on the data, and the two parts that needed a download.

### Added
- Real CYGNSS Level 1 v3.2 geometry: `scripts/16_fetch_cygnss.py` (seven granules per study day,
  16 GB, md5 checked against the published sidecars) and `scripts/17_cygnss_geometry.py` (135,742
  specular points on 5 May, 137,627 on 10 May). `scripts/04_fusion.py` takes them through
  `--geometry-file`, and `scripts/18_realgeom_blocks.py` runs the white-3 settings on them.
- `scripts/21_realgeom_tle_twin.py`, the propagated twin of block C, so the two geometries are
  compared with every other setting identical, and `scripts/20_realgeom_compare.py` to pair them.
- `scripts/22_realgeom_matched_density.py` and `scripts/23_matched_compare.py`, the control that
  separates geometry from sampling density.
- `scripts/19_validate_ddm.py`: the waveform simulator checked against the real zero-Doppler
  delay-Doppler maps. Delay spread fitted per SNR bin, waveform scatter about the mean shape, and the
  along-track delay scatter after removing a quadratic trend over 60 s, all against what
  `ddm.estimator_error` predicts.
- Four more study days chosen by Kp (11 May, 5, 10 and 11 October 2024), five realisations each, with
  H1* to H5* scored per day (`scripts/14_multiday_sweep.py`, `scripts/15_multiday_hypotheses.py`).
- NeQuick-G truth blocks (`scripts/11` to `13`), the measured-hmF2 block (`scripts/09`, `10`) and the
  sourced error budget (`docs/budget_sources.md`).
- `paper/draft.md` is now a one-page summary with the numbers in it rather than a plan.

### Fixed
- The validation does not use `ddm_noise_floor` as a power: that variable is in counts while
  `power_analog` is in watts. The noise floor comes from the three delay bins ahead of the leading
  edge, in the waveform's own units.
- Unused imports and variables removed from `02_ground.py`, `03_invert.py`, `11_nequick_truth.py`,
  `ionex.py` and `tests/test_nequick.py`. pyflakes is clean; 39 tests pass.

### Results
- The v1 gain was mostly the geometry and the weighting. Equal weights, network `all`, white 3 TECU:
  +0.349 and +0.461 on the propagated geometry, +0.128 and +0.173 on the real specular points. Under
  error weighting the same days give +0.042 and +0.024, i.e. nothing.
- Thinning the real observations to the propagated density changes the answer by hundredths, so the
  drop is the geometry, not the sampling.
- On the four added days, H1* (the v1 setup gains more than the calibrated one) passes everywhere,
  H2* (error weighting removes the threshold) fails everywhere, and H4* (the layer height matters)
  passes everywhere; H3* and H5* pass on three of the four and fail on 11 May 2024, the storm day
  with Dst -406. The two original days were scored in 2.0.0 and keep their results.
- The simulator is optimistic by about eight times. Measured along real tracks the delay scatter is
  140 TECU at 2 dB and 105 at 12 dB against the simulator's 18 and 10, and the real waveform is twice
  as broad as the template (130 to 140 m against 70 m). All four estimators agree, so this is the
  data. `budget_measured` in `config/config.yaml` carries the measured values and
  `docs/budget_sources.md` explains them.
- Against a NeQuick-G truth the same fusion recovers 10 to 29 % of the ground error on the storm day,
  because a climatological truth has structure the thin shell cannot see. The conclusion is about the
  truth, not about the instrument.

## 2.0.0 - 2026-12-02

Review of 1.0.0 before sending it out. The headline of 1.0.0 (delay-based GNSS-R TEC is one to two
orders of magnitude too noisy for a ground-map fusion) does not survive it.

### Fixed
- Waveform noise (`ddm.py`): the standard deviation was `S / 10**(snr/20)`, treating the power SNR
  as an amplitude ratio, and `n_looks = 1000` was defined but not used. Noise is now speckle and
  thermal noise of a 1000-look average with the floor estimated from the first three bins. The old
  model overstated the noise 6 to 14 times between 14 and 4 dB.
- Peak, parabolic and centroid estimators are calibrated for the known offset between waveform
  maximum and specular delay; in 1.0.0 that constant was 92 to 96 % of their error at 14 dB.
- `estimator_error` ignored its `rng` argument; tables used 5 or 6 trials per cell (now 400).
- Inversion weights were `cos(elevation)**2`, giving low rays the most weight and zenith rays almost
  none; now `sin(elevation)**2`, divided by the stated variance when given. GNSS-R observations were
  weighted like ground ones whatever their error, which by itself produced the 1.0.0 "threshold".
- The real inversion was scored with the mean of per-latitude RMSEs (5.84 and 4.25 TECU); the
  pooled RMSE of the same maps is 6.55 and 4.65 TECU.
- Track ids (pandas 3 stores datetimes in microseconds) are computed unit-safely.
- The literature reference to Liu et al. was wrong in title and year and misdescribed the paper.

### Changed
- Fusion experiment rebuilt (`fusion.py`): 3D truth integrated along real rays (`truth3d.py`),
  reflected-minus-direct observable with both legs below the receiver, per-track biases or
  budget-based track errors, error-based weighting, paired realisations, geographic networks fixed
  in the config, scores inside and outside ground coverage. The 1.0.0 setup is reproducible with
  `--truth thinshell --observable v1 --track-bias none --weighting equal`.
- Inversion vectorised; supports a second pierce point, a scale factor and arbitrary bias groups.
- 1.0.0 outputs moved to `results/v1/`; the 1.0.0 web page (`index.html`) and figures that showed the
  invalid headline were removed.

### Added
- `budget.py` and `scripts/06_budget.py`: white error from the waveform simulator, track errors from
  waveform-shape mismatch, surface height and orbit, for three stated scenarios.
- `PREREGISTRATION.md` and `scripts/07_preregistration.py`.
- 38 tests on synthetic data (there were none).

## 1.0.0

Ground TEC pipeline, regional inversion, CYGNSS geometry, delay-waveform model, closed-loop fusion.
