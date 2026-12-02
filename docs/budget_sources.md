# Error-budget terms: sources and status

Every number in `config/config.yaml -> budget.scenarios` is listed here with the
source it comes from, or with an explicit statement that no source was found.
The three track terms are the ones this study set out to source: receiver orbit
radial error, surface height, and waveform template mismatch. The white-noise
term is measured inside this project (delay estimator on synthetic maps,
`ddm.estimator_error`) and is not sourced externally.

Scenarios named `assumed_*` keep the values used in v2.0.0 so the old budget can
still be reproduced. Scenario `sourced` uses the values below.

## Receiver orbit radial error

| value | 2.8 cm (1 sigma, radial) |
|---|---|
| source | Wang, C., Axelrad, P., et al., "Improved GPS-Based Single-Frequency Orbit Determination for the CYGNSS Spacecraft Using GipsyX", NAVIGATION 70(1), navi.565, 2023. https://doi.org/10.33012/navi.565 |
| quoted result | "a 1 sigma CYGNSS orbit accuracy of 2.8 cm radial, 2.4 cm cross-track, and 6 cm in-track is demonstrated" over more than 170 days per mission |
| used as | `orbit_radial_m: 0.028` |
| caveat | this project's geometry is generated from TLEs at their own epoch (see `geometry_day` in the config), not from precise orbits, so the realised orbit error here is larger than 2.8 cm. The budget term describes a mission-quality product, which is what the method would use operationally. |

## Surface height (mean sea surface + tide + waves)

The budget carries one surface-height term, taken as the quadrature sum of the
three components below. Each component is cited separately.

### Mean sea surface

| value | 5.7 cm (standard deviation of DTU21 minus an independent 5-year Sentinel-3A mean profile) |
|---|---|
| source | Andersen, O. B., et al., "The DTU21 global mean sea surface and first evaluation", Earth System Science Data 15, 4065-4081, 2023. https://doi.org/10.5194/essd-15-4065-2023 |
| quoted result | Section 4: "The standard deviations with the S3A mean profiles are 6.1, 5.7 and 8.1 cm respectively for the DTU15MSS, DTU21MSS and CLS15MSS" (Arctic test area) |
| used as | `mss_m: 0.057` |

### Ocean tide

| value | 1.53 cm (M2) and 0.88 cm (K1), deep-ocean vector RMS against TOPEX/Jason crossovers |
|---|---|
| source | FES2014 validation against the TP/J1/J2 crossover database, reported by the model authors (FES2014b, OSTST 2016 poster, CLS/LEGOS: https://meetings.aviso.altimetry.fr/fileadmin/user_upload/tx_ausyclsseminar/files/Poster_FES2014b_OSTST_2016.pdf); model description in Lyard, F. et al., "FES2014 global ocean tide atlas: design and performance", Ocean Science 17, 615-649, 2021, https://doi.org/10.5194/os-17-615-2021 |
| used as | `tide_m: 0.017` (quadrature of the two constituents) |
| caveat | open-ocean values. Shelf and coastal RMS are several times larger (6.44 cm for M2 on shelf seas in the same validation), and the study domain includes coastal Mediterranean water. |

### Waves (sea-state bias of the delay)

| value | 3 cm (assumed; see status) |
|---|---|
| status | **not sourced.** No published RMS for the delay sea-state bias at CYGNSS geometry was found. The literature establishes that the term exists and is sea-state dependent and cm-level (LGRS 2021, "Quantifying GNSS-R Delay Sea State Bias...", https://doi.org/10.1109/lgrs.2021.3112271; Frontiers in Earth Science 2021, https://doi.org/10.3389/feart.2021.720470), but gives no single number transferable to this configuration. The value stays at the v2.0.0 level and is flagged rather than dressed up. |
| used as | `wave_m: 0.030` |

Combined: `surface_height_m = sqrt(0.057^2 + 0.017^2 + 0.030^2) = 0.067` m.

## Waveform template mismatch

| value | `roughness_log_sigma: 0.3` in the `sourced` scenario; the measured case is `budget_measured` in `config/config.yaml` |
|---|---|
| status | **measured in the delay-Doppler validation.** The delay spread fitted to the mean normalised zero-Doppler waveform of the real maps is 130 to 140 m above 12 dB SNR (`results/tables/ddm_validation_summary.csv`), twice the 70 m the simulator assumes. Below 12 dB the mean waveform is too flat to identify a spread and the fit runs to the top of its grid, so only the high-SNR bins are used. Both were measured on all 14 granules (seven satellites on each of the two days). |

## The white term, measured on real maps

The simulator predicts an RMS delay error of 18 TECU at 2 dB and 10 TECU at 12 dB. The real maps give
more. Taking the lsfit delay along each track, removing a quadratic over 60 s windows and taking the
standard deviation of the residual, the median over seven satellites per day is 140 TECU at 2 dB
falling to 105 TECU at 12 dB, nearly flat in SNR and the same on both days
(`results/tables/ddm_scatter_by_snr.csv`). All four estimators give the same order of magnitude on
the same file (lsfit 215, parabolic 244, centroid 298, peak 291 TECU), so this is the data, not one
estimator.

The simulator is therefore optimistic by a factor of about 8 to 10 for a single observation. Two
things explain most of it and neither is a defect in the noise model: the real waveform is twice as
broad as the template, and the template mismatch moves the delay estimate from map to map along a
track. Both are consequences of the surface, not of the receiver. The consequence for the budget is
that the white term is a per-observation error of about 100 TECU, which averages down with the
number of maps but from a much higher starting point than the simulator suggested: ten maps give
about 33 TECU, not 3.

## Signal-to-noise and averaging

`snr_db` and `seconds_per_obs` are carried over from the v2.0.0 nominal scenario. the delay-Doppler validation measured the
SNR distribution of the real maps: over 2.7 million maps from four granules the median DDM SNR is
2.2 dB, the 5th to 95th percentile range is 0.5 to 8.7 dB, and the maximum is 27 dB. The 8 dB of the
`sourced` scenario is therefore near the top of the real distribution, not its middle.

## What the budget is for

The budget separates white error (averages down with more maps) from track error
(constant along a track, so averaging does not remove it). The sourced scenario
shows how much of the track term is genuinely known: the orbit and the mean
surface and tides are known to a few centimetres, the waveform-template term is now measured (twice
the assumed spread), and the sea-state term remains an assumption.
