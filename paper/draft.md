# What stops delay-based GNSS-R TEC from improving a ground ionosphere map?

One-page summary of version 2.1.0. Every number here is in `results/tables/`; the detail behind each
is in README.md.

## The question

Spaceborne GNSS reflectometry samples the ionosphere over oceans and deserts that ground networks do
not reach. Simulation studies, notably Liu et al. (2022) over the Arctic, show large gains when
GNSS-R slant TEC is fused with ground TEC, and they rest on coherent, carrier-phase measurements.
Almost all GNSS-R data in orbit is delay-based instead. Which part of a delay-based observation's
error budget decides whether it helps a ground map, and how much of the answer depends on choices a
closed-loop simulation can hide?

## What was done

Real ground RINEX 3 data (IGS, EUREF), real CODE final maps, real CYGNSS Level 1 v3.2 specular points
and delay-Doppler maps for two days (16 GB, 14 granules), and a three-dimensional Chapman-plus-
plasmasphere truth that the inversion does not share. An observing-system experiment over the
Mediterranean and North Africa, four ground networks fixed before the runs, four blocks (v1 setup;
relative TEC with per-track biases; calibrated TEC; calibrated TEC with the true layer height), five
paired noise realisations, six days from quiet to Kp 9. What the runs should show was written down
first, in PREREGISTRATION.md, with the deviations in the addendum.

## Findings

1. The delay estimate is not the bottleneck. Fitting the waveform shape gives 10 to 21 TECU per
   second against 117 to 920 in version 1.0.0. Peak picking stays at the quantisation limit of a
   451-TECU delay bin.
2. The simulator is optimistic by about eight times. Measured against the real maps, the along-track
   delay scatter is 140 TECU at 2 dB and 105 TECU at 12 dB, nearly flat in SNR and the same on both
   days; the simulator predicts 18 and 10. All four estimators agree, so it is the data. The real
   waveform is about twice as broad as the template (delay spread 130 to 140 m against 70 m).
3. The v1 headline gain was mostly geometry and weighting. With equal weights the fusion gains +0.349
   and +0.461 whole-domain on the propagated geometry, +0.128 and +0.173 on the real specular
   points. Under error weighting the same days give +0.042 and +0.024. Thinning the real observations
   to the propagated density changes the answer by hundredths, so it is the geometry, not the
   sampling.
4. On six days, H1* (the v1 setup gains more than the calibrated one) passes everywhere, H2* (error
   weighting removes the threshold) fails everywhere, H4* (the layer height matters) passes
   everywhere; H3* and H5* pass on three of the four added days and fail on 11 May 2024.
5. Against a NeQuick-G truth the same fusion recovers 10 to 29 % of the ground error on the storm
   day, because a climatological truth carries structure the thin shell cannot see. That says more
   about the truth than about the instrument, and is the reason the truth model is stated with every
   number.

## What it means

A delay-based measurement with a per-observation error near 100 TECU, averaging to about 33 TECU over
ten maps, sits at the no-gain end of the experiment: the calibrated setup gains 0.001 to 0.004
whole-domain at that noise level. So the term to control is not the estimator but the track-level
ones, above all the layer height the thin-shell inversion assumes. And the thing that would change
the answer is a truth with more structure than a rescaled CODE map, which is what the NeQuick-G runs
show.

## Limits

No delay-Doppler map is inverted to TEC; two days carry real geometry, six carry the propagated
geometry; one region; the truth inherits the horizontal structure of the CODE map.
