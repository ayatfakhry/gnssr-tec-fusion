---
title: GNSS-R TEC fusion over the Mediterranean and North Africa
description: What a real delay-Doppler observation can contribute to a ground TEC map, and the error budget it would need
---

**Result.** A delay-based GNSS-R TEC observation from a CYGNSS-class 17-bin delay-Doppler map carries
about **100 TECU of white error**, not the 10 to 18 TECU a waveform simulator predicts: measured
against 2.7 million real maps, the along-track delay scatter is 140 TECU at 2 dB SNR and 105 TECU at
12 dB, nearly flat in SNR, and the real waveform is twice as broad as the simulated one. Ten maps
average that to about 33 TECU, which sits at the no-gain end of a fusion experiment run with real
ground data, real CODE maps and real CYGNSS specular points: over six days from quiet to Kp 9, the
calibrated fusion gains 0.001 to 0.004 of the ground-map RMSE, and on the storm day it loses ground.
The large gains reported for GNSS-R fusion in simulation come from equal weighting, from a
propagated rather than real geometry, and from a truth built by rescaling the map used for scoring.

![Fusion gain over the ground-only map against the white GNSS-R error per observation, on the two study days: once the observation error is realistic the gain collapses to zero.](results/figures/fig2_fusion_v2.png)

*Fusion gain over the ground-only map against the white GNSS-R error per observation, on the two study days: once the observation error is realistic the gain collapses to zero.*

![Delay error from a 17-bin map against SNR: the model fit reaches 10 TECU per second, peak picking stays at the 451-TECU delay bin.](results/figures/fig3_estimators_v2.png)

*Delay error from a 17-bin map against SNR: the model fit reaches 10 TECU per second, peak picking stays at the 451-TECU delay bin.*

![The ground-only inversion scored against CODE final maps through the day, 2.5 to 9.1 TECU RMSE, worst in the evening.](results/figures/fig4_diurnal.png)

*The ground-only inversion scored against CODE final maps through the day, 2.5 to 9.1 TECU RMSE, worst in the evening.*

![The waveform simulator against real maps: measured along-track delay scatter is 140 TECU at 2 dB and 105 at 12 dB, against the simulator's 18 and 10.](results/figures/fig5_ddm_validation.png)

*The waveform simulator against real maps: measured along-track delay scatter is 140 TECU at 2 dB and 105 at 12 dB, against the simulator's 18 and 10.*

[Full README, code, tables and pre-registration](https://github.com/ayatfakhry/gnssr-tec-fusion).
