#!/bin/sh
# v2 observing-system experiment, as fixed in PREREGISTRATION.md before any v2 run.
# REALISATIONS=5 sh scripts/run_fusion_sweep.sh gives a quick pass (about an hour);
# the default 20 takes a few hours on one core.
set -e
cd "$(dirname "$0")/.."
R="${REALISATIONS:-20}"
OUT=results/tables/fusion_v2_runs.csv
rm -f "$OUT"
for day in 2024-05-10 2024-05-05; do
  # A. v1 reproduction: thin-shell truth, reflected leg only, equal weights, no track biases
  python3 scripts/04_fusion.py --day $day --network all --truth thinshell --observable v1 \
      --track-bias none --weighting equal --white 1 3 10 30 100 --track 0 --realisations 5
  for net in all no_africa_mideast sparse6 sparse3; do
    # B. relative GNSS-R TEC: one bias per track estimated
    python3 scripts/04_fusion.py --day $day --network $net --track-bias estimate \
        --white 1 3 10 30 100 --track 0 30 --realisations $R
    # C. absolutely calibrated GNSS-R TEC with track errors, climatological layer height
    python3 scripts/04_fusion.py --day $day --network $net --track-bias none \
        --white 1 3 10 30 100 --track 0 10 30 --realisations $R
    # D. as C without track errors, but the inversion knows the true layer height (oracle)
    if [ "$day" = "2024-05-10" ]; then H=380; else H=320; fi
    python3 scripts/04_fusion.py --day $day --network $net --track-bias none --assumed-hmf2 $H \
        --white 1 3 10 30 100 --track 0 --realisations $R
  done
done
python3 scripts/05_figures.py
python3 scripts/07_preregistration.py
