#!/bin/bash
# W11 P4: launch the WP1 replay matrix (2 appearances) and the WP2 sensor-tier matrix (2 appearances) in parallel.
cd "$(dirname "$0")/../../.."
PY=/home/robin/Ruby/homeostasis-workspace/code/homeostasis/.venv/bin/python
R=experiments/w11/p4/runs
C="H_AA:future_B:100,H_AA:future_A:100,H_AA:future_B:101,H_AA:future_A:101,H_AB:future_B:100,H_AB:future_A:100,H_AA:future_B:102"
for ap in lookalike distinct; do
  $PY experiments/w11/p4/obs_study.py --part timeline --out $R/tl_$ap --seeds 100,101 --hids H_AA,H_BB --appearance $ap > $R/tl_$ap.log 2>&1 &
done
$PY experiments/w11/p4/run_prpl_sensor_loop.py --out $R/wp2/sens_distinct --cases $C --tiers sensor --policies Never,ProbeMove --appearance distinct > $R/wp2/sens_distinct.log 2>&1 &
$PY experiments/w11/p4/run_prpl_sensor_loop.py --out $R/wp2/sens_lookalike --cases $C --tiers sensor --policies ProbeMove --appearance lookalike > $R/wp2/sens_lookalike.log 2>&1 &
wait
$PY experiments/w11/p4/wp2_controls.py --out $R/wp2_controls > $R/wp2_controls.log 2>&1
