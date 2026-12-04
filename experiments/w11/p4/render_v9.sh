#!/bin/bash
# V9 embodied matched pairs: render 4 presentation videos (record-then-render, P3 hdvideo) and tile them 2x2 at 1920x1080.
cd "$(dirname "$0")/../../.."
PY=/home/robin/Ruby/homeostasis-workspace/code/homeostasis/.venv/bin/python
R=experiments/w11/p4/runs; M=$R/media
for spec in "priv/privileged/prpl_counter_H_AA_cooking-future_A_Never_s100:V9_A_never" \
            "sens_distinct/sensor/prpl_counter_H_AA_cooking-future_A_ProbeMove_s100:V9_A_move" \
            "priv/privileged/prpl_counter_H_AA_cooking-future_B_Never_s100:V9_B_never" \
            "sens_distinct/sensor/prpl_counter_H_AA_cooking-future_B_ProbeMove_s100:V9_B_move"; do
  src=${spec%%:*}; name=${spec##*:}
  $PY experiments/w11/p3/hdvideo/render.py --trace $R/wp2/$src/trace.pkl --mode presentation --out $M/$name.mp4 > $M/$name.log 2>&1
done
cd $M
ffmpeg -y -loglevel error -i V9_A_never.mp4 -i V9_A_move.mp4 -i V9_B_never.mp4 -i V9_B_move.mp4 -filter_complex \
 "[0:v]scale=960:540,tpad=stop_mode=clone:stop_duration=60[a];[1:v]scale=960:540,tpad=stop_mode=clone:stop_duration=60[b];[2:v]scale=960:540,tpad=stop_mode=clone:stop_duration=60[c];[3:v]scale=960:540,tpad=stop_mode=clone:stop_duration=60[d];[a][b]hstack[top];[c][d]hstack[bot];[top][bot]vstack,trim=duration=75,drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='future A · Never':x=12:y=12:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.6,drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='future A · same MOVE (sensor tier)':x=972:y=12:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.6,drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='future B · Never':x=12:y=552:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.6,drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='future B · same MOVE (sensor tier)':x=972:y=552:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.6[v]" \
 -map "[v]" -c:v libx264 -preset slow -crf 18 -r 30 -pix_fmt yuv420p -movflags +faststart V9_matched_pairs_grid.mp4
