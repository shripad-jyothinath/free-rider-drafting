#!/bin/bash
# wait for calibration, fit policy tables, then run the evaluation grid
cd "$(dirname "$0")"
until grep -q CALIB_DONE ../results/calib.log; do sleep 15; done
$HOME/.local/share/tern-engine/venv/bin/python calib.py > ../results/calib_fit.log 2>&1
./run_grid.sh > ../results/grid.log 2>&1
