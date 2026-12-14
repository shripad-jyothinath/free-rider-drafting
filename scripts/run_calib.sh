#!/bin/bash
# Calibration runs on held-out prompts (offset 100): static ND=7, all canvas routing modes. Feeds calib.py.
cd "$(dirname "$0")"
export OMP_WAIT_POLICY=active OMP_PROC_BIND=true OMP_PLACES="{0},{2},{4},{6},{8},{9},{10},{11}"
PY=${PY:-$HOME/.local/share/tern-engine/venv/bin/python}
for cfg in "0 0" "1 0" "2 1" "2 2"; do set -- $cfg
  $PY frd.py --mode $1 --B $2 --nd 7 --n 6 --offset 100 --maxnew 160 --tag calib_m$1b$2 2>&1 | grep --line-buffered -v -i warn
done
echo CALIB_DONE
