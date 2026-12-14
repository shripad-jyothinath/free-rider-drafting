#!/bin/bash
# Main evaluation on prompts 0..7 of GSM8K, HumanEval and WikiText-2 summarisation (disjoint from calibration, offset 100).
# AR reference, the byte-aware adaptive policy under each canvas rule, and static draft counts.
cd "$(dirname "$0")"
export OMP_WAIT_POLICY=active OMP_PROC_BIND=true OMP_PLACES="{0},{2},{4},{6},{8},{9},{10},{11}"
PY=${PY:-$HOME/.local/share/tern-engine/venv/bin/python}
run() { $PY frd.py --n 8 --offset 0 --maxnew 160 "$@" 2>&1 | grep --line-buffered -v -i warn; }
run --ar 1 --tag ar
for cfg in "1 0" "2 1" "0 0" "2 2"; do set -- $cfg
  run --mode $1 --B $2 --nd 7 --policy dink --tag dink_m$1b$2
done
for nd in 7 2 1 3 4; do                      # static draft counts: natural and free-rider at every m
  for cfg in "1 0" "0 0"; do set -- $cfg
    run --mode $1 --B $2 --nd $nd --tag st_m$1b$2_nd$nd
  done
done
for cfg in "2 1" "2 2"; do set -- $cfg        # budgeted free-rider at the released m=7 and at m=2
  run --mode $1 --B $2 --nd 7 --tag st_m$1b$2_nd7
  run --mode $1 --B $2 --nd 2 --tag st_m$1b$2_nd2
done
echo GRID_DONE
