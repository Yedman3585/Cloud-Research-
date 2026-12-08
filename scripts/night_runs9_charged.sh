#!/bin/sh
# Charged decision time on a QUIET machine (Mac): close every other program first.
# Part 1 (measured, one worker) answers whether the ordering against SA-TOCA flips in shifted
# conditions; part 2 (fixed delays, machine independent) gives the break-even latency curve.
# Every step resumes.
#   caffeinate -i sh scripts/night_runs9_charged.sh > artifacts/night-runs9.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
X3=configs/ids-place-smokescreen-x3.json
SEEDS20="2 3 4 5 6 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41"
SEEDS5="2 3 4 5 6"
step() { echo; echo "=== $1 ($(date '+%H:%M'))"; }

OUT1=artifacts/charged-time-mac
mkdir -p "$OUT1"
{ git rev-parse HEAD; shasum -a 256 configs/ids-place-smokescreen-x3.json configs/sa-toca-*.json; \
  sysctl -n machdep.cpu.brand_string; sw_vers; } > "$OUT1/manifest.txt" 2>&1

step "A. x3, 20 seeds, measured decision time (1 worker)"
python scripts/smokescreen_ifogsim.py --config $X3 --seeds $SEEDS20 \
  --policies sa-toca ps-anneal-alerts ps-anneal-alerts-10ms qiea-ps \
  --decision-time measured --workers 1 --resume --output "$OUT1"

for V in load-x2 extract-1us drift; do
  step "B. $V, 5 seeds, measured decision time (1 worker)"
  python scripts/smokescreen_ifogsim.py --config $X3 --variant $V --seeds $SEEDS5 \
    --policies sa-toca sa-toca-own ps-anneal-alerts ps-anneal-alerts-10ms qiea-ps \
    --decision-time measured --workers 1 --resume --output "$OUT1"
done

OUT2=artifacts/breakeven-latency
mkdir -p "$OUT2"
cp "$OUT1/manifest.txt" "$OUT2/manifest.txt"
DT="0.002 0.005 0.01 0.02 0.035 0.05"

step "C. x3, 20 seeds, fixed delays"
python scripts/smokescreen_ifogsim.py --config $X3 --seeds $SEEDS20 --policies ps-anneal-alerts \
  --decision-time $DT --workers 2 --resume --output "$OUT2"

for V in load-x2 extract-1us drift; do
  step "D. $V, 5 seeds, fixed delays"
  python scripts/smokescreen_ifogsim.py --config $X3 --variant $V --seeds $SEEDS5 \
    --policies ps-anneal-alerts --decision-time $DT --workers 2 --resume --output "$OUT2"
done
step "done"
