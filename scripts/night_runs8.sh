#!/bin/sh
# Eighth overnight batch: cross-dataset validation on TON-IoT (UNSW Canberra).
# Same scenario schedule/intensities as CICIoT x3 but with TON-IoT detector quality.
# Covers all main policies + ablations, 20 seeds (2-6, 27-41).
#   caffeinate -i sh scripts/night_runs8.sh > artifacts/night-runs8.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
TONOT=configs/ids-place-smokescreen-tonot-x3.json
SEEDS="2 3 4 5 6 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41"

step() { echo; echo "=== $1 ($(date '+%H:%M'))"; }

# --- A. Main table: core policies on base scenario ---
step "A. TON-IoT base, all policies, 20 seeds"
python scripts/smokescreen_ifogsim.py --config $TONOT \
  --seeds $SEEDS \
  --policies ps-anneal-alerts value-greedy-alerts greedy-v2 fog-qiea sa-toca ps-anneal-oracle-value \
  --workers 2 --resume --output artifacts/tonot-ifogsim

# --- B. Ablations on base ---
step "B. TON-IoT base, ablations, 20 seeds"
python scripts/smokescreen_ifogsim.py --config $TONOT \
  --seeds $SEEDS \
  --policies ps-anneal-alerts ps-anneal-alerts@no_prune=1 ps-anneal-alerts@no_repair=1 ps-anneal-uniform \
  --workers 2 --resume --output artifacts/tonot-ifogsim

# --- C. Condition variants ---
step "C. TON-IoT condition variants, 20 seeds"
for V in load-x5 extract-1us; do
  step "  variant=$V"
  python scripts/smokescreen_ifogsim.py --config $TONOT --variant $V \
    --seeds $SEEDS \
    --policies ps-anneal-alerts value-greedy-alerts greedy-v2 fog-qiea sa-toca ps-anneal-oracle-value \
    --workers 2 --resume --output artifacts/tonot-ifogsim
done

# --- D. Budget sensitivity ---
step "D. TON-IoT budget 10ms, 20 seeds"
python scripts/smokescreen_ifogsim.py --config $TONOT \
  --seeds $SEEDS \
  --policies ps-anneal-alerts@budget_ms=10 \
  --workers 2 --resume --output artifacts/tonot-ifogsim

step "done"
