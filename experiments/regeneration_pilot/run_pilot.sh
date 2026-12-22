#!/bin/bash
# =============================================================================
# Regeneration pilot: rerun each reported experiment N times with the
# UNCHANGED prompt, harness and scoring script, pinned to the model of the
# reported runs (claude-opus-4-6[1m]). Tests whether fixed intent regenerates
# software that passes the same acceptance criteria, and how cost varies.
#
# Usage: ./run_pilot.sh [N]        (default N=5)
# =============================================================================
set -uo pipefail
N="${1:-5}"
MODEL='claude-opus-4-6[1m]'
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PILOT="${ROOT}/regeneration_pilot"
CASES="tiny_csv_analyzer churn_analysis Online-Retail credit_analysis"
mkdir -p "${PILOT}/runs"

{
  echo "Pilot start:      $(date '+%Y-%m-%d %H:%M:%S')"
  echo "Runs per case:    ${N}"
  echo "Pinned model:     ${MODEL}"
  echo "Claude Code:      $(claude --version)"
  echo "Reported runs:    2026-03-30 (Claude Code version of that date)"
} > "${PILOT}/pilot_meta.txt"

# 1. Preserve the workspaces of the reported runs (harness deletes them).
for c in $CASES; do
  if [ ! -d "${ROOT}/${c}/workspace_reported_20260330" ]; then
    cp -a "${ROOT}/${c}/workspace" "${ROOT}/${c}/workspace_reported_20260330"
  fi
done

# 2. One sequential chain per case; chains run in parallel.
run_case() {
  local c="$1"
  for i in $(seq 1 "$N"); do
    local before
    before=$(ls "${ROOT}/${c}/logs"/summary_*.txt 2>/dev/null | sort | tail -1)
    echo "[$(date '+%H:%M:%S')] ${c} run ${i}/${N} start"
    ( cd "${ROOT}/${c}" && ANTHROPIC_MODEL="$MODEL" ./run_experiment.sh ) \
        > "${PILOT}/runs/${c}_run${i}.console.log" 2>&1
    local after
    after=$(ls "${ROOT}/${c}/logs"/summary_*.txt 2>/dev/null | sort | tail -1)
    local ts=""
    [ "$after" != "$before" ] && ts=$(basename "$after" .txt | sed 's/summary_//')
    local dest="${PILOT}/runs/${c}_run${i}_${ts:-NOSUMMARY}"
    mkdir -p "$dest"
    # keep generated code and outputs (not the copied input data)
    ( cd "${ROOT}/${c}/workspace" && find . -path ./data -prune -o -path ./.venv -prune -o -type f -print \
        | grep -v '__pycache__' | cpio -pdm "$dest" 2>/dev/null )
    echo "${c},${i},${ts}" >> "${PILOT}/runs/index.csv"
    echo "[$(date '+%H:%M:%S')] ${c} run ${i}/${N} done (summary ${ts:-missing})"
  done
}

for c in $CASES; do run_case "$c" & done
wait
echo "Pilot end:        $(date '+%Y-%m-%d %H:%M:%S')" >> "${PILOT}/pilot_meta.txt"
echo "ALL DONE"
