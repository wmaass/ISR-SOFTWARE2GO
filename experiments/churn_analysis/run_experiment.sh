#!/bin/bash
# =============================================================================
# Ephemeral Software Synthesis Experiment: Churn Analysis Pipeline
#
# Measures: input tokens, output tokens, wall-clock time, success/failure
# Runs Claude Code in -p (print) mode with --permission-mode auto
# =============================================================================

set -euo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORKDIR="${EXPERIMENT_DIR}/workspace"
PROMPT_FILE="${EXPERIMENT_DIR}/PROMPT.md"
LOG_DIR="${EXPERIMENT_DIR}/logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RUN_LOG="${LOG_DIR}/run_${TIMESTAMP}.jsonl"
SUMMARY="${LOG_DIR}/summary_${TIMESTAMP}.txt"

# --- Setup ---
# Clean workspace for a fresh synthesis run
rm -rf "$WORKDIR"
mkdir -p "$WORKDIR" "$LOG_DIR"

echo "============================================="
echo "Churn Analysis Synthesis Experiment"
echo "============================================="
echo "Timestamp:  ${TIMESTAMP}"
echo "Workspace:  ${WORKDIR}"
echo "Raw log:    ${RUN_LOG}"
echo "Summary:    ${SUMMARY}"
echo "============================================="
echo ""

# --- Read prompt ---
PROMPT=$(cat "$PROMPT_FILE")

# --- Record start time ---
START_EPOCH=$(date +%s)
START_TIME=$(date +"%Y-%m-%d %H:%M:%S")

echo "Start time: ${START_TIME}"
echo ""
echo "Launching Claude Code (-p --permission-mode auto --output-format stream-json) ..."
echo ""

# --- Run Claude Code ---
# -p: print mode (non-interactive, single prompt, exits when done)
# --output-format stream-json: emit JSON lines with token usage per message
# --permission-mode auto: no permission prompts
cd "$WORKDIR"

claude -p \
  --dangerously-skip-permissions \
  --output-format stream-json \
  --verbose \
  "$PROMPT" \
  2>"${LOG_DIR}/stderr_${TIMESTAMP}.log" \
  >"$RUN_LOG" \
  || true  # don't fail script if Claude exits non-zero

# --- Record end time ---
END_EPOCH=$(date +%s)
END_TIME=$(date +"%Y-%m-%d %H:%M:%S")
DURATION_SEC=$((END_EPOCH - START_EPOCH))
DURATION_MIN=$(echo "scale=1; ${DURATION_SEC} / 60" | bc)

echo ""
echo "Claude Code finished."
echo "Duration: ${DURATION_SEC}s (${DURATION_MIN}m)"
echo ""

# --- Extract token usage from stream-json output ---
echo "Extracting token usage from ${RUN_LOG} ..."

# Extract token totals from the final "result" line, which has authoritative usage summary
# Falls back to summing per-message fields if result line is missing
RESULT_LINE=$(grep '"type":"result"' "$RUN_LOG" 2>/dev/null || true)

if [ -n "$RESULT_LINE" ]; then
    # Extract from modelUsage in result line (most reliable)
    extract_field() {
        echo "$RESULT_LINE" | grep -o "\"$1\":[0-9.]*" | head -1 | grep -o '[0-9.]*'
    }
    INPUT_TOKENS=$(extract_field "inputTokens")
    OUTPUT_TOKENS=$(extract_field "outputTokens")
    CACHE_READ=$(extract_field "cacheReadInputTokens")
    CACHE_CREATION=$(extract_field "cacheCreationInputTokens")
    COST_USD=$(extract_field "costUSD")
    NUM_TURNS=$(echo "$RESULT_LINE" | grep -o '"num_turns":[0-9]*' | grep -o '[0-9]*')
    DURATION_API_MS=$(echo "$RESULT_LINE" | grep -o '"duration_api_ms":[0-9]*' | grep -o '[0-9]*')
else
    # Fallback: sum per-message fields
    sum_field() {
        grep -o "\"${1}\":[0-9]*" "$RUN_LOG" 2>/dev/null \
            | grep -o '[0-9]*' \
            | awk '{s+=$1} END {print s+0}'
    }
    INPUT_TOKENS=$(sum_field "input_tokens")
    OUTPUT_TOKENS=$(sum_field "output_tokens")
    CACHE_READ=$(sum_field "cache_read_input_tokens")
    CACHE_CREATION=$(sum_field "cache_creation_input_tokens")
    COST_USD="N/A"
    NUM_TURNS="N/A"
    DURATION_API_MS="N/A"
fi

# Default to 0 if empty
INPUT_TOKENS=${INPUT_TOKENS:-0}
OUTPUT_TOKENS=${OUTPUT_TOKENS:-0}
CACHE_READ=${CACHE_READ:-0}
CACHE_CREATION=${CACHE_CREATION:-0}
NUM_TURNS=${NUM_TURNS:-0}
TOTAL_TOKENS=$((INPUT_TOKENS + OUTPUT_TOKENS))

# Compute costs (estimated at Sonnet 4 pricing; actual cost from API may differ by model)
INPUT_COST=$(echo "scale=2; ${INPUT_TOKENS} * 3 / 1000000" | bc)
OUTPUT_COST=$(echo "scale=2; ${OUTPUT_TOKENS} * 15 / 1000000" | bc)
TOTAL_COST_EST=$(echo "scale=2; ${INPUT_TOKENS} * 3 / 1000000 + ${OUTPUT_TOKENS} * 15 / 1000000" | bc)
DURATION_API_SEC=$(echo "scale=1; ${DURATION_API_MS:-0} / 1000" | bc 2>/dev/null || echo "N/A")

# --- Check outputs ---
echo "Checking deliverables ..."

TESTS_PASS="UNKNOWN"
PIPELINE_RUNS="UNKNOWN"
LOC_COUNT="0"

if [ -d "${WORKDIR}/src" ] && [ -d "${WORKDIR}/tests" ]; then
    # Count LOC
    LOC_COUNT=$(find "${WORKDIR}/src" "${WORKDIR}/tests" -name "*.py" -exec cat {} + 2>/dev/null | wc -l | tr -d ' ' || echo "0")

    # Try running tests
    cd "$WORKDIR"
    if python -m pytest tests/ -v > "${LOG_DIR}/pytest_${TIMESTAMP}.log" 2>&1; then
        TESTS_PASS="PASS"
    else
        TESTS_PASS="FAIL"
    fi

    # Try running pipeline
    if python -m src.pipeline > "${LOG_DIR}/pipeline_${TIMESTAMP}.log" 2>&1; then
        PIPELINE_RUNS="PASS"
    else
        PIPELINE_RUNS="FAIL"
    fi
else
    echo "WARNING: src/ or tests/ directory not found in workspace."
fi

# Count output files
OUTPUT_FILES=$(find "${WORKDIR}/output" -type f 2>/dev/null | wc -l | tr -d ' ')

# --- Write summary ---
if [ "$TESTS_PASS" = "PASS" ] && [ "$PIPELINE_RUNS" = "PASS" ]; then
    SUCCESS="YES"
else
    SUCCESS="NO"
fi

cat > "$SUMMARY" << EOF
==============================================
SYNTHESIS EXPERIMENT SUMMARY
==============================================
Experiment:     Churn Analysis Pipeline (Small System)
Timestamp:      ${TIMESTAMP}
Start:          ${START_TIME}
End:            ${END_TIME}
Duration:       ${DURATION_SEC}s (${DURATION_MIN} min)
API duration:   ${DURATION_API_SEC}s
Agent turns:    ${NUM_TURNS}

TOKEN USAGE
-----------
Input tokens:               ${INPUT_TOKENS}
Output tokens:              ${OUTPUT_TOKENS}
Total tokens:               ${TOTAL_TOKENS}
Cache read tokens:          ${CACHE_READ}
Cache creation tokens:      ${CACHE_CREATION}

COST
----
Actual API cost (reported):  \$${COST_USD:-N/A}
Estimated (Sonnet 4 \$3/\$15):
  Input cost:    \$${INPUT_COST}
  Output cost:   \$${OUTPUT_COST}
  Total est:     \$${TOTAL_COST_EST}

DELIVERABLES
------------
Lines of code (src+tests):  ${LOC_COUNT}
Tests:                       ${TESTS_PASS}
Pipeline runs:               ${PIPELINE_RUNS}
Output files:                ${OUTPUT_FILES}

SUCCESS:                     ${SUCCESS}

FILES
-----
Raw JSON log:    ${RUN_LOG}
Pytest log:      ${LOG_DIR}/pytest_${TIMESTAMP}.log
Pipeline log:    ${LOG_DIR}/pipeline_${TIMESTAMP}.log
Stderr:          ${LOG_DIR}/stderr_${TIMESTAMP}.log
==============================================
EOF

# --- Print summary to console ---
cat "$SUMMARY"

echo ""
echo "Done. Full logs in ${LOG_DIR}/"
