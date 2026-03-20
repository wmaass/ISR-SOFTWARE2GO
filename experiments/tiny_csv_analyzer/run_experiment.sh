#!/bin/bash
# =============================================================================
# Ephemeral Software Synthesis Experiment: Tiny CSV Analyzer
#
# Iterative plan-build-evaluate loop:
#   1. Creates a venv with required dependencies
#   2. Claude Code synthesizes the system
#   3. Script evaluates (pytest + pipeline run) using the venv
#   4. If failed, feeds errors back to Claude Code for a fix pass
#   5. Repeats until success or MAX_ATTEMPTS exhausted
#   6. Aggregates tokens across all iterations (including cached tokens)
#   7. Compares measured tokens against Table 2 estimates
# =============================================================================

set -euo pipefail

MAX_ATTEMPTS=5
EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORKDIR="${EXPERIMENT_DIR}/workspace"
PROMPT_FILE="${EXPERIMENT_DIR}/PROMPT.md"
LOG_DIR="${EXPERIMENT_DIR}/logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
SUMMARY="${LOG_DIR}/summary_${TIMESTAMP}.txt"
VENV_DIR="${EXPERIMENT_DIR}/.venv"

# --- Paper estimates (Table 2: Tiny CSV Analyzer) ---
EST_TASKS=4
EST_COST_PER_TASK=3.50
EST_TOTAL_COST=24
EST_TOTAL_TOKENS=2800000
EST_INPUT_TOKENS=1512000
EST_OUTPUT_TOKENS=1288000

# --- Setup: venv ---
if [ ! -f "${VENV_DIR}/bin/python" ]; then
    echo "Creating Python venv with dependencies ..."
    python3 -m venv "$VENV_DIR"
    "${VENV_DIR}/bin/pip" install --quiet pytest matplotlib pandas numpy seaborn
fi
PYTHON="${VENV_DIR}/bin/python"
PYTEST="${VENV_DIR}/bin/pytest"
echo "Using Python: $($PYTHON --version)"

# --- Setup: clean workspace ---
rm -rf "$WORKDIR"
mkdir -p "$WORKDIR" "$LOG_DIR"

echo ""
echo "============================================="
echo "Tiny CSV Analyzer — Iterative Synthesis"
echo "============================================="
echo "Timestamp:     ${TIMESTAMP}"
echo "Max attempts:  ${MAX_ATTEMPTS}"
echo "Workspace:     ${WORKDIR}"
echo "============================================="
echo ""

# --- Read base prompt ---
BASE_PROMPT=$(cat "$PROMPT_FILE")

# --- Accumulators ---
TOTAL_INPUT=0
TOTAL_OUTPUT=0
TOTAL_CACHE_READ=0
TOTAL_CACHE_CREATION=0
TOTAL_COST_API="0"
TOTAL_TURNS=0
TOTAL_DURATION_API_MS=0

START_EPOCH=$(date +%s)
START_TIME=$(date +"%Y-%m-%d %H:%M:%S")

# --- Helper: extract numeric field from JSON string ---
extract_field() {
    echo "$1" | grep -o "\"$2\":[0-9.]*" | head -1 | grep -o '[0-9.]*' || echo "0"
}

# --- Helper: run Claude Code and capture tokens ---
run_claude() {
    local attempt=$1
    local prompt="$2"
    local run_log="${LOG_DIR}/run_${TIMESTAMP}_attempt${attempt}.jsonl"
    local stderr_log="${LOG_DIR}/stderr_${TIMESTAMP}_attempt${attempt}.log"

    echo "--- Attempt ${attempt}/${MAX_ATTEMPTS} ---"
    echo "Launching Claude Code ..."

    cd "$WORKDIR"
    claude -p \
        --dangerously-skip-permissions \
        --output-format stream-json \
        --verbose \
        "$prompt" \
        2>"$stderr_log" \
        >"$run_log" \
        || true

    # Extract tokens from result line
    local result_line
    result_line=$(grep '"type":"result"' "$run_log" 2>/dev/null || true)

    if [ -n "$result_line" ]; then
        local inp out cr cc cost turns dur
        inp=$(extract_field "$result_line" "inputTokens")
        out=$(extract_field "$result_line" "outputTokens")
        cr=$(extract_field "$result_line" "cacheReadInputTokens")
        cc=$(extract_field "$result_line" "cacheCreationInputTokens")
        cost=$(extract_field "$result_line" "costUSD")
        turns=$(echo "$result_line" | grep -o '"num_turns":[0-9]*' | grep -o '[0-9]*' || echo "0")
        dur=$(echo "$result_line" | grep -o '"duration_api_ms":[0-9]*' | grep -o '[0-9]*' || echo "0")

        # Accumulate (strip decimals for integer arithmetic where needed)
        TOTAL_INPUT=$((TOTAL_INPUT + ${inp%.*}))
        TOTAL_OUTPUT=$((TOTAL_OUTPUT + ${out%.*}))
        TOTAL_CACHE_READ=$((TOTAL_CACHE_READ + ${cr%.*}))
        TOTAL_CACHE_CREATION=$((TOTAL_CACHE_CREATION + ${cc%.*}))
        TOTAL_COST_API=$(echo "$TOTAL_COST_API + $cost" | bc)
        TOTAL_TURNS=$((TOTAL_TURNS + ${turns:-0}))
        TOTAL_DURATION_API_MS=$((TOTAL_DURATION_API_MS + ${dur:-0}))

        # Display per-attempt summary
        local real_input=$((${inp%.*} + ${cr%.*} + ${cc%.*}))
        echo "  Input (non-cached): ${inp}"
        echo "  Input (cache read): ${cr}"
        echo "  Input (cache create): ${cc}"
        echo "  Input (TOTAL):      ${real_input}"
        echo "  Output:             ${out}"
        echo "  Cost:               \$${cost}"
        echo "  Turns:              ${turns}"
    else
        echo "  WARNING: No result line found in ${run_log}"
        if [ -s "$stderr_log" ]; then
            echo "  Stderr: $(head -3 "$stderr_log")"
        fi
    fi
    echo ""
}

# --- Helper: evaluate deliverables using venv ---
evaluate() {
    local attempt=$1
    local pytest_log="${LOG_DIR}/pytest_${TIMESTAMP}_attempt${attempt}.log"
    local pipeline_log="${LOG_DIR}/pipeline_${TIMESTAMP}_attempt${attempt}.log"
    local errors=""

    cd "$WORKDIR"

    if [ ! -d "src" ] || [ ! -d "tests" ]; then
        echo "  FAIL: src/ or tests/ directory missing"
        errors="STRUCTURE ERROR: src/ or tests/ directory not found.\n"
        echo "$errors" > "${LOG_DIR}/errors_${TIMESTAMP}_attempt${attempt}.txt"
        return 1
    fi

    # Run tests using venv pytest
    if "$PYTHON" -m pytest tests/ -v > "$pytest_log" 2>&1; then
        echo "  pytest:   PASS"
    else
        echo "  pytest:   FAIL"
        errors="${errors}PYTEST FAILURES:\n$(tail -30 "$pytest_log")\n\n"
    fi

    # Run pipeline using venv python
    if "$PYTHON" -m src.pipeline > "$pipeline_log" 2>&1; then
        echo "  pipeline: PASS"
    else
        echo "  pipeline: FAIL"
        errors="${errors}PIPELINE ERRORS:\n$(tail -20 "$pipeline_log")\n\n"
    fi

    if [ -z "$errors" ]; then
        return 0
    else
        echo "$errors" > "${LOG_DIR}/errors_${TIMESTAMP}_attempt${attempt}.txt"
        return 1
    fi
}

# =============================================================================
# MAIN LOOP
# =============================================================================

SUCCESS="NO"
ATTEMPT=0
PROMPT="$BASE_PROMPT"

while [ $ATTEMPT -lt $MAX_ATTEMPTS ]; do
    ATTEMPT=$((ATTEMPT + 1))

    # --- BUILD ---
    run_claude $ATTEMPT "$PROMPT"

    # --- EVALUATE ---
    echo "Evaluating attempt ${ATTEMPT} ..."
    if evaluate $ATTEMPT; then
        SUCCESS="YES"
        echo ""
        echo "SUCCESS on attempt ${ATTEMPT}!"
        break
    fi

    # --- PLAN next iteration ---
    if [ $ATTEMPT -lt $MAX_ATTEMPTS ]; then
        ERROR_FILE="${LOG_DIR}/errors_${TIMESTAMP}_attempt${ATTEMPT}.txt"
        if [ -f "$ERROR_FILE" ]; then
            ERROR_CONTEXT=$(cat "$ERROR_FILE")
        else
            ERROR_CONTEXT="Unknown errors."
        fi

        # File listing for context
        FILE_LIST=$(find src tests -name '*.py' 2>/dev/null | sort || echo "(no files)")

        PROMPT="You are working in the directory: ${WORKDIR}

The project has these Python files:
${FILE_LIST}

The previous build attempt FAILED with these errors:

${ERROR_CONTEXT}

IMPORTANT: The evaluation environment uses a venv at ${VENV_DIR} with pandas, matplotlib, numpy, pytest installed. Your code only needs standard imports — do NOT try to install packages.

Fix ALL errors. Only modify files that need fixing. Then verify by running:
  ${PYTHON} -m pytest tests/ -v
  ${PYTHON} -m src.pipeline

Both commands must succeed."

        echo ""
        echo "Preparing fix prompt for attempt $((ATTEMPT + 1)) ..."
    fi
done

# =============================================================================
# FINAL MEASUREMENTS
# =============================================================================

END_EPOCH=$(date +%s)
END_TIME=$(date +"%Y-%m-%d %H:%M:%S")
DURATION_SEC=$((END_EPOCH - START_EPOCH))
DURATION_MIN=$(echo "scale=1; ${DURATION_SEC} / 60" | bc)
DURATION_API_SEC=$(echo "scale=1; ${TOTAL_DURATION_API_MS} / 1000" | bc 2>/dev/null || echo "N/A")

# LOC count
cd "$WORKDIR"
LOC_COUNT=$(find src tests -name "*.py" -exec cat {} + 2>/dev/null | wc -l | tr -d ' ' || echo "0")
OUTPUT_FILES=$(find output -type f 2>/dev/null | wc -l | tr -d ' ' || echo "0")

# --- Compute REAL token totals ---
# inputTokens from API = non-cached input only
# Real input tokens processed = inputTokens + cacheReadInputTokens + cacheCreationInputTokens
REAL_INPUT=$((TOTAL_INPUT + TOTAL_CACHE_READ + TOTAL_CACHE_CREATION))
REAL_TOTAL=$((REAL_INPUT + TOTAL_OUTPUT))

# Sonnet 4 cost estimate (cache_read at 90% discount = $0.30/M, cache_create at 1.25x = $3.75/M)
SONNET_INPUT_COST=$(echo "scale=4; ${TOTAL_INPUT} * 3 / 1000000" | bc)
SONNET_CACHE_READ_COST=$(echo "scale=4; ${TOTAL_CACHE_READ} * 0.30 / 1000000" | bc)
SONNET_CACHE_CREATE_COST=$(echo "scale=4; ${TOTAL_CACHE_CREATION} * 3.75 / 1000000" | bc)
SONNET_OUTPUT_COST=$(echo "scale=4; ${TOTAL_OUTPUT} * 15 / 1000000" | bc)
SONNET_TOTAL_COST=$(echo "scale=2; $SONNET_INPUT_COST + $SONNET_CACHE_READ_COST + $SONNET_CACHE_CREATE_COST + $SONNET_OUTPUT_COST" | bc)

# Comparison ratios
INPUT_RATIO=$(echo "scale=1; ${REAL_INPUT} * 100 / ${EST_INPUT_TOKENS}" | bc 2>/dev/null || echo "N/A")
OUTPUT_RATIO=$(echo "scale=1; ${TOTAL_OUTPUT} * 100 / ${EST_OUTPUT_TOKENS}" | bc 2>/dev/null || echo "N/A")
TOTAL_RATIO=$(echo "scale=1; ${REAL_TOTAL} * 100 / ${EST_TOTAL_TOKENS}" | bc 2>/dev/null || echo "N/A")
COST_RATIO=$(echo "scale=1; ${SONNET_TOTAL_COST} * 100 / ${EST_TOTAL_COST}" | bc 2>/dev/null || echo "N/A")

# =============================================================================
# SUMMARY
# =============================================================================

cat > "$SUMMARY" << ENDOFSUMMARY
================================================================
SYNTHESIS EXPERIMENT SUMMARY — Tiny CSV Analyzer
================================================================
Timestamp:      ${TIMESTAMP}
Start:          ${START_TIME}
End:            ${END_TIME}
Wall-clock:     ${DURATION_SEC}s (${DURATION_MIN} min)
API duration:   ${DURATION_API_SEC}s
Attempts:       ${ATTEMPT} / ${MAX_ATTEMPTS}
Total turns:    ${TOTAL_TURNS}
Success:        ${SUCCESS}

DELIVERABLES
------------
Lines of code:  ${LOC_COUNT}
Output files:   ${OUTPUT_FILES}

TOKEN USAGE (aggregated across all ${ATTEMPT} attempts)
-------------------------------------------------------
Input tokens (non-cached):  ${TOTAL_INPUT}
Cache read tokens:          ${TOTAL_CACHE_READ}
Cache creation tokens:      ${TOTAL_CACHE_CREATION}
REAL INPUT (sum of above):  ${REAL_INPUT}
Output tokens:              ${TOTAL_OUTPUT}
REAL TOTAL:                 ${REAL_TOTAL}

COST
----
Actual API cost (reported):       \$${TOTAL_COST_API}
Estimated at Sonnet 4 pricing:
  Non-cached input (\$3/M):       \$${SONNET_INPUT_COST}
  Cache read (\$0.30/M):          \$${SONNET_CACHE_READ_COST}
  Cache creation (\$3.75/M):      \$${SONNET_CACHE_CREATE_COST}
  Output (\$15/M):                \$${SONNET_OUTPUT_COST}
  TOTAL:                          \$${SONNET_TOTAL_COST}

================================================================
COMPARISON WITH TABLE 2 ESTIMATES (Tiny CSV Analyzer)
================================================================

                    Measured        Estimated       Measured/Est.
                    --------        ---------       -------------
Input tokens        ${REAL_INPUT}          ${EST_INPUT_TOKENS}       ${INPUT_RATIO}%
Output tokens       ${TOTAL_OUTPUT}          ${EST_OUTPUT_TOKENS}       ${OUTPUT_RATIO}%
Total tokens        ${REAL_TOTAL}          ${EST_TOTAL_TOKENS}       ${TOTAL_RATIO}%
Cost (Sonnet 4)     \$${SONNET_TOTAL_COST}            \$${EST_TOTAL_COST}            ${COST_RATIO}%

Table 2 parameters:
  Coding tasks:     ${EST_TASKS} (3 easy + 1 medium)
  Cost/task:        \$${EST_COST_PER_TASK}
  Implied tokens:   ${EST_TOTAL_TOKENS} (at \$8.52/M blended rate)

Interpretation:
  >100% = measured EXCEEDS estimate (table underestimates)
  <100% = measured BELOW estimate (table overestimates)
  Within 50-200% = reasonable given stated ±2-5x uncertainty

Note: "Real input" = non-cached + cache_read + cache_creation.
Claude Code uses prompt caching aggressively, so most input tokens
appear as cache_read (charged at \$0.30/M instead of \$3/M for Sonnet 4).
This makes the dollar cost much lower than the token count implies.
================================================================

LOG FILES
---------
$(ls -1 "${LOG_DIR}"/*_${TIMESTAMP}* 2>/dev/null | sed 's/^/  /')
================================================================
ENDOFSUMMARY

cat "$SUMMARY"

echo ""
echo "Done. Summary saved to ${SUMMARY}"
