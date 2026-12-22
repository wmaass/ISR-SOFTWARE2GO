#!/bin/bash
# =============================================================================
# Ephemeral Software Synthesis Experiment: Churn Analysis Pipeline (Small Tier)
#
# Option 2 (target artefact as intent expression):
#   The agent receives an example churn analysis report and a data schema,
#   and must build a system that produces it.  No module names, function
#   signatures, or architectural prescription.
#
# Two-phase evaluation:
#   Phase 1 (synthesis loop) — can the agent's system run at all?
#     Discover the entry point, run it, feed errors back on failure.
#   Phase 2 (structural scoring) — does the output match the target artefact?
#     The real Telco dataset is placed at data/customers.csv before synthesis.
#     After synthesis, clean output, rerun the system, and score the report
#     structurally using eval/score_report.py.
# =============================================================================

set -euo pipefail

MAX_ATTEMPTS=5
EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORKDIR="${EXPERIMENT_DIR}/workspace"
PROMPT_FILE="${EXPERIMENT_DIR}/PROMPT.md"
EVAL_DIR="${EXPERIMENT_DIR}/eval"
EVAL_CSV="${EVAL_DIR}/telco_churn_eval.csv"
SCORE_SCRIPT="${EVAL_DIR}/score_report.py"
LOG_DIR="${EXPERIMENT_DIR}/logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
SUMMARY="${LOG_DIR}/summary_${TIMESTAMP}.txt"
VENV_DIR="${EXPERIMENT_DIR}/.venv"

# --- Paper estimates (Table 2: Small — Churn Analysis) ---
EST_TASKS=8
EST_TOTAL_COST=61
EST_TOTAL_TOKENS=7200000
EST_INPUT_TOKENS=3888000   # 54% of total
EST_OUTPUT_TOKENS=3312000  # 46% of total

# --- Pre-flight checks ---
if [ ! -f "$EVAL_CSV" ]; then
    echo "ERROR: Held-out evaluation CSV not found: ${EVAL_CSV}" >&2
    exit 1
fi
if [ ! -f "$SCORE_SCRIPT" ]; then
    echo "ERROR: Scoring script not found: ${SCORE_SCRIPT}" >&2
    exit 1
fi

# --- Setup: venv ---
if [ ! -f "${VENV_DIR}/bin/python" ]; then
    echo "Creating Python venv with dependencies ..."
    python3 -m venv "$VENV_DIR"
    "${VENV_DIR}/bin/pip" install --quiet pandas matplotlib numpy seaborn scikit-learn pytest
fi
PYTHON="${VENV_DIR}/bin/python"
echo "Using Python: $("$PYTHON" --version)"

# --- Setup: clean workspace ---
rm -rf "$WORKDIR"
mkdir -p "$WORKDIR" "$LOG_DIR"

echo ""
echo "============================================="
echo "Churn Analysis — Option 2 Synthesis (Small)"
echo "============================================="
echo "Timestamp:     ${TIMESTAMP}"
echo "Max attempts:  ${MAX_ATTEMPTS}"
echo "Workspace:     ${WORKDIR}"
echo "Eval CSV:      ${EVAL_CSV}"
echo "============================================="
echo ""

# --- Place dataset in workspace ---
# The prompt says the data is at data/customers.csv. This is the real IBM Telco
# dataset, not synthetic. The agent reads it directly.
mkdir -p "${WORKDIR}/data"
cp "$EVAL_CSV" "${WORKDIR}/data/customers.csv"
echo "Dataset placed at data/customers.csv (${EVAL_CSV})"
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

        TOTAL_INPUT=$((TOTAL_INPUT + ${inp%.*}))
        TOTAL_OUTPUT=$((TOTAL_OUTPUT + ${out%.*}))
        TOTAL_CACHE_READ=$((TOTAL_CACHE_READ + ${cr%.*}))
        TOTAL_CACHE_CREATION=$((TOTAL_CACHE_CREATION + ${cc%.*}))
        TOTAL_COST_API=$(echo "$TOTAL_COST_API + $cost" | bc)
        TOTAL_TURNS=$((TOTAL_TURNS + ${turns:-0}))
        TOTAL_DURATION_API_MS=$((TOTAL_DURATION_API_MS + ${dur:-0}))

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

# =============================================================================
# ENTRY POINT DISCOVERY
# =============================================================================
discover_entry() {
    cd "$WORKDIR"
    local entry=""

    # 1. __main__.py in a package
    local main_files
    main_files=$(find . -name "__main__.py" -not -path "./.venv/*" 2>/dev/null || true)
    if [ -n "$main_files" ]; then
        local pkg_dir
        pkg_dir=$(dirname "$(echo "$main_files" | head -1)")
        pkg_dir=${pkg_dir#./}
        if [ "$pkg_dir" = "." ]; then
            entry="__main__.py"
        else
            entry="$pkg_dir"
        fi
        echo "$entry"
        return 0
    fi

    # 2. Files with CLI argument parsing
    local cli_files
    cli_files=$(grep -rl "sys\.argv\|argparse\|ArgumentParser\|if __name__" --include="*.py" . 2>/dev/null \
        | grep -v ".venv" | grep -v "__pycache__" | grep -v "test_" || true)
    if [ -n "$cli_files" ]; then
        for name in main.py cli.py pipeline.py churn.py churn_analysis.py run.py app.py; do
            if echo "$cli_files" | grep -q "$name"; then
                entry=$(echo "$cli_files" | grep "$name" | head -1)
                entry=${entry#./}
                echo "$entry"
                return 0
            fi
        done
        entry=$(echo "$cli_files" | head -1)
        entry=${entry#./}
        echo "$entry"
        return 0
    fi

    # 3. Common entry-point names
    for name in main.py pipeline.py churn.py churn_analysis.py run.py cli.py app.py; do
        local found
        found=$(find . -name "$name" -not -path "./.venv/*" -not -path "./__pycache__/*" 2>/dev/null | head -1 || true)
        if [ -n "$found" ]; then
            entry=${found#./}
            echo "$entry"
            return 0
        fi
    done

    # 4. Any non-test .py file
    local py_files
    py_files=$(find . -name "*.py" -not -path "./.venv/*" -not -path "./__pycache__/*" \
        -not -name "test_*" -not -name "*_test.py" -not -name "conftest.py" \
        -not -name "__init__.py" 2>/dev/null || true)
    if [ -n "$py_files" ]; then
        entry=$(echo "$py_files" | head -1)
        entry=${entry#./}
        echo "$entry"
        return 0
    fi

    echo ""
    return 1
}

# Run the entry point.  Executes directly (no eval) to avoid quoting issues.
run_entry() {
    local entry="$1"
    local outfile="$2"
    shift 2
    local extra_args="$*"

    if [ -d "$entry" ]; then
        local module_name
        module_name=$(echo "$entry" | tr '/' '.')
        echo "  Running: $PYTHON -m $module_name $extra_args"
        "$PYTHON" -m "$module_name" $extra_args > "$outfile" 2>&1
        return $?
    fi

    if echo "$entry" | grep -q "__main__.py"; then
        local pkg
        pkg=$(dirname "$entry" | tr '/' '.')
        if [ "$pkg" = "." ]; then
            echo "  Running: $PYTHON __main__.py $extra_args"
            "$PYTHON" "__main__.py" $extra_args > "$outfile" 2>&1
        else
            echo "  Running: $PYTHON -m $pkg $extra_args"
            "$PYTHON" -m "$pkg" $extra_args > "$outfile" 2>&1
        fi
        return $?
    fi

    echo "  Running: $PYTHON $entry $extra_args"
    "$PYTHON" "$entry" $extra_args > "$outfile" 2>&1
    return $?
}

# =============================================================================
# PHASE 1: EVALUATE — can the system run?
# =============================================================================
evaluate() {
    local attempt=$1
    local error_log="${LOG_DIR}/errors_${TIMESTAMP}_attempt${attempt}.txt"
    local run_output="${LOG_DIR}/phase1_output_${TIMESTAMP}_attempt${attempt}.txt"
    local errors=""

    cd "$WORKDIR"

    # Discover entry point
    local entry
    entry=$(discover_entry)
    if [ -z "$entry" ]; then
        errors="DISCOVERY ERROR: No Python entry point found in workspace.\n"
        errors="${errors}Files present:\n$(find . -name '*.py' -not -path './.venv/*' 2>/dev/null || echo '(none)')\n"
        printf "%b" "$errors" > "$error_log"
        echo "  FAIL: No entry point found"
        return 1
    fi
    echo "  Entry point: ${entry}"

    # Run the system
    if run_entry "$entry" "$run_output"; then
        echo "  Phase 1: PASS (system runs)"

        # Check for output files
        if [ -d "output" ]; then
            local n_outputs
            n_outputs=$(find output -type f 2>/dev/null | wc -l | tr -d ' ')
            echo "  Output files: ${n_outputs}"
        fi
    else
        echo "  Phase 1: FAIL (runtime error)"
        errors="RUNTIME ERROR running: $PYTHON $entry\n\n"
        errors="${errors}OUTPUT:\n$(tail -50 "$run_output")\n"
    fi

    # Also run any tests the agent created
    local test_files
    test_files=$(find . -name "test_*.py" -o -name "*_test.py" | grep -v ".venv" | grep -v "__pycache__" 2>/dev/null || true)
    if [ -n "$test_files" ]; then
        local test_log="${LOG_DIR}/tests_${TIMESTAMP}_attempt${attempt}.log"
        echo "  Running agent's tests ..."
        if "$PYTHON" -m pytest $test_files -v > "$test_log" 2>&1; then
            echo "  Tests: PASS"
        else
            echo "  Tests: FAIL"
            errors="${errors}AGENT TEST FAILURES:\n$(tail -30 "$test_log")\n\n"
        fi
    fi

    if [ -z "$errors" ]; then
        return 0
    else
        printf "%b" "$errors" > "$error_log"
        return 1
    fi
}

# =============================================================================
# MAIN SYNTHESIS LOOP
# =============================================================================

SUCCESS="NO"
ATTEMPT=0
PROMPT="$BASE_PROMPT"

while [ $ATTEMPT -lt $MAX_ATTEMPTS ]; do
    ATTEMPT=$((ATTEMPT + 1))

    run_claude $ATTEMPT "$PROMPT"

    echo "Evaluating attempt ${ATTEMPT} (Phase 1: smoke test) ..."
    if evaluate $ATTEMPT; then
        SUCCESS="YES"
        echo ""
        echo "Phase 1 SUCCESS on attempt ${ATTEMPT}."
        break
    fi

    if [ $ATTEMPT -lt $MAX_ATTEMPTS ]; then
        ERROR_FILE="${LOG_DIR}/errors_${TIMESTAMP}_attempt${ATTEMPT}.txt"
        if [ -f "$ERROR_FILE" ]; then
            ERROR_CONTEXT=$(cat "$ERROR_FILE")
        else
            ERROR_CONTEXT="Unknown errors."
        fi

        FILE_LIST=$(find "$WORKDIR" -name '*.py' -not -path '*/.venv/*' -not -path '*/__pycache__/*' 2>/dev/null | sort || echo "(no files)")

        PROMPT="You are working in the directory: ${WORKDIR}

The project has these Python files:
${FILE_LIST}

The previous build attempt FAILED with these errors:

${ERROR_CONTEXT}

IMPORTANT: The workspace has pandas, matplotlib, numpy, seaborn, scikit-learn, pytest available. Do NOT try to install packages.

Fix ALL errors. Only modify files that need fixing. The system must:
1. Read the customer dataset from data/customers.csv
2. Train and compare classification models
3. Produce a churn analysis report
The dataset is already at data/customers.csv — do not generate synthetic data."

        echo ""
        echo "Preparing fix prompt for attempt $((ATTEMPT + 1)) ..."
    fi
done

# =============================================================================
# PHASE 2: SCORING
#
# The agent built against the real Telco dataset (placed before synthesis).
# Clean output, rerun the system, and score the report structurally.
# =============================================================================

echo ""
echo "============================================="
echo "Phase 2: Structural evaluation"
echo "============================================="

ALPHA_IN="N/A"
SCORE_JSON=""

if [ "$SUCCESS" = "YES" ]; then
    cd "$WORKDIR"

    ENTRY=$(discover_entry)
    if [ -n "$ENTRY" ]; then
        # Clean previous output so we only find fresh output
        rm -rf output
        mkdir -p output

        PHASE2_OUTPUT="${LOG_DIR}/phase2_stdout_${TIMESTAMP}.txt"

        if run_entry "$ENTRY" "$PHASE2_OUTPUT"; then
            echo "System ran successfully."

            # Find the report file
            REPORT_FILE=""
            # Look in output/ first
            for pattern in "*report*" "*.txt"; do
                local_files=$(find output -name "$pattern" 2>/dev/null | grep -v "requirements" || true)
                if [ -n "$local_files" ]; then
                    REPORT_FILE=$(echo "$local_files" | head -1)
                    break
                fi
            done
            # Also check workspace root
            if [ -z "$REPORT_FILE" ]; then
                for pattern in "*report*" "*.txt"; do
                    local_files=$(find . -maxdepth 1 -name "$pattern" 2>/dev/null | grep -v "requirements" || true)
                    if [ -n "$local_files" ]; then
                        REPORT_FILE=$(echo "$local_files" | head -1)
                        REPORT_FILE=${REPORT_FILE#./}
                        break
                    fi
                done
            fi
            # Fall back to stdout
            if [ -z "$REPORT_FILE" ] && [ -s "$PHASE2_OUTPUT" ]; then
                REPORT_FILE="$PHASE2_OUTPUT"
                echo "No report file found; using stdout output."
            fi

            if [ -n "$REPORT_FILE" ]; then
                echo "Report file: ${REPORT_FILE}"
                cp "$REPORT_FILE" "${LOG_DIR}/held_out_report_${TIMESTAMP}.txt"

                # Score it
                echo ""
                SCORE_JSON=$("$PYTHON" "$SCORE_SCRIPT" "$REPORT_FILE" 2>&1 | tee /dev/stderr)
                echo "$SCORE_JSON" | python3 -c "import sys,json; json.dump(json.load(sys.stdin), open('${LOG_DIR}/score_${TIMESTAMP}.json','w'), indent=2)" 2>/dev/null || true

                ALPHA_IN=$(echo "$SCORE_JSON" | grep -o '"alpha_in": [0-9.]*' | grep -o '[0-9.]*' || echo "N/A")
                echo ""
                echo "alpha_in = ${ALPHA_IN}"
            else
                echo "WARNING: No report output found to score."
            fi
        else
            echo "FAIL: System crashed on held-out data."
            echo "Output:"
            tail -30 "$PHASE2_OUTPUT"
            ALPHA_IN="0 (crash)"
        fi
    else
        echo "ERROR: Could not rediscover entry point."
    fi
else
    echo "SKIPPED: Phase 1 did not succeed."
    ALPHA_IN="0 (no working system)"
fi

# =============================================================================
# FINAL MEASUREMENTS
# =============================================================================

END_EPOCH=$(date +%s)
END_TIME=$(date +"%Y-%m-%d %H:%M:%S")
DURATION_SEC=$((END_EPOCH - START_EPOCH))
DURATION_MIN=$(echo "scale=1; ${DURATION_SEC} / 60" | bc)
DURATION_API_SEC=$(echo "scale=1; ${TOTAL_DURATION_API_MS} / 1000" | bc 2>/dev/null || echo "N/A")

cd "$WORKDIR"
LOC_COUNT=$(find . -name "*.py" -not -path "./.venv/*" -not -path "./__pycache__/*" -exec cat {} + 2>/dev/null | wc -l | tr -d ' ' || echo "0")
PY_FILES=$(find . -name "*.py" -not -path "./.venv/*" -not -path "./__pycache__/*" 2>/dev/null | sort || echo "(none)")
OUTPUT_FILES=$(find output -type f 2>/dev/null | wc -l | tr -d ' ' || echo "0")

REAL_INPUT=$((TOTAL_INPUT + TOTAL_CACHE_READ + TOTAL_CACHE_CREATION))
REAL_TOTAL=$((REAL_INPUT + TOTAL_OUTPUT))

SONNET_INPUT_COST=$(echo "scale=4; ${TOTAL_INPUT} * 3 / 1000000" | bc)
SONNET_CACHE_READ_COST=$(echo "scale=4; ${TOTAL_CACHE_READ} * 0.30 / 1000000" | bc)
SONNET_CACHE_CREATE_COST=$(echo "scale=4; ${TOTAL_CACHE_CREATION} * 3.75 / 1000000" | bc)
SONNET_OUTPUT_COST=$(echo "scale=4; ${TOTAL_OUTPUT} * 15 / 1000000" | bc)
SONNET_TOTAL_COST=$(echo "scale=2; $SONNET_INPUT_COST + $SONNET_CACHE_READ_COST + $SONNET_CACHE_CREATE_COST + $SONNET_OUTPUT_COST" | bc)

INPUT_RATIO=$(echo "scale=1; ${REAL_INPUT} * 100 / ${EST_INPUT_TOKENS}" | bc 2>/dev/null || echo "N/A")
OUTPUT_RATIO=$(echo "scale=1; ${TOTAL_OUTPUT} * 100 / ${EST_OUTPUT_TOKENS}" | bc 2>/dev/null || echo "N/A")
TOTAL_RATIO=$(echo "scale=1; ${REAL_TOTAL} * 100 / ${EST_TOTAL_TOKENS}" | bc 2>/dev/null || echo "N/A")
COST_RATIO=$(echo "scale=1; ${SONNET_TOTAL_COST} * 100 / ${EST_TOTAL_COST}" | bc 2>/dev/null || echo "N/A")

# =============================================================================
# SUMMARY
# =============================================================================

cat > "$SUMMARY" << ENDOFSUMMARY
================================================================
SYNTHESIS EXPERIMENT SUMMARY — Churn Analysis (Option 2, Small)
================================================================
Timestamp:      ${TIMESTAMP}
Start:          ${START_TIME}
End:            ${END_TIME}
Wall-clock:     ${DURATION_SEC}s (${DURATION_MIN} min)
API duration:   ${DURATION_API_SEC}s
Attempts:       ${ATTEMPT} / ${MAX_ATTEMPTS}
Total turns:    ${TOTAL_TURNS}
Phase 1:        ${SUCCESS}

ARCHITECTURE (agent decisions — not prescribed)
------------------------------------------------
Files created:
${PY_FILES}
Lines of code:  ${LOC_COUNT}
Output files:   ${OUTPUT_FILES}

PHASE 2: STRUCTURAL EVALUATION
-------------------------------
Dataset:        telco_churn_eval.csv (7,043 rows, 21 columns, IBM Telco)
alpha_in:       ${ALPHA_IN}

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
COMPARISON WITH TABLE 2 ESTIMATES (Small — Churn Analysis)
================================================================

                    Measured        Estimated       Measured/Est.
                    --------        ---------       -------------
Input tokens        ${REAL_INPUT}          ${EST_INPUT_TOKENS}       ${INPUT_RATIO}%
Output tokens       ${TOTAL_OUTPUT}          ${EST_OUTPUT_TOKENS}       ${OUTPUT_RATIO}%
Total tokens        ${REAL_TOTAL}          ${EST_TOTAL_TOKENS}       ${TOTAL_RATIO}%
Cost (Sonnet 4)     \$${SONNET_TOTAL_COST}            \$${EST_TOTAL_COST}            ${COST_RATIO}%

Table 2 parameters:
  Coding tasks:     ${EST_TASKS} (4 easy + 4 medium)
  Total cost est:   \$${EST_TOTAL_COST}
  Implied tokens:   ${EST_TOTAL_TOKENS} (at \$8.52/M blended rate)

================================================================

LOG FILES
---------
$(ls -1 "${LOG_DIR}"/*_${TIMESTAMP}* 2>/dev/null | sed 's/^/  /')
================================================================
ENDOFSUMMARY

cat "$SUMMARY"

echo ""
echo "Done. Summary saved to ${SUMMARY}"
