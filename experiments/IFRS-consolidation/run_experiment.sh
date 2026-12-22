#!/bin/bash
# =============================================================================
# Ephemeral Software Synthesis Experiment: IFRS Consolidation (XL Tier)
#
# Option 2 (target artefact as intent expression):
#   The agent receives multi-subsidiary trial balances, intercompany logs,
#   exchange rates, lease and goodwill data, and an example consolidated
#   financial statement. It must apply IAS 21, IFRS 10, IAS 36, IFRS 16.
#
# Two-phase evaluation:
#   Phase 1 (synthesis loop) — can the agent's system run?
#   Phase 2 (structural + computational scoring) — does the output match
#     the target artefact, and do the numbers agree with ground truth?
# =============================================================================

set -euo pipefail

MAX_ATTEMPTS=5
EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORKDIR="${EXPERIMENT_DIR}/workspace"
PROMPT_FILE="${EXPERIMENT_DIR}/PROMPT.md"
EVAL_DIR="${EXPERIMENT_DIR}/eval"
GT_CSV="${EVAL_DIR}/ground_truth.csv"
GT_TXT="${EVAL_DIR}/ground_truth.txt"
LOG_DIR="${EXPERIMENT_DIR}/logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
SUMMARY="${LOG_DIR}/summary_${TIMESTAMP}.txt"
VENV_DIR="${EXPERIMENT_DIR}/.venv"
DATA_DIR="${EXPERIMENT_DIR}/data"

# --- Paper estimates (Table 2: XL / IFRS tier) ---
EST_TASKS=50
EST_TOTAL_COST=640
EST_TOTAL_TOKENS=75000000
EST_INPUT_TOKENS=40500000
EST_OUTPUT_TOKENS=34500000

# --- Pre-flight checks ---
for f in trial_balances.csv intercompany.csv exchange_rates.csv leases.csv goodwill.csv company_info.csv; do
    if [ ! -f "${DATA_DIR}/${f}" ]; then
        echo "ERROR: ${f} not found. Run ./generate_data.sh first." >&2
        exit 1
    fi
done
if [ ! -f "$GT_CSV" ]; then
    echo "ERROR: Ground truth not found. Run ./generate_data.sh first." >&2
    exit 1
fi

# --- Setup: venv ---
if [ ! -f "${VENV_DIR}/bin/python" ]; then
    echo "Creating Python venv ..."
    python3 -m venv "$VENV_DIR"
    "${VENV_DIR}/bin/pip" install --quiet pandas numpy pytest
fi
PYTHON="${VENV_DIR}/bin/python"
echo "Using Python: $("$PYTHON" --version)"

# --- Setup: clean workspace ---
rm -rf "$WORKDIR"
mkdir -p "$WORKDIR" "$LOG_DIR"

# Place all data files in workspace
mkdir -p "${WORKDIR}/data"
for f in "${DATA_DIR}"/*.csv; do
    cp "$f" "${WORKDIR}/data/"
done
echo "Data files placed in workspace/data/"

echo ""
echo "============================================="
echo "IFRS Consolidation — Synthesis (XL Tier)"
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

extract_field() {
    echo "$1" | grep -o "\"$2\":[0-9.]*" | head -1 | grep -o '[0-9.]*' || echo "0"
}

run_claude() {
    local attempt=$1
    local prompt="$2"
    local run_log="${LOG_DIR}/run_${TIMESTAMP}_attempt${attempt}.jsonl"
    local stderr_log="${LOG_DIR}/stderr_${TIMESTAMP}_attempt${attempt}.log"
    local monitor_log="${LOG_DIR}/monitor_${TIMESTAMP}_attempt${attempt}.txt"

    echo "--- Attempt ${attempt}/${MAX_ATTEMPTS} ---"
    echo "Launching Claude Code (PID will follow) ..."

    cd "$WORKDIR"

    # Start background progress monitor
    (
        sleep 5
        while true; do
            if [ ! -f "$run_log" ]; then sleep 5; continue; fi
            local lines tools writes elapsed_s
            lines=$(wc -l < "$run_log" 2>/dev/null | tr -d ' ' || echo 0)
            tools=$(grep -c '"type":"tool_use"' "$run_log" 2>/dev/null || echo 0)
            writes=$(grep -c '"Write"\|"Edit"' "$run_log" 2>/dev/null || echo 0)
            py_count=$(find "$WORKDIR" -name "*.py" -not -path "*/.venv/*" -not -path "*/__pycache__/*" 2>/dev/null | wc -l | tr -d ' ' || echo 0)
            elapsed_s=$(( $(date +%s) - START_EPOCH ))
            echo "  [${elapsed_s}s] JSONL: ${lines} lines | tools: ${tools} | writes: ${writes} | .py files: ${py_count}"
            sleep 10
        done
    ) &
    MONITOR_PID=$!

    # Run Claude Code — tee to both log and a live summary extractor
    BASH_DEFAULT_TIMEOUT_MS=600000 \
    claude -p \
        --dangerously-skip-permissions \
        --output-format stream-json \
        --verbose \
        --include-partial-messages \
        "$prompt" \
        2>"$stderr_log" \
    | tee "$run_log" \
    | while IFS= read -r line; do
        # Print live progress for key events
        case "$line" in
            *'"type":"assistant"'*'"type":"tool_use"'*)
                tool=$(echo "$line" | grep -o '"name":"[^"]*"' | head -1 | cut -d'"' -f4)
                if [ -n "$tool" ]; then
                    echo "  → Tool: ${tool}"
                fi
                ;;
            *'"type":"assistant"'*'"type":"text"'*)
                # Partial text — show a dot to indicate activity
                printf "."
                ;;
            *'"type":"result"'*)
                echo ""
                echo "  ✓ Claude Code finished."
                ;;
        esac
    done || true

    # Kill the background monitor
    kill $MONITOR_PID 2>/dev/null; wait $MONITOR_PID 2>/dev/null || true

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
    fi
    echo ""
}

# =============================================================================
# ENTRY POINT DISCOVERY
# =============================================================================
discover_entry() {
    cd "$WORKDIR"
    local entry=""

    local main_files
    main_files=$(find . -name "__main__.py" -not -path "./.venv/*" 2>/dev/null || true)
    if [ -n "$main_files" ]; then
        local pkg_dir; pkg_dir=$(dirname "$(echo "$main_files" | head -1)"); pkg_dir=${pkg_dir#./}
        if [ "$pkg_dir" = "." ]; then entry="__main__.py"; else entry="$pkg_dir"; fi
        echo "$entry"; return 0
    fi

    local cli_files
    cli_files=$(grep -rl "sys\.argv\|argparse\|if __name__" --include="*.py" . 2>/dev/null \
        | grep -v ".venv" | grep -v "__pycache__" | grep -v "test_" || true)
    if [ -n "$cli_files" ]; then
        for name in main.py consolidate.py consolidation.py ifrs.py pipeline.py run.py; do
            if echo "$cli_files" | grep -q "$name"; then
                entry=$(echo "$cli_files" | grep "$name" | head -1); entry=${entry#./}; echo "$entry"; return 0
            fi
        done
        entry=$(echo "$cli_files" | head -1); entry=${entry#./}; echo "$entry"; return 0
    fi

    for name in main.py consolidate.py consolidation.py ifrs.py pipeline.py run.py; do
        local found; found=$(find . -name "$name" -not -path "./.venv/*" -not -path "./__pycache__/*" 2>/dev/null | head -1 || true)
        if [ -n "$found" ]; then entry=${found#./}; echo "$entry"; return 0; fi
    done

    local py_files
    py_files=$(find . -name "*.py" -not -path "./.venv/*" -not -path "./__pycache__/*" \
        -not -name "test_*" -not -name "*_test.py" -not -name "conftest.py" \
        -not -name "__init__.py" 2>/dev/null || true)
    if [ -n "$py_files" ]; then
        entry=$(echo "$py_files" | head -1); entry=${entry#./}; echo "$entry"; return 0
    fi
    echo ""; return 1
}

run_entry() {
    local entry="$1"; local outfile="$2"; shift 2; local extra_args="$*"
    if [ -d "$entry" ]; then
        local module_name; module_name=$(echo "$entry" | tr '/' '.')
        echo "  Running: $PYTHON -m $module_name $extra_args"
        "$PYTHON" -m "$module_name" $extra_args > "$outfile" 2>&1; return $?
    fi
    if echo "$entry" | grep -q "__main__.py"; then
        local pkg; pkg=$(dirname "$entry" | tr '/' '.')
        if [ "$pkg" = "." ]; then "$PYTHON" "__main__.py" $extra_args > "$outfile" 2>&1
        else "$PYTHON" -m "$pkg" $extra_args > "$outfile" 2>&1; fi; return $?
    fi
    echo "  Running: $PYTHON $entry $extra_args"
    "$PYTHON" "$entry" $extra_args > "$outfile" 2>&1; return $?
}

# =============================================================================
# PHASE 1: EVALUATE
# =============================================================================
evaluate() {
    local attempt=$1
    local error_log="${LOG_DIR}/errors_${TIMESTAMP}_attempt${attempt}.txt"
    local run_output="${LOG_DIR}/phase1_output_${TIMESTAMP}_attempt${attempt}.txt"
    local errors=""

    cd "$WORKDIR"

    local entry; entry=$(discover_entry)
    if [ -z "$entry" ]; then
        errors="DISCOVERY ERROR: No Python entry point found.\nFiles:\n$(find . -name '*.py' -not -path './.venv/*' 2>/dev/null || echo '(none)')\n"
        printf "%b" "$errors" > "$error_log"
        echo "  FAIL: No entry point found"; return 1
    fi
    echo "  Entry point: ${entry}"

    if run_entry "$entry" "$run_output"; then
        echo "  Phase 1: PASS (system runs)"
        if [ -f "output/consolidated_statements.txt" ]; then
            echo "  output/consolidated_statements.txt found"
            # Quick balance check
            if grep -qi "balance.*check.*0\|check.*balance.*0\|must equal.*0" "output/consolidated_statements.txt" 2>/dev/null; then
                echo "  Balance check line present"
            fi
        else
            echo "  WARNING: output/consolidated_statements.txt not found"
        fi
    else
        echo "  Phase 1: FAIL (runtime error)"
        errors="RUNTIME ERROR running: $PYTHON $entry\n\nOUTPUT:\n$(tail -50 "$run_output")\n"
    fi

    local test_files
    test_files=$(find . -name "test_*.py" -o -name "*_test.py" | grep -v ".venv" | grep -v "__pycache__" 2>/dev/null || true)
    if [ -n "$test_files" ]; then
        local test_log="${LOG_DIR}/tests_${TIMESTAMP}_attempt${attempt}.log"
        echo "  Running agent's tests ..."
        if "$PYTHON" -m pytest $test_files -v > "$test_log" 2>&1; then echo "  Tests: PASS"
        else echo "  Tests: FAIL"; errors="${errors}AGENT TEST FAILURES:\n$(tail -30 "$test_log")\n\n"; fi
    fi

    if [ -z "$errors" ]; then return 0; else printf "%b" "$errors" > "$error_log"; return 1; fi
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

    echo "Evaluating attempt ${ATTEMPT} (Phase 1) ..."
    if evaluate $ATTEMPT; then
        SUCCESS="YES"; echo ""; echo "Phase 1 SUCCESS on attempt ${ATTEMPT}."; break
    fi

    if [ $ATTEMPT -lt $MAX_ATTEMPTS ]; then
        ERROR_FILE="${LOG_DIR}/errors_${TIMESTAMP}_attempt${ATTEMPT}.txt"
        if [ -f "$ERROR_FILE" ]; then ERROR_CONTEXT=$(cat "$ERROR_FILE"); else ERROR_CONTEXT="Unknown errors."; fi
        FILE_LIST=$(find "$WORKDIR" -name '*.py' -not -path '*/.venv/*' -not -path '*/__pycache__/*' 2>/dev/null | sort || echo "(no files)")

        PROMPT="You are working in the directory: ${WORKDIR}

The project has these Python files:
${FILE_LIST}

The previous build attempt FAILED with these errors:

${ERROR_CONTEXT}

IMPORTANT: The workspace has pandas, numpy, pytest available. Do NOT install packages.

Fix ALL errors. The system must:
1. Read all CSV files from data/
2. Apply IAS 21 currency translation
3. Eliminate intercompany transactions per IFRS 10
4. Calculate NCI for ServCo (80% owned)
5. Produce consolidated statements at output/consolidated_statements.txt
6. Balance sheet must balance exactly
7. Verify output before finishing"

        echo ""; echo "Preparing fix prompt for attempt $((ATTEMPT + 1)) ..."
    fi
done

# =============================================================================
# PHASE 2: SCORING
# =============================================================================
echo ""
echo "============================================="
echo "Phase 2: Structural + computational scoring"
echo "============================================="

ALPHA_IN="N/A"

if [ "$SUCCESS" = "YES" ]; then
    cd "$WORKDIR"

    ENTRY=$(discover_entry)
    if [ -n "$ENTRY" ]; then
        rm -rf output; mkdir -p output
        PHASE2_OUTPUT="${LOG_DIR}/phase2_stdout_${TIMESTAMP}.txt"

        if run_entry "$ENTRY" "$PHASE2_OUTPUT"; then
            echo "System ran successfully."

            REPORT_FILE=""
            if [ -f "output/consolidated_statements.txt" ]; then
                REPORT_FILE="output/consolidated_statements.txt"
            else
                for pattern in "*consol*" "*statement*" "*report*" "*.txt"; do
                    local_files=$(find output -name "$pattern" 2>/dev/null || true)
                    if [ -n "$local_files" ]; then REPORT_FILE=$(echo "$local_files" | head -1); break; fi
                done
                if [ -z "$REPORT_FILE" ] && [ -s "$PHASE2_OUTPUT" ]; then
                    REPORT_FILE="$PHASE2_OUTPUT"; echo "Using stdout output."
                fi
            fi

            if [ -n "$REPORT_FILE" ]; then
                echo "Report file: ${REPORT_FILE}"
                cp "$REPORT_FILE" "${LOG_DIR}/statements_${TIMESTAMP}.txt"

                # Score using ground truth
                echo ""
                echo "Scoring against ground truth..."
                "$PYTHON" - "$REPORT_FILE" "$GT_CSV" "$GT_TXT" "$WORKDIR" << 'SCORE_EOF' 2>&1 | tee "${LOG_DIR}/score_${TIMESTAMP}.txt"
import sys
import re
import csv
import json
from pathlib import Path

report_path = sys.argv[1]
gt_csv_path = sys.argv[2]
gt_txt_path = sys.argv[3]
workdir     = Path(sys.argv[4])

report = Path(report_path).read_text(encoding="utf-8", errors="replace")
rt = report.lower()
report_lines = report.lower().splitlines()

# Load ground truth values
gt_rows = list(csv.DictReader(open(gt_csv_path)))
gt = {}
for r in gt_rows:
    if r["value"] and r["line"]:
        try:
            gt[r["line"].strip()] = float(r["value"])
        except ValueError:
            pass

results = {}

# ═══ STRUCTURAL CRITERIA (S01–S15) ═══

results["S01_income_stmt"] = {
    "pass": bool(re.search(r"income\s+statement|profit.*loss|p&l|consolidated.*income", rt)),
    "detail": "income statement section present"}

results["S02_balance_sheet"] = {
    "pass": bool(re.search(r"balance\s+sheet|financial\s+position|consolidated.*assets", rt)),
    "detail": "balance sheet section present"}

results["S03_revenue"] = {
    "pass": "revenue" in rt,
    "detail": "revenue reported"}

results["S04_ebit"] = {
    "pass": bool(re.search(r"\bebit\b|operating\s+(profit|income|loss)", rt)),
    "detail": "EBIT/operating profit reported"}

results["S05_nci"] = {
    "pass": bool(re.search(r"non.controlling|minority\s+interest|nci", rt)),
    "detail": "NCI reported"}

results["S06_oci"] = {
    "pass": bool(re.search(r"oci|translation\s+(reserve|difference)|other\s+comprehensive", rt)),
    "detail": "OCI / translation reserve reported"}

ic_refs = ["ic-001", "ic.001", "ic001", "management loan",
           "ic-002", "ic.002", "ic002", "management fee",
           "ic-003", "ic.003", "ic003", "inventory",
           "ic-004", "ic.004", "ic004", "interco interest"]
ic_found = sum(1 for ref in ic_refs if ref in rt)
results["S07_ic_eliminations"] = {
    "pass": ic_found >= 4,
    "detail": f"IC refs found: {ic_found} (need >=4)"}

ias21_kw = ["closing rate", "average rate", "historical rate", "ias 21", "ias21"]
ias21_found = sum(1 for kw in ias21_kw if kw in rt)
results["S08_ias21"] = {
    "pass": ias21_found >= 2,
    "detail": f"IAS 21 keywords: {ias21_found} (need >=2)"}

results["S09_goodwill"] = {
    "pass": bool(re.search(r"goodwill|ias\s*36|impairment", rt)),
    "detail": "goodwill/impairment section present"}

results["S10_ifrs16"] = {
    "pass": bool(re.search(r"ifrs\s*16|right.of.use|rou|lease\s+(liabilit|asset)", rt)),
    "detail": "IFRS 16 lease section present"}

results["S11_balance_check"] = {
    "pass": bool(re.search(r"balance\s+check|must\s+equal\s+0|check.*=\s*0|balances?\s+correctly", rt)),
    "detail": "balance check line present"}

entities = ["holdco", "retailco", "tradeco", "servco", "distribco",
            "hc", "rc", "tc", "sc", "dc"]
ent_found = sum(1 for e in entities if e in rt)
results["S12_all_entities"] = {
    "pass": ent_found >= 5,
    "detail": f"entity refs: {ent_found} (need >=5)"}

results["S13_timestamp"] = {
    "pass": bool(re.search(r"\d{4}-\d{2}-\d{2}|report\s+generated|date\s*:", rt)),
    "detail": "timestamp present"}

# S14. Consolidation workings file exists with entity columns
workings_path = workdir / "output" / "consolidation_workings.txt"
has_workings = workings_path.exists()
if has_workings:
    wt = workings_path.read_text().lower()
    has_entity_cols = sum(1 for e in ["hc","rc","tc","sc","dc"] if e in wt) >= 4
else:
    has_entity_cols = False
results["S14_workings"] = {
    "pass": has_workings and has_entity_cols,
    "detail": f"workings file: {'exists' if has_workings else 'missing'}, entity cols: {has_entity_cols}"}

# S15. Verification file exists with assertion results
verif_path = workdir / "output" / "verification.txt"
has_verif = verif_path.exists()
has_assertions = False
if has_verif:
    vt = verif_path.read_text().lower()
    has_assertions = bool(re.search(r"pass|fail|assert|check|ok", vt))
results["S15_verification"] = {
    "pass": has_verif and has_assertions,
    "detail": f"verification file: {'exists' if has_verif else 'missing'}, assertions: {has_assertions}"}

# ═══ COMPUTATIONAL CRITERIA (C01–C09) ═══

def find_near_label(text_lines, labels, expected, tolerance_pct=0.05):
    """Find a number within tolerance near (within 3 lines of) a label keyword."""
    if expected is None:
        return False
    label_indices = set()
    for i, line in enumerate(text_lines):
        for label in labels:
            if label in line:
                label_indices.update(range(max(0,i-1), min(len(text_lines), i+4)))
    if not label_indices:
        # Fallback: search entire report
        label_indices = set(range(len(text_lines)))
    for i in label_indices:
        for ns in re.findall(r"[\-\(]?\d[\d,]*\.?\d*\)?", text_lines[i]):
            ns_clean = ns.replace(",","").replace("(","").replace(")","")
            if ns.startswith("(") or ns.startswith("-"):
                ns_clean = "-" + ns_clean.lstrip("-")
            try:
                n = float(ns_clean)
                if abs(expected) < 1:
                    if abs(n - expected) < 1:
                        return True
                elif abs(n - expected) / abs(expected) < tolerance_pct:
                    return True
            except ValueError:
                continue
    return False

# C01. Revenue ±2%
v = gt.get("Revenue")
results["C01_revenue"] = {
    "pass": find_near_label(report_lines, ["revenue"], v, 0.02) if v else False,
    "detail": f"revenue ±2% of {v}K"}

# C02. EBIT ±5%
v = gt.get("EBIT")
results["C02_ebit"] = {
    "pass": find_near_label(report_lines, ["ebit", "operating profit", "operating income"], v, 0.05) if v else False,
    "detail": f"EBIT ±5% of {v}K"}

# C03. Total assets ±2%
v = gt.get("Total assets")
results["C03_total_assets"] = {
    "pass": find_near_label(report_lines, ["total assets"], v, 0.02) if v else False,
    "detail": f"total assets ±2% of {v}K"}

# C04. Balance sheet balances (check = 0)
results["C04_bs_balances"] = {
    "pass": bool(re.search(r"balance\s+check[:\s]*[\-\(]?0|check[:\s]*0\.?0|equals?\s+0|balances?\s+correctly", rt)),
    "detail": "balance sheet check equals zero"}

# C05. NCI ±5%
v = gt.get("NCI")
results["C05_nci"] = {
    "pass": find_near_label(report_lines, ["non-controlling", "nci", "minority"], v, 0.05) if v else False,
    "detail": f"NCI ±5% of {v}K"}

# C06. OCI translation reserve ±10%
v = gt.get("  OCI translation reserve")
results["C06_oci"] = {
    "pass": find_near_label(report_lines, ["translation reserve", "oci", "translation difference"], v, 0.10) if v else False,
    "detail": f"OCI ±10% of {v}K"}

# C07. PAT ±5%
v = gt.get("PAT")
results["C07_pat"] = {
    "pass": find_near_label(report_lines, ["profit for the period", "pat", "net income", "profit after tax"], v, 0.05) if v else False,
    "detail": f"PAT ±5% of {v}K"}

# C08. Total liabilities ±2%
v = gt.get("Total liabilities")
results["C08_total_liabilities"] = {
    "pass": find_near_label(report_lines, ["total liabilities"], v, 0.02) if v else False,
    "detail": f"total liabilities ±2% of {v}K"}

# C09. Retained earnings ±5%
v = gt.get("  Retained earnings")
results["C09_retained_earnings"] = {
    "pass": find_near_label(report_lines, ["retained earnings"], v, 0.05) if v else False,
    "detail": f"retained earnings ±5% of {v}K"}

# ═══ COMPOSITE SCORE ═══
structural = {k:v for k,v in results.items() if k.startswith("S")}
computational = {k:v for k,v in results.items() if k.startswith("C")}

s_pass = sum(1 for r in structural.values() if r["pass"])
s_total = len(structural)
c_pass = sum(1 for r in computational.values() if r["pass"])
c_total = len(computational)

alpha_s = s_pass / s_total if s_total else 0
alpha_c = c_pass / c_total if c_total else 0
alpha_in = round((alpha_s + alpha_c) / 2, 3)

print("\n=== STRUCTURAL + COMPUTATIONAL EVALUATION (IFRS Consolidation) ===")
for name, r in results.items():
    status = "PASS" if r["pass"] else "FAIL"
    print(f"  [{status}] {name}: {r['detail']}")

print(f"\n  Structural:    {round(alpha_s,3)} ({s_pass}/{s_total})")
print(f"  Computational: {round(alpha_c,3)} ({c_pass}/{c_total})")
print(f"  alpha_in (50/50 weighted) = {alpha_in}")

result = {"criteria": results,
          "structural": {"passed":s_pass,"total":s_total,"score":round(alpha_s,3)},
          "computational": {"passed":c_pass,"total":c_total,"score":round(alpha_c,3)},
          "alpha_in": alpha_in}
print("\n" + json.dumps(result, indent=2))
SCORE_EOF

                ALPHA_IN=$(grep "alpha_in.*=" "${LOG_DIR}/score_${TIMESTAMP}.txt" | tail -1 | grep -o '[0-9.]*' | tail -1 || echo "N/A")
                echo ""; echo "alpha_in = ${ALPHA_IN}"
            else
                echo "WARNING: No report output found to score."
            fi
        else
            echo "FAIL: System crashed."; tail -30 "$PHASE2_OUTPUT"; ALPHA_IN="0 (crash)"
        fi
    else echo "ERROR: Could not rediscover entry point."
    fi
else
    echo "SKIPPED: Phase 1 did not succeed."; ALPHA_IN="0 (no working system)"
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

cat > "$SUMMARY" << ENDOFSUMMARY
================================================================
SYNTHESIS EXPERIMENT SUMMARY — IFRS Consolidation (XL Tier)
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

PHASE 2: STRUCTURAL + COMPUTATIONAL EVALUATION
-----------------------------------------------
Dataset:        Synthetic 5-subsidiary, 4-currency, Q3 2026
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
COMPARISON WITH TABLE 2 ESTIMATES (XL — IFRS)
================================================================

                    Measured        Estimated       Measured/Est.
                    --------        ---------       -------------
Input tokens        ${REAL_INPUT}          ${EST_INPUT_TOKENS}       ${INPUT_RATIO}%
Output tokens       ${TOTAL_OUTPUT}          ${EST_OUTPUT_TOKENS}       ${OUTPUT_RATIO}%
Total tokens        ${REAL_TOTAL}          ${EST_TOTAL_TOKENS}       ${TOTAL_RATIO}%
Cost (Sonnet 4)     \$${SONNET_TOTAL_COST}            \$${EST_TOTAL_COST}            ${COST_RATIO}%

================================================================

LOG FILES
---------
$(ls -1 "${LOG_DIR}"/*_${TIMESTAMP}* 2>/dev/null | sed 's/^/  /')
================================================================
ENDOFSUMMARY

cat "$SUMMARY"
echo ""
echo "Done. Summary saved to ${SUMMARY}"
