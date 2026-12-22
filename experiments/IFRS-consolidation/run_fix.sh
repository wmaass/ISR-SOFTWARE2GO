#!/bin/bash
# =============================================================================
# run_fix.sh — Measure the cost of fixing the balance sheet closing failure
#
# Runs a single Claude Code pass to fix the existing synthesised code.
# Captures token usage and cost for the fix pass separately from the
# initial synthesis (reported in run_experiment.sh).
# =============================================================================
set -euo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORKDIR="${EXPERIMENT_DIR}/workspace"
LOG_DIR="${EXPERIMENT_DIR}/logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
VENV_DIR="${EXPERIMENT_DIR}/.venv"
PYTHON="${VENV_DIR}/bin/python"

mkdir -p "$LOG_DIR"

# ── Build the fix prompt ─────────────────────────────────────
VERIFICATION=$(cat "$WORKDIR/output/verification.txt")

FILE_LIST=$(find "$WORKDIR" -name '*.py' -not -path '*/.venv/*' -not -path '*/__pycache__/*' 2>/dev/null | sort)

FIX_PROMPT="You are working in the directory: ${WORKDIR}

The project has these Python files:
${FILE_LIST}

The IFRS consolidation system runs but the balance sheet does not close.
The verification output is:

${VERIFICATION}

DIAGNOSTIC DATA (independently computed from the CSV files):

Pre-elimination translated totals (EUR K):
  HC: assets=11,850  liabs=3,120  equity=3,830
  RC: assets= 3,963  liabs=2,224  equity=  922
  TC: assets= 1,623  liabs=  635  equity=  651
  SC: assets= 3,995  liabs=2,895  equity=  703
  DC: assets= 2,190  liabs=  810  equity=1,080
  TOTAL: assets=23,621  liabs=9,683

The system reports:
  Total assets after eliminations:    18,816.5
  Total liabilities after eliminations: 6,687.4
  Total equity:                       10,200.3
  Discrepancy: 18,816.5 - 6,687.4 - 10,200.3 = 1,928.9

So asset eliminations removed: 23,621 - 18,817 = 4,804
And liability eliminations removed: 9,683 - 6,687 = 2,996

The balance sheet identity requires:
  asset_eliminations = liability_eliminations + equity_eliminations
  4,804 = 2,996 + equity_elims => equity_elims = 1,808

But investment in subsidiaries (HC account 1060) = EUR 4,200 is an asset
elimination that should be offset by eliminating subsidiary equity.
Check: are all subsidiary equity accounts (3010 + 3020 for RC, TC, SC, DC)
being properly eliminated against the investment?

IMPORTANT: pandas and numpy are available. Do NOT install packages.

Read the code in eliminations.py and main.py. Find where the balance sheet
eliminations are applied. The fix is likely in the equity elimination logic:
subsidiary equity at historical rates must be eliminated against HC's
investment in subsidiaries (4,200 EUR). Any excess is goodwill (already
in goodwill.csv at 730 total).

Expected: investment (4,200) = sub equity at hist (RC 922 + TC 651 + SC 703*0.8
+ DC 1,080) + goodwill (730) + NCI equity share

Make targeted edits. After fixing, run main.py and confirm balance check = 0."

# ── Run Claude Code ──────────────────────────────────────────
RUN_LOG="${LOG_DIR}/fix_${TIMESTAMP}.jsonl"
STDERR_LOG="${LOG_DIR}/fix_stderr_${TIMESTAMP}.log"

echo "============================================="
echo "IFRS Fix Pass — Token Measurement"
echo "============================================="
echo "Timestamp: ${TIMESTAMP}"
echo "Workspace: ${WORKDIR}"
echo ""

START_EPOCH=$(date +%s)

cd "$WORKDIR"
claude -p \
    --dangerously-skip-permissions \
    --output-format stream-json \
    --verbose \
    "$FIX_PROMPT" \
    2>"$STDERR_LOG" \
    >"$RUN_LOG" \
    || true

END_EPOCH=$(date +%s)
DURATION=$((END_EPOCH - START_EPOCH))

# ── Extract token usage ──────────────────────────────────────
extract_field() {
    echo "$1" | grep -o "\"$2\":[0-9.]*" | head -1 | grep -o '[0-9.]*' || echo "0"
}

RESULT_LINE=$(grep '"type":"result"' "$RUN_LOG" 2>/dev/null || true)

if [ -n "$RESULT_LINE" ]; then
    INP=$(extract_field "$RESULT_LINE" "inputTokens")
    OUT=$(extract_field "$RESULT_LINE" "outputTokens")
    CR=$(extract_field "$RESULT_LINE" "cacheReadInputTokens")
    CC=$(extract_field "$RESULT_LINE" "cacheCreationInputTokens")
    COST=$(extract_field "$RESULT_LINE" "costUSD")
    TURNS=$(echo "$RESULT_LINE" | grep -o '"num_turns":[0-9]*' | grep -o '[0-9]*' || echo "0")
    DUR_API=$(echo "$RESULT_LINE" | grep -o '"duration_api_ms":[0-9]*' | grep -o '[0-9]*' || echo "0")

    REAL_INPUT=$(( ${INP%.*} + ${CR%.*} + ${CC%.*} ))
    REAL_TOTAL=$(( REAL_INPUT + ${OUT%.*} ))
    DUR_API_SEC=$(echo "scale=1; ${DUR_API} / 1000" | bc 2>/dev/null || echo "N/A")

    SONNET_INPUT=$(echo "scale=4; ${INP%.*} * 3 / 1000000" | bc)
    SONNET_CR=$(echo "scale=4; ${CR%.*} * 0.30 / 1000000" | bc)
    SONNET_CC=$(echo "scale=4; ${CC%.*} * 3.75 / 1000000" | bc)
    SONNET_OUT=$(echo "scale=4; ${OUT%.*} * 15 / 1000000" | bc)
    SONNET_TOTAL=$(echo "scale=2; $SONNET_INPUT + $SONNET_CR + $SONNET_CC + $SONNET_OUT" | bc)
else
    echo "ERROR: No result line found in ${RUN_LOG}"
    exit 1
fi

# ── Check if fix worked ──────────────────────────────────────
echo "Re-running system to verify fix..."
rm -rf output && mkdir -p output
FIX_OUTPUT=$("$PYTHON" main.py 2>&1)
echo "$FIX_OUTPUT"

BS_CHECK=$(echo "$FIX_OUTPUT" | grep "Balance check:" | grep -o '[-0-9.]*' | tail -1 || echo "N/A")
PASS_COUNT=$(echo "$FIX_OUTPUT" | grep -c "PASS" || echo "0")
FAIL_COUNT=$(echo "$FIX_OUTPUT" | grep -c "FAIL" || echo "0")

LOC_AFTER=$(find . -name "*.py" -not -path "./.venv/*" -not -path "./__pycache__/*" -exec cat {} + 2>/dev/null | wc -l | tr -d ' ')

# ── Write summary ────────────────────────────────────────────
SUMMARY="${LOG_DIR}/fix_summary_${TIMESTAMP}.txt"
cat > "$SUMMARY" << ENDOFSUMMARY
================================================================
FIX PASS SUMMARY — IFRS Consolidation
================================================================
Timestamp:      ${TIMESTAMP}
Wall-clock:     ${DURATION}s
API duration:   ${DUR_API_SEC}s
Turns:          ${TURNS}

TOKEN USAGE (fix pass only)
---------------------------
Input tokens (non-cached):  ${INP}
Cache read tokens:          ${CR}
Cache creation tokens:      ${CC}
REAL INPUT:                 ${REAL_INPUT}
Output tokens:              ${OUT}
REAL TOTAL:                 ${REAL_TOTAL}

COST (fix pass only)
--------------------
Actual API cost (Opus 4.6):     \$${COST}
Estimated at Sonnet 4 pricing:
  Non-cached input (\$3/M):     \$${SONNET_INPUT}
  Cache read (\$0.30/M):        \$${SONNET_CR}
  Cache creation (\$3.75/M):    \$${SONNET_CC}
  Output (\$15/M):              \$${SONNET_OUT}
  TOTAL:                        \$${SONNET_TOTAL}

VERIFICATION AFTER FIX
----------------------
Balance check:    ${BS_CHECK}
Assertions PASS:  ${PASS_COUNT}
Assertions FAIL:  ${FAIL_COUNT}
LOC after fix:    ${LOC_AFTER}

================================================================
ENDOFSUMMARY

cat "$SUMMARY"
echo ""
echo "Saved: ${SUMMARY}"
echo "Log:   ${RUN_LOG}"
