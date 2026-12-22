#!/usr/bin/env bash
# =============================================================
# get_data.sh — fetch airway RNA-seq data and export as CSV
#
# The airway dataset (GSE52778, Himes et al. 2014) is the
# canonical DESeq2 tutorial dataset: 8 samples (4 dex-treated,
# 4 untreated) × 63,677 Ensembl gene IDs.
#
# Uses Python (pydeseq2 + scanpy) instead of R/Bioconductor.
# Run once before the experiment.
# =============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"

# --- Setup: venv ---
if [ ! -f "${VENV_DIR}/bin/python" ]; then
    echo "Creating Python venv ..."
    python3 -m venv "$VENV_DIR"
fi
PYTHON="${VENV_DIR}/bin/python"

echo "Installing dependencies ..."
"${VENV_DIR}/bin/pip" install --quiet pandas numpy pydeseq2 scanpy

echo ""
"$PYTHON" "${SCRIPT_DIR}/get_data.py"

echo ""
echo "Data ready:"
echo "  data/counts.csv                — count matrix (genes x samples)"
echo "  data/coldata.csv               — sample metadata"
echo "  eval/ground_truth_deseq2.csv   — evaluator reference (DO NOT give to agent)"
echo ""
echo "Run the experiment:"
echo "  ./run_experiment.sh"
