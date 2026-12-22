"""Fetch airway RNA-seq data and run ground-truth DESeq2 analysis.

Uses scanpy to download the dataset and pydeseq2 for the reference
differential expression analysis (replacing R/Bioconductor).

The airway dataset (GSE52778, Himes et al. 2014):
  8 samples (4 dex-treated, 4 untreated) × 63,677 Ensembl gene IDs.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
EVAL_DIR = SCRIPT_DIR / "eval"

DATA_DIR.mkdir(exist_ok=True)
EVAL_DIR.mkdir(exist_ok=True)
os.chdir(SCRIPT_DIR)

# ── Download airway dataset via scanpy ────────────────────────────────────────
print("Downloading airway dataset ...")

# scanpy doesn't ship airway directly, but we can get the counts from
# the Bioconductor ExperimentHub via a direct URL.
# The airway package stores a SummarizedExperiment; we fetch the raw counts
# and metadata from the GEO supplementary files.

# Alternative approach: use pydeseq2's built-in airway dataset loader
try:
    from pydeseq2.datasets import load_example_data

    counts = load_example_data(
        modality="raw_counts",
        dataset="synthetic",  # will fall back below if not airway
    )
except Exception:
    counts = None

# pydeseq2 >= 0.4 ships the airway dataset directly
if counts is None or "airway" not in str(type(counts)).lower():
    try:
        from pydeseq2.datasets import load_example_data
        counts = load_example_data(modality="raw_counts", dataset="airway")
        metadata = load_example_data(modality="obs", dataset="airway")
    except Exception:
        pass

# If the above didn't work, download from the pydeseq2 GitHub data repo
if counts is None or len(counts) == 0:
    COUNTS_URL = "https://raw.githubusercontent.com/owkin/PyDESeq2/main/datasets/airway/raw_counts.csv"
    METADATA_URL = "https://raw.githubusercontent.com/owkin/PyDESeq2/main/datasets/airway/metadata.csv"

    print("  Fetching from PyDESeq2 GitHub repository ...")
    counts = pd.read_csv(COUNTS_URL, index_col=0)
    metadata = pd.read_csv(METADATA_URL, index_col=0)
else:
    # Ensure metadata is loaded
    if "metadata" not in dir() or metadata is None:
        try:
            metadata = load_example_data(modality="obs", dataset="airway")
        except Exception:
            METADATA_URL = "https://raw.githubusercontent.com/owkin/PyDESeq2/main/datasets/airway/metadata.csv"
            metadata = pd.read_csv(METADATA_URL, index_col=0)

print(f"  Count matrix: {counts.shape[0]} samples x {counts.shape[1]} genes")
print(f"  Metadata: {metadata.shape[0]} samples x {metadata.shape[1]} columns")

# ── Export count matrix (genes as rows, samples as columns) ───────────────────
# pydeseq2 format is samples × genes; transpose for the standard bioinformatics
# convention (genes × samples) that the agent will expect
counts_export = counts.T
counts_export.index.name = "gene_id"
counts_export.to_csv(DATA_DIR / "counts.csv")
print(f"\n  Saved data/counts.csv ({counts_export.shape[0]} genes x {counts_export.shape[1]} samples)")

# ── Export sample metadata ────────────────────────────────────────────────────
# Standardize column names to match the experiment prompt
coldata = metadata.copy()
coldata.index.name = "sample_id"
coldata = coldata.reset_index()

# Rename columns to standard names if needed
col_renames = {}
for col in coldata.columns:
    if col.lower() in ("condition", "dex", "treatment"):
        col_renames[col] = "condition"
    elif col.lower() in ("cell", "cell_line", "cellline"):
        col_renames[col] = "cell"
if col_renames:
    coldata = coldata.rename(columns=col_renames)

# Ensure condition column uses treated/untreated
if "condition" in coldata.columns:
    cond_map = {"trt": "treated", "untrt": "untreated"}
    coldata["condition"] = coldata["condition"].map(
        lambda x: cond_map.get(x, x)
    )

coldata.to_csv(DATA_DIR / "coldata.csv", index=False)
print(f"  Saved data/coldata.csv")
print(f"\n  Sample metadata:")
print(coldata.to_string(index=False))

# ── Ground-truth DESeq2 analysis ─────────────────────────────────────────────
print("\n\nRunning ground-truth DESeq2 analysis (PyDESeq2) ...")

from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

# pydeseq2 expects samples × genes (the original orientation)
# Filter low-count genes
gene_sums = counts.sum(axis=0)
keep = gene_sums >= 10
counts_filtered = counts.loc[:, keep]
print(f"  Kept {keep.sum()} of {len(keep)} genes (sum >= 10)")

# Build DESeq2 dataset
# Need to ensure metadata index matches counts index
metadata_aligned = metadata.loc[counts_filtered.index]

dds = DeseqDataSet(
    counts=counts_filtered,
    metadata=metadata_aligned,
    design="~condition" if "condition" in metadata_aligned.columns else "~" + metadata_aligned.columns[0],
)

dds.deseq2()

# Extract results
stat_res = DeseqStats(dds, contrast=["condition", "treated", "untreated"])
stat_res.summary()

results_df = stat_res.results_df.copy()
results_df["gene_id"] = results_df.index
results_df = results_df.sort_values("padj", na_position="last")

results_df.to_csv(EVAL_DIR / "ground_truth_deseq2.csv", index=False)

sig = (
    (results_df["padj"] < 0.05) & (results_df["log2FoldChange"].abs() >= 1)
).sum()
print(f"\n  Ground truth: {sig} significant genes (padj<0.05, |log2FC|>=1)")
print(f"  Top gene: {results_df.iloc[0]['gene_id']}  "
      f"log2FC={results_df.iloc[0]['log2FoldChange']:.3f}  "
      f"padj={results_df.iloc[0]['padj']:.2e}")
print(f"\n  Saved eval/ground_truth_deseq2.csv")
