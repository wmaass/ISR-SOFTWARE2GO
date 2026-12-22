#!/usr/bin/env bash
# =============================================================
# get_data.sh — prepare Online Retail II data for CLV experiment
#
# Expects: ~/Downloads/online_retail.zip
# Produces:
#   data/transactions.csv     — merged, cleaned transaction log
#   eval/ground_truth.csv     — RFM + CLV reference values
#   eval/ground_truth.txt     — human-readable scoring reference
# =============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="$SCRIPT_DIR/data"
EVAL_DIR="$SCRIPT_DIR/eval"
ZIP="$HOME/Downloads/online_retail.zip"

mkdir -p "$DATA_DIR" "$EVAL_DIR"

# ── Locate zip ────────────────────────────────────────────────
if [ ! -f "$ZIP" ]; then
    echo "ERROR: $ZIP not found."
    echo "Expected: ~/Downloads/online_retail.zip"
    exit 1
fi

echo "Extracting $ZIP ..."
TMPDIR=$(mktemp -d)
unzip -q "$ZIP" -d "$TMPDIR"
XLSX=$(find "$TMPDIR" -name "*.xlsx" | head -1)
if [ -z "$XLSX" ]; then
    echo "ERROR: No .xlsx file found in zip."
    exit 1
fi
echo "Found: $XLSX"

# ── Convert Excel → CSV via Python ───────────────────────────
echo "Merging sheets and exporting transactions.csv ..."
python3 - "$XLSX" "$DATA_DIR/transactions.csv" << 'PYEOF'
import sys
import pandas as pd

xlsx_path = sys.argv[1]
out_path  = sys.argv[2]

xl = pd.ExcelFile(xlsx_path)
print(f"Sheets found: {xl.sheet_names}")

frames = []
for sheet in xl.sheet_names:
    df = pd.read_excel(xlsx_path, sheet_name=sheet, dtype=str)
    df["_sheet"] = sheet
    frames.append(df)

combined = pd.concat(frames, ignore_index=True)

# Normalise column names (strip whitespace)
combined.columns = [c.strip() for c in combined.columns]

print(f"Combined rows (raw): {len(combined):,}")
print(f"Columns: {list(combined.columns)}")

# Save as-is; cleaning is agent's job
combined.to_csv(out_path, index=False)
print(f"Saved: {out_path}")
PYEOF

# ── Run ground-truth computation ──────────────────────────────
echo "Computing ground-truth RFM and CLV metrics ..."
python3 - "$DATA_DIR/transactions.csv" "$EVAL_DIR" << 'PYEOF'
import sys
import pandas as pd
import numpy as np
from datetime import timedelta

csv_path = sys.argv[1]
eval_dir = sys.argv[2]

df = pd.read_csv(csv_path, dtype=str)

# ── Clean ─────────────────────────────────────────────────────
# Identify columns flexibly
cols = {c.lower().replace(" ",""): c for c in df.columns}

inv_col  = cols.get("invoiceno") or cols.get("invoice")
qty_col  = cols.get("quantity")
price_col= cols.get("unitprice") or cols.get("price")
date_col = cols.get("invoicedate")
cust_col = cols.get("customerid") or cols.get("customer id")
ctry_col = cols.get("country")

df["quantity"]   = pd.to_numeric(df[qty_col],   errors="coerce")
df["unit_price"] = pd.to_numeric(df[price_col], errors="coerce")
df["invoice_date"]= pd.to_datetime(df[date_col], errors="coerce", dayfirst=True)
df["customer_id"] = df[cust_col].astype(str).str.strip()
df["invoice_no"]  = df[inv_col].astype(str).str.strip()
df["country"]     = df[ctry_col].astype(str).str.strip()

raw_rows = len(df)

# Remove cancellations, nulls, bad prices/quantities
df = df[~df["invoice_no"].str.startswith("C")]
df = df.dropna(subset=["customer_id","invoice_date","quantity","unit_price"])
df = df[df["customer_id"] != "nan"]
df = df[df["quantity"]   > 0]
df = df[df["unit_price"] > 0]
df["revenue"] = df["quantity"] * df["unit_price"]

clean_rows = len(df)
n_customers = df["customer_id"].nunique()
n_countries = df["country"].nunique()

print(f"Raw rows:        {raw_rows:,}")
print(f"Clean rows:      {clean_rows:,}")
print(f"Unique customers:{n_customers:,}")
print(f"Countries:       {n_countries}")

# ── RFM (reference date = day after last transaction) ─────────
ref_date = df["invoice_date"].max() + timedelta(days=1)

rfm = df.groupby("customer_id").agg(
    recency   = ("invoice_date", lambda x: (ref_date - x.max()).days),
    frequency = ("invoice_no",   "nunique"),
    monetary  = ("revenue",      "sum")
).reset_index()

# RFM quintile scoring (5=best)
rfm["r_score"] = pd.qcut(rfm["recency"],   5, labels=[5,4,3,2,1]).astype(int)
rfm["f_score"] = pd.qcut(rfm["frequency"].rank(method="first"), 5,
                          labels=[1,2,3,4,5]).astype(int)
rfm["m_score"] = pd.qcut(rfm["monetary"].rank(method="first"), 5,
                          labels=[1,2,3,4,5]).astype(int)
rfm["rfm_score"] = rfm["r_score"] + rfm["f_score"] + rfm["m_score"]

# Segments
def segment(row):
    r,f,m = row["r_score"], row["f_score"], row["m_score"]
    if r >= 4 and f >= 4:             return "Champions"
    elif r >= 3 and f >= 3:           return "Loyal"
    elif r >= 4 and f <= 2:           return "Recent"
    elif r <= 2 and f >= 3:           return "At Risk"
    elif r <= 2 and f <= 2:           return "Lost"
    else:                             return "Potential"

rfm["segment"] = rfm.apply(segment, axis=1)

seg_summary = rfm.groupby("segment").agg(
    n_customers = ("customer_id","count"),
    avg_revenue = ("monetary","mean"),
    avg_recency = ("recency","mean"),
    avg_freq    = ("frequency","mean")
).round(2).reset_index()

# ── Simple CLV estimate (avg order value × purchase freq × 1yr) ─
aov = rfm["monetary"] / rfm["frequency"]   # avg order value
rfm["est_annual_clv"] = aov * rfm["frequency"].clip(upper=52)

top10 = rfm.nlargest(10, "monetary")[
    ["customer_id","recency","frequency","monetary","segment","est_annual_clv"]
].round(2)

# ── Country revenue ───────────────────────────────────────────
country_rev = (df.groupby("country")["revenue"]
                 .sum().sort_values(ascending=False).head(10))

# ── Save reference files ──────────────────────────────────────
rfm.to_csv(f"{eval_dir}/ground_truth.csv", index=False)
seg_summary.to_csv(f"{eval_dir}/segment_summary.csv", index=False)

# ── Human-readable scoring reference ─────────────────────────
lines = []
lines.append("=" * 60)
lines.append("GROUND TRUTH — Track 2 Medium (CLV / Online Retail II)")
lines.append("=" * 60)
lines.append(f"\nDataset: {raw_rows:,} raw rows → {clean_rows:,} clean rows")
lines.append(f"Unique customers: {n_customers:,}")
lines.append(f"Countries: {n_countries}")
lines.append(f"Reference date: {ref_date.date()}")

lines.append("\nRFM SUMMARY:")
lines.append(f"  Median recency:   {rfm['recency'].median():.0f} days")
lines.append(f"  Median frequency: {rfm['frequency'].median():.0f} orders")
lines.append(f"  Median monetary:  £{rfm['monetary'].median():.2f}")
lines.append(f"  Mean monetary:    £{rfm['monetary'].mean():.2f}")

lines.append("\nCUSTOMER SEGMENTS:")
for _, row in seg_summary.iterrows():
    lines.append(f"  {row['segment']:<12} "
                 f"N={int(row['n_customers']):>5}  "
                 f"avg rev=£{row['avg_revenue']:>8.2f}  "
                 f"avg freq={row['avg_freq']:.1f}")

lines.append("\nTOP 10 CUSTOMERS BY REVENUE:")
for _, row in top10.iterrows():
    lines.append(f"  {row['customer_id']}  "
                 f"rev=£{row['monetary']:>9.2f}  "
                 f"freq={int(row['frequency'])}  "
                 f"seg={row['segment']}")

lines.append("\nTOP 10 COUNTRIES BY REVENUE:")
for country, rev in country_rev.items():
    lines.append(f"  {country:<30} £{rev:>12,.2f}")

lines.append("\nSCORING THRESHOLDS:")
lines.append(f"  Unique customers (±5%): "
             f"{int(n_customers*0.95):,} – {int(n_customers*1.05):,}")
lines.append(f"  Segment count (need ≥4): {rfm['segment'].nunique()}")
lines.append(f"  Champions N: {int(seg_summary.loc[seg_summary.segment=='Champions','n_customers'].iloc[0])}")
lines.append(f"  At Risk N:   {int(seg_summary.loc[seg_summary.segment=='At Risk','n_customers'].iloc[0])}")
lines.append("=" * 60)

text = "\n".join(lines)
print("\n" + text)

with open(f"{eval_dir}/ground_truth.txt", "w") as f:
    f.write(text)

print(f"\nSaved: {eval_dir}/ground_truth.csv")
print(f"Saved: {eval_dir}/ground_truth.txt")
PYEOF

rm -rf "$TMPDIR"

echo ""
echo "Data ready:"
echo "  data/transactions.csv        — for agent"
echo "  eval/ground_truth.csv        — evaluator reference (DO NOT give to agent)"
echo "  eval/ground_truth.txt        — human-readable scoring reference"
echo ""
echo "Run: ./run_experiment.sh"