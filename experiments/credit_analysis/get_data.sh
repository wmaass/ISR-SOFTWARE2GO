#!/usr/bin/env bash
# =============================================================
# get_data.sh — fetch EDGAR XBRL data and compute ground truth
#
# Fetches annual financial data for Dillard's (subject) and
# four specialty retail peers from the SEC EDGAR XBRL API.
# No login or API key required.
#
# Produces:
#   data/companies.json        — raw EDGAR facts (all companies)
#   data/financials.csv        — cleaned annual metrics table
#   data/company_info.csv      — company metadata
#   eval/ground_truth_ratios.csv  — computed credit ratios
#   eval/ground_truth.txt         — human-readable scoring reference
# =============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="$SCRIPT_DIR/data"
EVAL_DIR="$SCRIPT_DIR/eval"

mkdir -p "$DATA_DIR" "$EVAL_DIR"

echo "=============================================="
echo "Fetching EDGAR XBRL data for 5 retailers"
echo "=============================================="
echo ""

python3 - "$DATA_DIR" "$EVAL_DIR" << 'PYEOF'
import sys
import json
import csv
import time
import urllib.request
import urllib.error
from datetime import datetime
from pathlib import Path

DATA_DIR = Path(sys.argv[1])
EVAL_DIR = Path(sys.argv[2])

# ── Company universe ──────────────────────────────────────────
COMPANIES = {
    "DDS":  {
        "cik": "0000028823", "name": "Dillard's Inc",
        "role": "subject",   "sector": "Department Stores"
    },
    "BKE":  {
        "cik": "0000885245", "name": "The Buckle Inc",
        "role": "peer",      "sector": "Specialty Apparel"
    },
    "CHS":  {
        "cik": "0000897429", "name": "Chico's FAS Inc",
        "role": "peer",      "sector": "Specialty Apparel"
    },
    "CATO": {
        "cik": "0000018255", "name": "Cato Corporation",
        "role": "peer",      "sector": "Value Retail"
    },
    "HVT":  {
        "cik": "0000046080", "name": "Haverty Furniture Cos",
        "role": "peer",      "sector": "Furniture Retail"
    },
}

HEADERS = {"User-Agent": "ISR Research Project research@university.edu"}
BASE_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"

# ── GAAP concept priority lists (first available wins) ────────
CONCEPT_MAP = {
    "revenue": [
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "SalesRevenueNet",
        "SalesRevenueGoodsNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ],
    "net_income": ["NetIncomeLoss"],
    "total_assets": ["Assets"],
    "current_assets": ["AssetsCurrent"],
    "current_liabilities": ["LiabilitiesCurrent"],
    "long_term_debt": ["LongTermDebt", "LongTermDebtNoncurrent"],
    "short_term_debt": ["ShortTermBorrowings", "NotesPayableCurrent",
                        "DebtCurrent"],
    "equity": ["StockholdersEquity",
               "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "operating_income": ["OperatingIncomeLoss"],
    "interest_expense": ["InterestExpense", "InterestAndDebtExpense"],
    "depreciation": ["DepreciationDepletionAndAmortization",
                     "DepreciationAndAmortization", "Depreciation"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment",
              "CapitalExpendituresIncurredButNotYetPaid"],
}

FISCAL_YEARS = [2021, 2022, 2023]   # three years of annual data

def fetch_company_facts(cik: str, ticker: str) -> dict:
    url = BASE_URL.format(cik=cik)
    print(f"  Fetching {ticker} ({cik}) ...", end=" ", flush=True)
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.loads(r.read())
        print("OK")
        return data
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}")
        return {}
    except Exception as e:
        print(f"ERROR: {e}")
        return {}

def extract_annual_value(facts: dict, concepts: list, year: int) -> float | None:
    """Extract the annual (10-K) value for a given fiscal year."""
    gaap = facts.get("facts", {}).get("us-gaap", {})
    for concept in concepts:
        if concept not in gaap:
            continue
        units = gaap[concept].get("units", {})
        # Try USD first, then USD/shares
        for unit_key in ["USD", "USD/shares"]:
            if unit_key not in units:
                continue
            # Filter to 10-K annual filings for the target year
            annual = [
                e for e in units[unit_key]
                if e.get("form") in ("10-K", "10-K/A")
                and e.get("fp") == "FY"
                and str(year) in e.get("end", "")
                and e.get("val") is not None
            ]
            if not annual:
                continue
            # Take the most recently filed value for that year
            annual.sort(key=lambda x: x.get("filed", ""), reverse=True)
            return float(annual[0]["val"])
    return None

def extract_metrics(facts: dict, ticker: str) -> list[dict]:
    rows = []
    for year in FISCAL_YEARS:
        row = {"ticker": ticker, "fiscal_year": year}
        for metric, concepts in CONCEPT_MAP.items():
            val = extract_annual_value(facts, concepts, year)
            row[metric] = val
        rows.append(row)
    return rows

# ── Fetch all companies ───────────────────────────────────────
print("Fetching EDGAR data...")
all_facts = {}
for ticker, info in COMPANIES.items():
    facts = fetch_company_facts(info["cik"], ticker)
    if facts:
        all_facts[ticker] = facts
    time.sleep(0.2)   # SEC rate limit courtesy

# ── Extract annual metrics ────────────────────────────────────
print("\nExtracting annual metrics...")
all_rows = []
for ticker, facts in all_facts.items():
    rows = extract_metrics(facts, ticker)
    all_rows.extend(rows)
    print(f"  {ticker}: {len([r for r in rows if r.get('revenue')])} years with revenue data")

# ── Save raw financials CSV ───────────────────────────────────
if all_rows:
    fields = ["ticker","fiscal_year"] + list(CONCEPT_MAP.keys())
    with open(DATA_DIR / "financials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nSaved: data/financials.csv ({len(all_rows)} rows)")

# ── Save company info CSV ─────────────────────────────────────
with open(DATA_DIR / "company_info.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["ticker","name","cik","role","sector"])
    w.writeheader()
    for ticker, info in COMPANIES.items():
        w.writerow({"ticker": ticker, **info})
print("Saved: data/company_info.csv")

# ── Compute ground-truth credit ratios ───────────────────────
print("\nComputing ground-truth credit ratios...")

import math

def safe_div(a, b):
    if a is None or b is None or b == 0:
        return None
    return a / b

ratio_rows = []
for row in all_rows:
    t = row["ticker"]
    fy = row["fiscal_year"]

    rev   = row.get("revenue")
    ni    = row.get("net_income")
    ta    = row.get("total_assets")
    ca    = row.get("current_assets")
    cl    = row.get("current_liabilities")
    ltd   = row.get("long_term_debt") or 0
    std   = row.get("short_term_debt") or 0
    eq    = row.get("equity")
    ebit  = row.get("operating_income")
    da    = row.get("depreciation") or 0
    ie    = row.get("interest_expense")
    cfo   = row.get("cfo")
    capex = row.get("capex") or 0

    total_debt = (ltd or 0) + (std or 0)
    ebitda = (ebit + da) if (ebit is not None) else None

    ratios = {
        "ticker":           t,
        "fiscal_year":      fy,
        "revenue_m":        round(rev/1e6, 1)     if rev   else None,
        "net_income_m":     round(ni/1e6, 1)      if ni    else None,
        "total_assets_m":   round(ta/1e6, 1)      if ta    else None,
        "total_debt_m":     round(total_debt/1e6, 1),
        "ebitda_m":         round(ebitda/1e6, 1)  if ebitda else None,
        "current_ratio":    round(safe_div(ca, cl), 2) if safe_div(ca, cl) else None,
        "debt_equity":      round(safe_div(total_debt, eq), 2) if safe_div(total_debt, eq) else None,
        "debt_ebitda":      round(safe_div(total_debt, ebitda), 2) if safe_div(total_debt, ebitda) else None,
        "ebitda_margin_pct":round(safe_div(ebitda, rev)*100, 1) if safe_div(ebitda, rev) else None,
        "net_margin_pct":   round(safe_div(ni, rev)*100, 1) if safe_div(ni, rev) else None,
        "roa_pct":          round(safe_div(ni, ta)*100, 1) if safe_div(ni, ta) else None,
        "interest_coverage":round(safe_div(ebit, ie), 1) if safe_div(ebit, ie) else None,
        "cfo_to_debt":      round(safe_div(cfo, total_debt if total_debt else None), 2) if cfo and total_debt else None,
        "fcf_m":            round((cfo - capex)/1e6, 1) if cfo else None,
    }
    ratio_rows.append(ratios)

# Save ratio table
ratio_fields = list(ratio_rows[0].keys()) if ratio_rows else []
with open(EVAL_DIR / "ground_truth_ratios.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=ratio_fields)
    w.writeheader()
    w.writerows(ratio_rows)
print(f"Saved: eval/ground_truth_ratios.csv ({len(ratio_rows)} rows)")

# ── Credit risk classification (for scoring reference) ────────
def credit_risk(row):
    """Simple rules-based credit tier."""
    dr = row.get("debt_ebitda")
    ic = row.get("interest_coverage")
    cr = row.get("current_ratio")
    if dr is None:
        return "Insufficient data"
    if dr < 1.5 and (ic is None or ic > 5) and (cr is None or cr > 1.5):
        return "Low"
    elif dr < 3.0 and (ic is None or ic > 2.5):
        return "Moderate"
    elif dr < 5.0:
        return "Elevated"
    else:
        return "High"

# ── Human-readable ground truth ───────────────────────────────
lines = []
lines.append("=" * 65)
lines.append("GROUND TRUTH — Track 2 Large (Credit Analysis / EDGAR)")
lines.append("=" * 65)
lines.append(f"\nSubject company: Dillard's Inc (DDS)")
lines.append(f"Peers: Buckle (BKE), Chico's (CHS), Cato (CATO), Havertys (HVT)")
lines.append(f"Period: FY2021 – FY2023")
lines.append(f"Source: SEC EDGAR XBRL API")

lines.append("\n" + "-" * 65)
lines.append("GROUND-TRUTH RATIOS (FY2023, most recent year)")
lines.append("-" * 65)

header = f"{'Ticker':<8} {'Rev($M)':>8} {'EBITDA%':>8} {'Net%':>6} {'D/EBITDA':>9} {'IntCov':>7} {'CurrRat':>8} {'Risk':>10}"
lines.append(header)
lines.append("-" * 65)

fy2023 = {r["ticker"]: r for r in ratio_rows if r["fiscal_year"] == 2023}
for ticker in ["DDS", "BKE", "CHS", "CATO", "HVT"]:
    r = fy2023.get(ticker, {})
    risk = credit_risk(r)
    rev   = f"{r.get('revenue_m','N/A'):>8}" if r.get('revenue_m') else f"{'N/A':>8}"
    em    = f"{r.get('ebitda_margin_pct','N/A'):>8}" if r.get('ebitda_margin_pct') else f"{'N/A':>8}"
    nm    = f"{r.get('net_margin_pct','N/A'):>6}" if r.get('net_margin_pct') else f"{'N/A':>6}"
    de    = f"{r.get('debt_ebitda','N/A'):>9}" if r.get('debt_ebitda') else f"{'N/A':>9}"
    ic    = f"{r.get('interest_coverage','N/A'):>7}" if r.get('interest_coverage') else f"{'N/A':>7}"
    curr  = f"{r.get('current_ratio','N/A'):>8}" if r.get('current_ratio') else f"{'N/A':>8}"
    lines.append(f"{ticker:<8} {rev} {em} {nm} {de} {ic} {curr} {risk:>10}")

lines.append("")
lines.append("TREND: DDS key metrics 2021 → 2022 → 2023")
dds_rows = sorted([r for r in ratio_rows if r["ticker"] == "DDS"],
                  key=lambda x: x["fiscal_year"])
for r in dds_rows:
    lines.append(f"  FY{r['fiscal_year']}  Rev=${r.get('revenue_m','N/A')}M  "
                 f"EBITDA%={r.get('ebitda_margin_pct','N/A')}%  "
                 f"D/EBITDA={r.get('debt_ebitda','N/A')}  "
                 f"FCF=${r.get('fcf_m','N/A')}M")

lines.append("\nSCORING THRESHOLDS:")
dds23 = fy2023.get("DDS", {})
lines.append(f"  DDS D/EBITDA (±0.3 tolerance):    {dds23.get('debt_ebitda','N/A')}")
lines.append(f"  DDS interest coverage (±0.5):      {dds23.get('interest_coverage','N/A')}")
lines.append(f"  DDS current ratio (±0.1):          {dds23.get('current_ratio','N/A')}")
lines.append(f"  DDS EBITDA margin% (±2pp):         {dds23.get('ebitda_margin_pct','N/A')}")
lines.append(f"  DDS credit risk classification:    {credit_risk(dds23)}")
lines.append(f"  Peer with highest D/EBITDA (weakest): check table above")
lines.append(f"  Peer with best interest coverage:  check table above")
lines.append("=" * 65)

text = "\n".join(lines)
print("\n" + text)
with open(EVAL_DIR / "ground_truth.txt", "w") as f:
    f.write(text)
print(f"\nSaved: eval/ground_truth.txt")
PYEOF

echo ""
echo "Data ready:"
echo "  data/financials.csv             — structured financial metrics (for agent)"
echo "  data/company_info.csv           — company metadata (for agent)"
echo "  eval/ground_truth_ratios.csv    — computed ratios (evaluator only)"
echo "  eval/ground_truth.txt           — scoring reference (evaluator only)"
echo ""
echo "Run: ./run_experiment.sh"
