#!/usr/bin/env python3
"""Extract decision-relevant figures from each run's report and check agreement across runs."""
import csv, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTED = {"tiny_csv_analyzer": "20260330_165952", "churn_analysis": "20260330_165952",
            "Online-Retail": "20260330_165953", "credit_analysis": "20260330_165954"}
REPORT = {"tiny_csv_analyzer": "held_out_report_{}.txt", "churn_analysis": "held_out_report_{}.txt",
          "Online-Retail": "report_{}.txt", "credit_analysis": "credit_memo_{}.txt"}

def first(pat, text, flags=re.I | re.M):
    m = re.search(pat, text, flags)
    return m.group(1).strip() if m else None

def tiny(t):
    return {
        "rows": first(r"Rows:\s*([\d,]+)", t),
        "columns": first(r"Columns:\s*(\d+)", t),
        "is_canceled_true": first(r"^is_canceled.*\n\s*true:\s*(\d+)", t),
        "lead_time_mean": first(r"^lead_time.*\n\s*mean:\s*([\d.]+)", t),
        "adr_mean": first(r"^adr\b.*\n\s*mean:\s*([\d.]+)", t),
        "country_nulls": first(r"^country\s.*nulls:\s*(\d+)", t),
    }

def churn(t):
    drivers = re.findall(r"^\s*\d+\.\s+(\S+)\s+[\d.]+\s+\(", t, re.M)[:3]
    return {
        "churn_rate": first(r"Churned:\s*[\d,]+\s*\(([\d.]+%)\)", t),
        "best_model": first(r"Best model:\s*(.+)", t),
        "best_auc": first(r"Tuned AUC-ROC:\s*([\d.]+)", t),
        "top3_drivers": "|".join(drivers) or None,
        "m2m_churn": first(r"Month-to-month\s+([\d.]+%)", t),
        "revenue_at_risk": first(r"revenue at risk.*?\$([\d,]+)", t),
    }

def clv(t):
    return {
        "after_cleaning": first(r"After cleaning:\s*([\d,]+)", t),
        "customers": first(r"Customers:\s*([\d,]+)", t),
        "bgnbd_r": first(r"\br:\s*([\d.]+)", t),
        "bgnbd_alpha": first(r"alpha:\s*([\d.]+)", t),
        "gamma_p": first(r"\bp:\s*([\d.]+)", t),
        "gini": first(r"Gini coefficient:\s*([\d.]+)", t),
        "pareto_top_pct": first(r"Top\s+([\d.]+%)\s+of customers", t),
        "top_clv_customer": first(r"^\s*1\s+(\d{5})\s", t),
    }

def credit(t):
    return {
        "recommendation": first(r"Recommendation:\s*(\w+)", t),
        "composite_risk": first(r"Composite:\s*(\w+)", t),
        "fy2023_revenue": first(r"FY2023 Revenue:\s*\$?([\d,.]+M?)", t),
        "fy2023_ebitda": first(r"FY2023 EBITDA:\s*\$?([\d,.\-]+M?)", t),
        "debt_ebitda": first(r"^\s*Debt\s*/\s*EBITDA:?\s+.*?([\d.]+x)\s*(?:->|$)", t),
        "interest_cov": first(r"Interest Coverage:\s*([\d.\-]+x)", t),
    }

EXTRACT = {"tiny_csv_analyzer": tiny, "churn_analysis": churn, "Online-Retail": clv, "credit_analysis": credit}

runs = {c: [("reported", REPORTED[c])] for c in REPORTED}
for row in csv.reader(open(ROOT / "regeneration_pilot/runs/index.csv")):
    runs[row[0]].append((f"pilot{row[1]}", row[2]))

out = []
for case, lst in runs.items():
    print(f"\n=== {case}")
    rows = []
    for label, ts in sorted(lst, key=lambda x: (x[0] != "reported", x[0])):
        f = ROOT / case / "logs" / REPORT[case].format(ts)
        vals = EXTRACT[case](f.read_text(errors="replace")) if f.exists() else {}
        rows.append((label, vals))
        out.append({"case": case, "run": label, **vals})
    keys = list(rows[0][1].keys())
    for k in keys:
        col = [v.get(k) for _, v in rows]
        agree = len(set(col)) == 1
        print(f"  {k:20s} {'SAME ' if agree else 'DIFF '} " + "  ".join(str(x) for x in col))

with open(ROOT / "regeneration_pilot/key_figures.csv", "w", newline="") as fh:
    keys = sorted({k for r in out for k in r}, key=lambda k: (k not in ("case", "run"), k))
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(out)
