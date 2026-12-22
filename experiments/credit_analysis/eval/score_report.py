#!/usr/bin/env python3
"""Structural and analytical scoring of a credit analysis memorandum.

13 structural criteria (automated) + 6 analytical criteria (automated
comparison against ground_truth_ratios.csv with tolerances).

Usage:
    python score_report.py <report_file> <ground_truth_ratios_csv>
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd


def load_ground_truth(csv_path: str) -> dict:
    """Load ground truth ratios for analytical validation."""
    gt = pd.read_csv(csv_path)
    dds_2023 = gt[(gt["ticker"] == "DDS") & (gt["fiscal_year"] == 2023)]
    if dds_2023.empty:
        return {}
    row = dds_2023.iloc[0]
    return {
        "dds_revenue_m": row.get("revenue_m"),
        "dds_ebitda_margin": row.get("ebitda_margin_pct"),
        "dds_debt_ebitda": row.get("debt_ebitda"),
        "dds_interest_coverage": row.get("interest_coverage"),
        "dds_current_ratio": row.get("current_ratio"),
        "dds_net_margin": row.get("net_margin_pct"),
        "all_tickers": sorted(gt["ticker"].unique().tolist()),
        "n_peers": len(gt["ticker"].unique()) - 1,  # exclude DDS
    }


def find_number_near(text: str, keyword: str, tolerance_pct: float = 0.15,
                     expected: float = None) -> bool:
    """Check if a number close to expected appears near keyword in text."""
    if expected is None:
        return False
    rt = text.lower()
    keyword = keyword.lower()
    positions = [m.start() for m in re.finditer(re.escape(keyword), rt)]
    if not positions:
        # Try without exact match — just search whole doc
        positions = [0]
    for pos in positions:
        window = text[max(0, pos - 100):pos + 500]
        numbers = re.findall(r"[\-]?\d+\.?\d*", window)
        for num_str in numbers:
            try:
                num = float(num_str)
                if expected == 0:
                    if abs(num) < 0.5:
                        return True
                elif abs(num - expected) / abs(expected) < tolerance_pct:
                    return True
            except ValueError:
                continue
    return False


def score(report_text: str, truth: dict) -> dict:
    """Score the report. Returns structural + analytical results."""
    rt = report_text.lower()
    results = {}

    # ═══════════════════════════════════════════════════════════
    # STRUCTURAL CRITERIA (S1–S13)
    # ═══════════════════════════════════════════════════════════

    # S1. Executive summary with risk classification
    risk_levels = ["low", "moderate", "elevated", "high"]
    has_exec = bool(re.search(r"executive\s+summary", rt))
    has_risk = any(f"{lvl} risk" in rt or re.search(rf"{lvl}\s+risk", rt)
                   for lvl in risk_levels)
    # Also check for standalone risk level near "risk" or "assess"
    if not has_risk:
        has_risk = any(re.search(rf"\b{lvl}\b.*(?:risk|profile|credit)", rt)
                       for lvl in risk_levels)
    results["S01_exec_summary"] = {
        "pass": has_exec and has_risk,
        "detail": f"exec summary: {has_exec}, risk classification: {has_risk}",
    }

    # S2. Recommendation present
    rec_patterns = [r"\brecommend(?:ation)?.*(?:approve|decline|condition)",
                    r"\b(?:approve|decline)\b"]
    has_rec = any(re.search(p, rt) for p in rec_patterns)
    results["S02_recommendation"] = {
        "pass": has_rec,
        "detail": "report contains approval recommendation",
    }

    # S3. Company overview section
    has_overview = bool(re.search(r"company\s+overview|business\s+description", rt))
    has_dillards = "dillard" in rt
    results["S03_company_overview"] = {
        "pass": has_overview and has_dillards,
        "detail": f"overview section: {has_overview}, Dillard's mentioned: {has_dillards}",
    }

    # S4. Three-year financial trend table
    years_found = sum(1 for y in ["2021", "2022", "2023"] if y in report_text)
    has_trend = bool(re.search(r"three.year|3.year|trend|fy2021.*fy2022.*fy2023", rt))
    results["S04_trend_table"] = {
        "pass": years_found >= 3 and has_trend,
        "detail": f"years mentioned: {years_found}, trend section: {has_trend}",
    }

    # S5. Revenue reported for DDS
    has_revenue = bool(re.search(r"revenue", rt))
    results["S05_revenue"] = {
        "pass": has_revenue,
        "detail": "revenue figures reported",
    }

    # S6. EBITDA computed and reported
    has_ebitda = "ebitda" in rt
    results["S06_ebitda"] = {
        "pass": has_ebitda,
        "detail": "EBITDA computed and reported",
    }

    # S7. Credit metrics section with at least 3 ratios
    credit_ratios = [r"debt.*ebitda", r"interest\s+coverage", r"current\s+ratio",
                     r"debt.*equity", r"cfo.*debt", r"leverage"]
    ratios_found = sum(1 for p in credit_ratios if re.search(p, rt))
    results["S07_credit_metrics"] = {
        "pass": ratios_found >= 3,
        "detail": f"found {ratios_found} credit ratio types (need ≥3)",
    }

    # S8. Peer benchmarking with all 5 tickers
    tickers = ["dds", "bke", "chs", "cato", "hvt"]
    tickers_found = [t for t in tickers if t in rt]
    results["S08_peer_bench"] = {
        "pass": len(tickers_found) >= 5,
        "detail": f"tickers found: {tickers_found} (need all 5)",
    }

    # S9. Peer comparison table with metrics
    # Look for at least 3 tickers on the same line or within a table-like structure
    peer_table_lines = 0
    for line in report_text.split("\n"):
        ll = line.lower()
        ticker_count = sum(1 for t in tickers if t in ll)
        if ticker_count >= 3:
            peer_table_lines += 1
    results["S09_peer_table"] = {
        "pass": peer_table_lines >= 2,
        "detail": f"found {peer_table_lines} lines with ≥3 tickers (need ≥2 for table)",
    }

    # S10. Key credit considerations (strengths + concerns)
    has_strengths = bool(re.search(r"strength", rt))
    has_concerns = bool(re.search(r"concern|weakness|risk factor", rt))
    results["S10_considerations"] = {
        "pass": has_strengths and has_concerns,
        "detail": f"strengths: {has_strengths}, concerns: {has_concerns}",
    }

    # S11. Data notes section documenting decisions
    has_data_notes = bool(re.search(r"data\s+note|methodology|assumption|null|treatment", rt))
    results["S11_data_notes"] = {
        "pass": has_data_notes,
        "detail": "report documents data treatment decisions",
    }

    # S12. EBITDA formula documented
    ebitda_formula = bool(re.search(r"ebitda.*(?:operat|d&?a|depreci|amortiz|formula|comput)", rt))
    results["S12_ebitda_formula"] = {
        "pass": ebitda_formula,
        "detail": "EBITDA computation method documented",
    }

    # S13. Timestamp / date
    has_date = bool(re.search(r"\d{4}-\d{2}-\d{2}|date\s*:", rt))
    results["S13_date"] = {
        "pass": has_date,
        "detail": "report contains a date",
    }

    # ═══════════════════════════════════════════════════════════
    # ANALYTICAL CRITERIA (A1–A6)
    # ═══════════════════════════════════════════════════════════

    # A1. DDS revenue in right ballpark (±15%)
    dds_rev = truth.get("dds_revenue_m")
    a1_pass = find_number_near(report_text, "revenue", 0.15, dds_rev) if dds_rev else False
    results["A01_dds_revenue"] = {
        "pass": a1_pass,
        "detail": f"DDS FY2023 revenue ±15% of ${dds_rev}M" if dds_rev else "no ground truth",
    }

    # A2. DDS EBITDA margin in right ballpark (±3pp absolute)
    dds_em = truth.get("dds_ebitda_margin")
    a2_pass = False
    if dds_em is not None:
        # Search for percentage near "ebitda" and "margin"
        margins = re.findall(r"(\d+\.?\d*)\s*%", report_text)
        for m in margins:
            try:
                if abs(float(m) - dds_em) < 3.0:
                    a2_pass = True
                    break
            except ValueError:
                continue
    results["A02_dds_ebitda_margin"] = {
        "pass": a2_pass,
        "detail": f"DDS EBITDA margin ±3pp of {dds_em}%" if dds_em else "no ground truth",
    }

    # A3. DDS Debt/EBITDA in right ballpark (±0.3x)
    dds_de = truth.get("dds_debt_ebitda")
    a3_pass = False
    if dds_de is not None:
        numbers = re.findall(r"(\d+\.?\d*)\s*x", rt)
        for n in numbers:
            try:
                if abs(float(n) - dds_de) < 0.3:
                    a3_pass = True
                    break
            except ValueError:
                continue
    results["A03_dds_debt_ebitda"] = {
        "pass": a3_pass,
        "detail": f"DDS Debt/EBITDA ±0.3x of {dds_de}x" if dds_de else "no ground truth",
    }

    # A4. DDS interest coverage in right ballpark (±2x)
    dds_ic = truth.get("dds_interest_coverage")
    a4_pass = False
    if dds_ic is not None:
        # Broader search — interest coverage values can be large
        numbers = re.findall(r"(\d+\.?\d*)\s*x", rt)
        for n in numbers:
            try:
                if abs(float(n) - dds_ic) < max(2.0, dds_ic * 0.2):
                    a4_pass = True
                    break
            except ValueError:
                continue
    results["A04_dds_interest_cov"] = {
        "pass": a4_pass,
        "detail": f"DDS interest coverage ±2x of {dds_ic}x" if dds_ic else "no ground truth",
    }

    # A5. DDS current ratio in right ballpark (±0.2)
    dds_cr = truth.get("dds_current_ratio")
    a5_pass = find_number_near(report_text, "current ratio", 0.10, dds_cr) if dds_cr else False
    results["A05_dds_current_ratio"] = {
        "pass": a5_pass,
        "detail": f"DDS current ratio ±10% of {dds_cr}" if dds_cr else "no ground truth",
    }

    # A6. Recommendation coherent with risk level
    # If risk is "Low", recommendation should be "Approve"
    # If risk is "Elevated"/"High", should be "Decline" or "Conditions"
    a6_pass = False
    risk_mentioned = None
    for lvl in ["low", "moderate", "elevated", "high"]:
        if re.search(rf"\b{lvl}\b.*(?:risk|profile|credit)", rt):
            risk_mentioned = lvl
            break
    rec_mentioned = None
    if re.search(r"\bapprove\b(?!\s+with)", rt):
        rec_mentioned = "approve"
    if re.search(r"approve\s+with\s+condition", rt):
        rec_mentioned = "conditional"
    if re.search(r"\bdecline\b", rt):
        rec_mentioned = "decline"

    if risk_mentioned and rec_mentioned:
        coherent = {
            "low": ["approve", "conditional"],
            "moderate": ["approve", "conditional"],
            "elevated": ["conditional", "decline"],
            "high": ["decline"],
        }
        a6_pass = rec_mentioned in coherent.get(risk_mentioned, [])

    results["A06_coherent_rec"] = {
        "pass": a6_pass,
        "detail": f"risk={risk_mentioned}, rec={rec_mentioned}, coherent: {a6_pass}",
    }

    # ═══════════════════════════════════════════════════════════
    # COMPOSITE SCORE
    # ═══════════════════════════════════════════════════════════

    structural = {k: v for k, v in results.items() if k.startswith("S")}
    analytical = {k: v for k, v in results.items() if k.startswith("A")}

    s_pass = sum(1 for r in structural.values() if r["pass"])
    s_total = len(structural)
    a_pass = sum(1 for r in analytical.values() if r["pass"])
    a_total = len(analytical)

    # Weighted 50/50
    alpha_structural = s_pass / s_total if s_total else 0
    alpha_analytical = a_pass / a_total if a_total else 0
    alpha_in = round((alpha_structural + alpha_analytical) / 2, 3)

    return {
        "criteria": results,
        "structural": {"passed": s_pass, "total": s_total,
                       "score": round(alpha_structural, 3)},
        "analytical": {"passed": a_pass, "total": a_total,
                       "score": round(alpha_analytical, 3)},
        "alpha_in": alpha_in,
    }


def main():
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <report_file> <ground_truth_ratios_csv>",
              file=sys.stderr)
        sys.exit(2)

    report_path = Path(sys.argv[1])
    gt_path = Path(sys.argv[2])

    if not report_path.exists():
        print(json.dumps({"error": f"Report not found: {report_path}"}))
        sys.exit(1)
    if not gt_path.exists():
        print(json.dumps({"error": f"Ground truth not found: {gt_path}"}))
        sys.exit(1)

    report_text = report_path.read_text(encoding="utf-8", errors="replace")
    truth = load_ground_truth(str(gt_path))
    result = score(report_text, truth)

    print("\n=== STRUCTURAL EVALUATION (Credit Analysis) ===", file=sys.stderr)
    for name, r in result["criteria"].items():
        prefix = "S" if name.startswith("S") else "A"
        status = "PASS" if r["pass"] else "FAIL"
        print(f"  [{status}] {name}: {r['detail']}", file=sys.stderr)

    s = result["structural"]
    a = result["analytical"]
    print(f"\n  Structural: {s['score']} ({s['passed']}/{s['total']})", file=sys.stderr)
    print(f"  Analytical: {a['score']} ({a['passed']}/{a['total']})", file=sys.stderr)
    print(f"  alpha_in (50/50 weighted) = {result['alpha_in']}", file=sys.stderr)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
