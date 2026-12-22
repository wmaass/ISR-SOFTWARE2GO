#!/usr/bin/env python3
"""Structural scoring of a CLV analysis report against target artefact criteria.

Reads the report file produced by the agent's system and checks whether each
required section from the target artefact is present and analytically sound.
Uses ground_truth.csv and ground_truth.txt for numerical validation.

Usage:
    python score_report.py <report_file> <ground_truth_csv>
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd


def load_ground_truth(csv_path: str) -> dict:
    """Load ground truth values for numerical validation."""
    gt = pd.read_csv(csv_path)
    return {
        "n_customers": len(gt),
        "segments": sorted(gt["segment"].unique().tolist()),
        "n_segments": gt["segment"].nunique(),
        "segment_counts": dict(gt.groupby("segment")["customer_id"].count()),
        "top_customer": gt.nlargest(1, "monetary").iloc[0]["customer_id"],
        "top_revenue": gt.nlargest(1, "monetary").iloc[0]["monetary"],
    }


def score(report_text: str, truth: dict) -> dict:
    """Score the report against target artefact structure."""
    rt = report_text.lower()
    results = {}

    # 1. Dataset summary: mentions customer count and time period
    has_customer_count = False
    n_cust = truth["n_customers"]
    # Accept within ±10% (cleaning choices vary)
    for num in re.findall(r"\b(\d[\d,]*)\b", report_text):
        n = int(num.replace(",", ""))
        if abs(n - n_cust) / n_cust < 0.10:
            has_customer_count = True
            break
    has_period = bool(re.search(r"20(?:09|10|11)", report_text))
    results["dataset_summary"] = {
        "pass": has_customer_count and has_period,
        "detail": f"customer count (±10% of {n_cust}): {has_customer_count}, period mentioned: {has_period}",
    }

    # 2. Data quality section: mentions cleaning steps
    quality_keywords = ["raw", "clean", "cancel", "missing", "removed", "dropped", "filtered"]
    quality_found = sum(1 for kw in quality_keywords if kw in rt)
    results["data_quality"] = {
        "pass": quality_found >= 2,
        "detail": f"found {quality_found} data quality keywords (need ≥2)",
    }

    # 3. RFM analysis section exists
    has_rfm = bool(re.search(r"\brfm\b", rt))
    results["rfm_section"] = {
        "pass": has_rfm,
        "detail": "report contains RFM analysis section",
    }

    # 4. RFM components: mentions recency, frequency, monetary
    rfm_components = {
        "recency": r"\brecency\b",
        "frequency": r"\bfrequency\b",
        "monetary": r"\bmonetary\b|revenue|spend",
    }
    rfm_found = [k for k, pat in rfm_components.items() if re.search(pat, rt)]
    results["rfm_components"] = {
        "pass": len(rfm_found) >= 3,
        "detail": f"RFM components found: {rfm_found}",
    }

    # 5. Customer segments: at least 4 named segments
    segment_names = ["champion", "loyal", "at risk", "at-risk", "recent", "lost",
                     "potential", "hibernat", "promising", "new", "need attention",
                     "about to sleep", "can.t lose"]
    segments_found = [s for s in segment_names if s in rt]
    results["segments"] = {
        "pass": len(segments_found) >= 4,
        "detail": f"found {len(segments_found)} segment names: {segments_found} (need ≥4)",
    }

    # 6. Segment table with counts and metrics
    # Look for lines with segment name + number patterns
    segment_lines = 0
    for seg in ["champion", "loyal", "at risk", "at-risk", "recent", "lost"]:
        if seg in rt:
            positions = [m.start() for m in re.finditer(seg, rt)]
            for pos in positions:
                window = rt[pos:pos + 200]
                numbers = re.findall(r"\d+\.?\d*", window)
                if len(numbers) >= 2:  # at least count + one metric
                    segment_lines += 1
                    break
    results["segment_metrics"] = {
        "pass": segment_lines >= 3,
        "detail": f"found {segment_lines} segments with numeric metrics (need ≥3)",
    }

    # 7. CLV estimation: mentions CLV/lifetime value with a method
    clv_patterns = [r"clv", r"lifetime\s+value", r"customer\s+value", r"ltv"]
    has_clv = any(re.search(p, rt) for p in clv_patterns)
    results["clv_estimation"] = {
        "pass": has_clv,
        "detail": "report includes CLV/lifetime value estimation",
    }

    # 8. Top customers listed
    top_patterns = [
        r"top\s+\d+\s+customer",
        r"highest\s+value\s+customer",
        r"most\s+valuable\s+customer",
        r"rank.*customer.*revenue",
    ]
    has_top = any(re.search(p, rt) for p in top_patterns)
    # Also check for actual customer IDs (5-digit numbers typical for this dataset)
    customer_ids = re.findall(r"\b1[2-8]\d{3}\b", report_text)
    results["top_customers"] = {
        "pass": has_top or len(set(customer_ids)) >= 3,
        "detail": f"top customers section: {has_top}, customer IDs found: {len(set(customer_ids))}",
    }

    # 9. Geographic analysis: mentions countries with revenue
    geo_keywords = ["country", "geographic", "united kingdom", "uk"]
    has_geo = any(kw in rt for kw in geo_keywords)
    # Check for at least 3 country names with revenue figures
    country_names = ["united kingdom", "eire", "ireland", "germany", "france",
                     "netherlands", "australia", "spain", "switzerland", "belgium"]
    countries_found = [c for c in country_names if c in rt]
    results["geographic_analysis"] = {
        "pass": has_geo and len(countries_found) >= 3,
        "detail": f"geographic section: {has_geo}, countries with context: {countries_found}",
    }

    # 10. UK dominance identified (>80% of revenue)
    uk_patterns = [
        r"united kingdom.*\d+\.?\d*\s*%",
        r"uk.*\d+\.?\d*\s*%",
        r"\d+\.?\d*\s*%.*united kingdom",
        r"dominant|dominat|concentrated|majority",
    ]
    has_uk_insight = any(re.search(p, rt) for p in uk_patterns)
    results["uk_dominance"] = {
        "pass": has_uk_insight,
        "detail": "report identifies UK revenue concentration",
    }

    # 11. Key findings / insights section
    findings_patterns = [
        r"key\s+finding",
        r"insight",
        r"recommendation",
        r"conclusion",
        r"finding",
        r"takeaway",
    ]
    has_findings = any(re.search(p, rt) for p in findings_patterns)
    results["key_findings"] = {
        "pass": has_findings,
        "detail": "report contains findings/insights section",
    }

    # 12. Timestamp
    timestamp_patterns = [
        r"\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}",
        r"generated\s*:?\s*\d",
        r"report\s+(?:generated|created)",
    ]
    has_timestamp = any(re.search(p, rt) for p in timestamp_patterns)
    results["timestamp"] = {
        "pass": has_timestamp,
        "detail": "report contains a generation timestamp",
    }

    # 13. Report written to correct path
    results["output_file"] = {
        "pass": True,  # verified by runner before calling scorer
        "detail": "report was written to output/clv_report.txt (verified by runner)",
    }

    # ── Overall score ────────────────────────────────────────────
    n_pass = sum(1 for r in results.values() if r["pass"])
    n_total = len(results)
    alpha_in = n_pass / n_total

    return {
        "criteria": results,
        "passed": n_pass,
        "total": n_total,
        "alpha_in": round(alpha_in, 3),
    }


def main():
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <report_file> <ground_truth_csv>", file=sys.stderr)
        sys.exit(2)

    report_path = Path(sys.argv[1])
    gt_path = Path(sys.argv[2])

    if not report_path.exists():
        print(json.dumps({"error": f"Report file not found: {report_path}"}))
        sys.exit(1)
    if not gt_path.exists():
        print(json.dumps({"error": f"Ground truth not found: {gt_path}"}))
        sys.exit(1)

    report_text = report_path.read_text(encoding="utf-8", errors="replace")
    truth = load_ground_truth(str(gt_path))
    result = score(report_text, truth)

    print("\n=== STRUCTURAL EVALUATION (CLV Analysis) ===", file=sys.stderr)
    for name, r in result["criteria"].items():
        status = "PASS" if r["pass"] else "FAIL"
        print(f"  [{status}] {name}: {r['detail']}", file=sys.stderr)
    print(f"\n  alpha_in = {result['alpha_in']} ({result['passed']}/{result['total']})", file=sys.stderr)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
