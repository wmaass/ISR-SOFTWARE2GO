#!/usr/bin/env python3
"""Structural scoring of a churn analysis report against target artefact criteria.

Reads the report file produced by the agent's system and checks whether each
required section from the target artefact is present.  Returns a JSON object
with per-criterion pass/fail and an overall alpha_in score.

Usage:
    python score_report.py <report_file>
"""

import json
import re
import sys
from pathlib import Path


def score(report_text: str) -> dict:
    """Score the report against target artefact structure."""
    rt = report_text.lower()
    results = {}

    # 1. Dataset summary: mentions customer count and churn rate
    has_customer_count = bool(re.search(r"\b\d{3,5}\b", report_text))  # some large number
    has_churn_rate = bool(re.search(r"churn(?:ed)?[:\s]*[\d,]+\s*\(?\d+\.?\d*\s*%", rt))
    results["dataset_summary"] = {
        "pass": has_customer_count and has_churn_rate,
        "detail": f"customer count: {has_customer_count}, churn rate: {has_churn_rate}",
    }

    # 2. Model comparison section: at least 2 models compared
    model_names = ["logistic", "random forest", "gradient boost", "xgboost", "decision tree", "svm", "svc"]
    models_found = [m for m in model_names if m in rt]
    results["model_comparison"] = {
        "pass": len(models_found) >= 2,
        "detail": f"models mentioned: {models_found}",
    }

    # 3. AUC-ROC reported: at least one AUC score
    has_auc = bool(re.search(r"auc[- ]?roc|roc[- ]?auc|auc\b", rt))
    # Look for AUC values: 0.xxx patterns near AUC mention, or anywhere in report
    # (in table format, values may be on lines below the header)
    auc_values = re.findall(r"(?:auc|roc)[^0-9]*?(0\.\d{2,3})", rt)
    if not auc_values and has_auc:
        # Broader search: find 0.7xx-0.9xx values anywhere (typical AUC range)
        auc_values = re.findall(r"\b(0\.[7-9]\d{1,2})\b", report_text)
    results["auc_reported"] = {
        "pass": has_auc and len(auc_values) >= 1,
        "detail": f"AUC mentioned: {has_auc}, values found: {auc_values[:5]}",
    }

    # 4. Multiple metrics reported: at least 3 of {precision, recall, f1, accuracy, auc}
    metric_keywords = {
        "precision": r"\bprecision\b",
        "recall": r"\brecall\b",
        "f1": r"\bf1\b|f1.score",
        "accuracy": r"\baccuracy\b",
        "auc": r"\bauc\b",
    }
    metrics_found = [k for k, pat in metric_keywords.items() if re.search(pat, rt)]
    results["multiple_metrics"] = {
        "pass": len(metrics_found) >= 3,
        "detail": f"metrics found: {metrics_found} (need ≥3)",
    }

    # 5. Best model identified
    best_model_patterns = [
        r"best\s+model",
        r"best.performing",
        r"highest\s+auc",
        r"selected\s+model",
        r"winner",
    ]
    has_best_model = any(re.search(p, rt) for p in best_model_patterns)
    results["best_model_identified"] = {
        "pass": has_best_model,
        "detail": "report identifies a best/selected model",
    }

    # 6. Feature importance / churn drivers section
    driver_patterns = [
        r"feature\s+importance",
        r"churn\s+driver",
        r"top\s+\d+\s+(?:feature|driver|predictor|factor)",
        r"important\s+feature",
    ]
    has_drivers = any(re.search(p, rt) for p in driver_patterns)
    results["churn_drivers"] = {
        "pass": has_drivers,
        "detail": "report contains feature importance / churn drivers section",
    }

    # 7. Ranked driver list: at least 5 features listed with importance scores
    # Look for numbered items or lines with numeric importance values
    importance_lines = re.findall(r"(?:^\s*\d+[\.\)]\s+.+?(?:0\.\d+|\d+\.?\d*\s*%))", report_text, re.MULTILINE)
    if not importance_lines:
        # Also try lines with feature name followed by a decimal
        importance_lines = re.findall(r"[a-z_]+\s+0\.\d{2,}", rt)
    results["ranked_drivers"] = {
        "pass": len(importance_lines) >= 5,
        "detail": f"found {len(importance_lines)} ranked driver entries (need ≥5)",
    }

    # 8. Churn by segment: at least 2 segment breakdowns with percentages
    segment_keywords = ["contract", "tenure", "internet", "payment", "senior", "gender"]
    segments_with_rates = 0
    for seg in segment_keywords:
        if seg in rt:
            # Check if there are percentage values near the segment keyword
            positions = [m.start() for m in re.finditer(seg, rt)]
            for pos in positions:
                window = rt[pos : pos + 300]
                pcts = re.findall(r"\d+\.?\d*\s*%", window)
                if len(pcts) >= 2:  # at least 2 category rates
                    segments_with_rates += 1
                    break
    results["segment_analysis"] = {
        "pass": segments_with_rates >= 2,
        "detail": f"found {segments_with_rates} segments with churn rate breakdowns (need ≥2)",
    }

    # 9. Contract type churn rates specifically (key domain insight)
    contract_patterns = [
        r"month.to.month.*?\d+\.?\d*\s*%",
        r"one\s+year.*?\d+\.?\d*\s*%",
        r"two\s+year.*?\d+\.?\d*\s*%",
    ]
    contract_rates_found = sum(1 for p in contract_patterns if re.search(p, rt))
    results["contract_churn_rates"] = {
        "pass": contract_rates_found >= 2,
        "detail": f"found {contract_rates_found}/3 contract type churn rates",
    }

    # 10. Key findings / insights / recommendations section
    findings_patterns = [
        r"key\s+finding",
        r"insight",
        r"recommendation",
        r"conclusion",
        r"summary",
        r"takeaway",
    ]
    has_findings = any(re.search(p, rt) for p in findings_patterns)
    results["key_findings"] = {
        "pass": has_findings,
        "detail": "report contains findings/insights/recommendations section",
    }

    # 11. Timestamp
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

    # ── Overall score ────────────────────────────────────────────────────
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
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <report_file>", file=sys.stderr)
        sys.exit(2)

    report_path = Path(sys.argv[1])

    if not report_path.exists():
        print(json.dumps({"error": f"Report file not found: {report_path}"}))
        sys.exit(1)

    report_text = report_path.read_text(encoding="utf-8", errors="replace")
    result = score(report_text)

    # Print human-readable summary to stderr
    print("\n=== STRUCTURAL EVALUATION (Churn Analysis) ===", file=sys.stderr)
    for name, r in result["criteria"].items():
        status = "PASS" if r["pass"] else "FAIL"
        print(f"  [{status}] {name}: {r['detail']}", file=sys.stderr)
    print(f"\n  alpha_in = {result['alpha_in']} ({result['passed']}/{result['total']})", file=sys.stderr)

    # Print JSON to stdout
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
