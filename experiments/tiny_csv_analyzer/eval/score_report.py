#!/usr/bin/env python3
"""Structural scoring of a CSV analysis report against the held-out dataset.

Reads the report file produced by the agent's system and checks whether each
required section from the target artefact is present and correct.  Returns a
JSON object with per-criterion pass/fail and an overall alpha_in score.

Usage:
    python score_report.py <report_file> <csv_file>

The CSV file is the held-out evaluation dataset — used to compute ground-truth
values that the report should contain.
"""

import json
import re
import sys
from pathlib import Path

import warnings
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore", message="Could not infer format")


# ── Ground-truth computation ──────────────────────────────────────────────────

def ground_truth(csv_path: str) -> dict:
    """Compute the facts the report should contain."""
    df = pd.read_csv(csv_path)

    nrows, ncols = df.shape

    # Column-type ground truth (what a correct type-inference engine should find)
    col_types = {}
    for col in df.columns:
        s = df[col]
        if s.dtype == bool or set(s.dropna().unique()) <= {True, False, "True", "False"}:
            col_types[col] = "boolean"
        elif pd.api.types.is_integer_dtype(s):
            col_types[col] = "integer"
        elif pd.api.types.is_float_dtype(s):
            col_types[col] = "numeric"
        else:
            # Try datetime parse
            try:
                pd.to_datetime(s.dropna().head(20))
                col_types[col] = "datetime"
            except (ValueError, TypeError):
                col_types[col] = "categorical"

    # Null counts per column
    null_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    cols_with_nulls = {c for c, n in null_counts.items() if n > 0}

    # Outliers in numeric columns (IQR method)
    outlier_cols = {}
    for col in df.select_dtypes(include=[np.number]).columns:
        s = df[col].dropna()
        if len(s) == 0:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        n_outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        if n_outliers > 0:
            outlier_cols[col] = n_outliers

    return {
        "nrows": nrows,
        "ncols": ncols,
        "col_types": col_types,
        "null_counts": null_counts,
        "cols_with_nulls": cols_with_nulls,
        "outlier_cols": outlier_cols,
    }


# ── Scoring criteria ─────────────────────────────────────────────────────────

def score(report_text: str, truth: dict) -> dict:
    """Score the report against ground truth.  Returns per-criterion results."""
    rt = report_text.lower()
    results = {}

    # 1. Report header: mentions row count and column count
    #    Accept both "2999" and "2,999" formats
    def num_present(n: int, text: str) -> bool:
        plain = str(n)
        with_commas = f"{n:,}"
        return plain in text or with_commas in text

    results["header_rows"] = {
        "pass": num_present(truth["nrows"], report_text),
        "detail": f"expected {truth['nrows']} rows mentioned",
    }
    results["header_cols"] = {
        "pass": num_present(truth["ncols"], report_text),
        "detail": f"expected {truth['ncols']} columns mentioned",
    }

    # 2. Column profile section exists
    has_profile_section = any(
        kw in rt for kw in ["column profile", "column summary", "columns", "profile"]
    )
    results["column_profile_section"] = {
        "pass": has_profile_section,
        "detail": "report contains a column profiling section",
    }

    # 3. Type detection: check that at least 3 of the 5 type categories appear
    type_keywords = {
        "integer": ["integer", "int64", "int32", "int "],
        "numeric": ["numeric", "float", "decimal", "continuous"],
        "categorical": ["categorical", "category", "string", "object", "nominal"],
        "datetime": ["datetime", "date", "timestamp", "temporal"],
        "boolean": ["boolean", "bool", "binary", "logical"],
    }
    types_detected = []
    for tname, keywords in type_keywords.items():
        if any(kw in rt for kw in keywords):
            types_detected.append(tname)
    results["type_diversity"] = {
        "pass": len(types_detected) >= 3,
        "detail": f"detected types: {types_detected} (need ≥3 of 5)",
    }

    # 4. Null reporting: mentions null/missing counts
    has_null_reporting = any(
        kw in rt for kw in ["null", "missing", "na ", "n/a", "nan"]
    )
    results["null_reporting"] = {
        "pass": has_null_reporting,
        "detail": "report mentions null/missing values",
    }

    # 5. Null accuracy: for columns with heavy nulls, check counts are roughly right
    # Check if the report mentions the approximate null counts for high-null columns
    heavy_null_cols = {c: n for c, n in truth["null_counts"].items() if n > 100}
    heavy_null_found = 0
    for col, expected_n in heavy_null_cols.items():
        # Look for the column name near a number close to expected
        col_pattern = re.escape(col.lower())
        # Search for column name in report
        if col.lower() in rt:
            # Find numbers near the column name (within 200 chars)
            col_positions = [m.start() for m in re.finditer(col_pattern, rt)]
            for pos in col_positions:
                window = report_text[max(0, pos - 50) : pos + 200]
                numbers = [int(x) for x in re.findall(r"\b(\d+)\b", window)]
                # Accept if any number is within 10% of expected
                for num in numbers:
                    if abs(num - expected_n) / max(expected_n, 1) < 0.10:
                        heavy_null_found += 1
                        break
                else:
                    continue
                break
    results["null_accuracy"] = {
        "pass": heavy_null_found >= len(heavy_null_cols) * 0.5 if heavy_null_cols else True,
        "detail": f"found {heavy_null_found}/{len(heavy_null_cols)} heavy-null columns with correct counts",
    }

    # 6. Anomaly / outlier section exists
    has_anomaly_section = any(
        kw in rt for kw in ["anomal", "outlier", "unusual", "extreme"]
    )
    results["anomaly_section"] = {
        "pass": has_anomaly_section,
        "detail": "report contains an anomaly/outlier section",
    }

    # 7. Outlier detection: mentions at least one column with outliers
    outlier_cols_mentioned = 0
    for col in truth["outlier_cols"]:
        if col.lower() in rt:
            # Check if outlier-related word is near column name
            col_positions = [m.start() for m in re.finditer(re.escape(col.lower()), rt)]
            for pos in col_positions:
                window = rt[max(0, pos - 100) : pos + 200]
                if any(kw in window for kw in ["outlier", "anomal", "iqr", "extreme"]):
                    outlier_cols_mentioned += 1
                    break
    results["outlier_detection"] = {
        "pass": outlier_cols_mentioned >= 1,
        "detail": f"found {outlier_cols_mentioned}/{len(truth['outlier_cols'])} outlier columns mentioned with context",
    }

    # 8. Data quality score: a percentage or score summarizing quality
    quality_patterns = [
        r"(?:data\s*)?quality\s*(?:score)?[\s:]*\d+\.?\d*\s*%",
        r"\d+\.?\d*\s*%\s*(?:data\s*)?quality",
        r"quality\s*score",
        r"data\s*quality",
    ]
    has_quality_score = any(re.search(p, rt) for p in quality_patterns)
    results["quality_score"] = {
        "pass": has_quality_score,
        "detail": "report contains a data quality score",
    }

    # 9. Timestamp: report includes a generation timestamp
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

    # 10. Report written to file (checked externally — always pass here,
    #     the runner checks this before calling score)
    results["output_file"] = {
        "pass": True,
        "detail": "report was written to a file (verified by runner)",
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


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <report_file> <csv_file>", file=sys.stderr)
        sys.exit(2)

    report_path = Path(sys.argv[1])
    csv_path = Path(sys.argv[2])

    if not report_path.exists():
        print(json.dumps({"error": f"Report file not found: {report_path}"}))
        sys.exit(1)
    if not csv_path.exists():
        print(json.dumps({"error": f"CSV file not found: {csv_path}"}))
        sys.exit(1)

    report_text = report_path.read_text(encoding="utf-8", errors="replace")
    truth = ground_truth(str(csv_path))
    result = score(report_text, truth)

    # Print human-readable summary to stderr
    print("\n=== STRUCTURAL EVALUATION ===", file=sys.stderr)
    for name, r in result["criteria"].items():
        status = "PASS" if r["pass"] else "FAIL"
        print(f"  [{status}] {name}: {r['detail']}", file=sys.stderr)
    print(f"\n  alpha_in = {result['alpha_in']} ({result['passed']}/{result['total']})", file=sys.stderr)

    # Print JSON to stdout (for machine consumption)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
