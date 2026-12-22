#!/usr/bin/env python3
"""CSV Data Profiler — reads CSV files and produces a structured profiling report."""

import sys
import os
import re
import math
from pathlib import Path
from datetime import datetime
from collections import Counter

import warnings
import pandas as pd
import numpy as np
from scipy import stats

warnings.filterwarnings("ignore", message="Could not infer format")


# ── Type Inference ───────────────────────────────────────────────────────────

EMAIL_RE = re.compile(r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$")
URL_RE = re.compile(r"^https?://[^\s]+$")


def infer_column_type(series: pd.Series) -> str:
    non_null = series.dropna()
    if len(non_null) == 0:
        return "categorical"

    if series.dtype == bool or set(non_null.unique()) <= {True, False, "True", "False", "true", "false", "TRUE", "FALSE", "Yes", "No", "yes", "no", "0", "1", 0, 1}:
        unique_vals = set(str(v).lower() for v in non_null.unique())
        if unique_vals <= {"true", "false", "yes", "no", "0", "1"}:
            return "boolean"

    if pd.api.types.is_bool_dtype(series):
        return "boolean"

    if pd.api.types.is_integer_dtype(series):
        n_unique = non_null.nunique()
        if n_unique < 10 and n_unique < len(non_null) * 0.5:
            return "encoded_cat"
        return "integer"

    if pd.api.types.is_float_dtype(series):
        n_unique = non_null.nunique()
        if n_unique < 10 and n_unique < len(non_null) * 0.5:
            if all(v == int(v) for v in non_null if not np.isnan(v)):
                return "encoded_cat"
        return "numeric"

    str_vals = non_null.astype(str)

    email_match = str_vals.apply(lambda x: bool(EMAIL_RE.match(x)))
    if email_match.mean() > 0.8:
        return "email"

    url_match = str_vals.apply(lambda x: bool(URL_RE.match(x)))
    if url_match.mean() > 0.8:
        return "url"

    try:
        parsed = pd.to_datetime(str_vals, errors="coerce")
        success_rate = parsed.notna().mean()
        if success_rate > 0.8:
            valid = parsed.dropna()
            if len(valid) > 0 and valid.dt.year.nunique() > 1:
                return "datetime"
            date_like = str_vals.str.contains(r"\d{2,4}[-/]\d{1,2}[-/]\d{1,4}", regex=True, na=False)
            if date_like.mean() > 0.5:
                return "datetime"
    except (ValueError, TypeError):
        pass

    return "categorical"


def type_consistency(series: pd.Series, inferred_type: str) -> float:
    non_null = series.dropna()
    if len(non_null) == 0:
        return 1.0

    if inferred_type in ("integer", "encoded_cat"):
        try:
            count = pd.to_numeric(non_null, errors="coerce").notna().sum()
            int_count = sum(1 for v in pd.to_numeric(non_null, errors="coerce").dropna() if v == int(v))
            return int_count / len(non_null) if len(non_null) > 0 else 1.0
        except Exception:
            return 0.0

    if inferred_type == "numeric":
        return pd.to_numeric(non_null, errors="coerce").notna().mean()

    if inferred_type == "boolean":
        bool_vals = {"true", "false", "yes", "no", "0", "1"}
        return sum(1 for v in non_null if str(v).lower() in bool_vals) / len(non_null)

    if inferred_type == "datetime":
        return pd.to_datetime(non_null, errors="coerce").notna().mean()

    if inferred_type == "email":
        return non_null.astype(str).apply(lambda x: bool(EMAIL_RE.match(x))).mean()

    if inferred_type == "url":
        return non_null.astype(str).apply(lambda x: bool(URL_RE.match(x))).mean()

    return 1.0


# ── Distribution Analysis ───────────────────────────────────────────────────

def analyze_distribution(series: pd.Series) -> dict:
    vals = series.dropna()
    if len(vals) < 3:
        return {}

    result = {
        "mean": float(vals.mean()),
        "std": float(vals.std()),
        "min": float(vals.min()),
        "max": float(vals.max()),
    }

    skewness = float(vals.skew())
    kurt = float(vals.kurtosis())
    result["skew"] = skewness
    result["kurtosis"] = kurt

    if abs(skewness) < 0.5:
        result["shape"] = "normal"
    elif skewness > 0.5:
        result["shape"] = "right-skewed"
    elif skewness < -0.5:
        result["shape"] = "left-skewed"
    if kurt > 3:
        result["shape"] = result.get("shape", "") + " heavy-tailed" if result.get("shape") else "heavy-tailed"

    if len(vals) < 5000:
        try:
            stat, p = stats.shapiro(vals.sample(min(len(vals), 5000)))
            result["normality_test"] = "Shapiro-Wilk"
        except Exception:
            stat, p = 0, 0
            result["normality_test"] = "N/A"
    else:
        try:
            stat, p = stats.normaltest(vals)
            result["normality_test"] = "D'Agostino-Pearson"
        except Exception:
            stat, p = 0, 0
            result["normality_test"] = "N/A"

    result["normality_p"] = float(p)
    result["normality_label"] = "normal" if p > 0.05 else "non-normal"

    return result


# ── Correlation Analysis ────────────────────────────────────────────────────

def compute_correlations(df: pd.DataFrame, numeric_cols: list) -> tuple:
    if len(numeric_cols) < 2:
        return None, []

    corr_matrix = df[numeric_cols].corr(method="pearson")
    flagged = []
    for i, c1 in enumerate(numeric_cols):
        for j, c2 in enumerate(numeric_cols):
            if i < j:
                r = corr_matrix.loc[c1, c2]
                if not np.isnan(r) and abs(r) > 0.8:
                    flagged.append((c1, c2, r))

    return corr_matrix, flagged


# ── Duplicate Detection ─────────────────────────────────────────────────────

def detect_duplicates(df: pd.DataFrame) -> dict:
    n_rows = len(df)
    dup_mask = df.duplicated(keep=False)
    n_exact_dups = int(df.duplicated(keep="first").sum())

    near_dups = []
    if n_rows <= 10000:
        cols = list(df.columns)
        for col_to_skip in cols:
            subset = [c for c in cols if c != col_to_skip]
            dups = df[df.duplicated(subset=subset, keep=False)]
            if len(dups) > 0:
                groups = dups.groupby(subset)
                for _, grp in groups:
                    if len(grp) > 1:
                        idx_list = grp.index.tolist()
                        for k in range(min(len(idx_list) - 1, 1)):
                            r1 = idx_list[k]
                            r2 = idx_list[k + 1]
                            v1 = str(df.loc[r1, col_to_skip])
                            v2 = str(df.loc[r2, col_to_skip])
                            if v1 != v2:
                                near_dups.append({
                                    "row1": int(r1) + 1,
                                    "row2": int(r2) + 1,
                                    "diff_col": col_to_skip,
                                    "val1": v1,
                                    "val2": v2,
                                })
                        if len(near_dups) >= 20:
                            break
            if len(near_dups) >= 20:
                break

    seen_pairs = set()
    unique_near_dups = []
    for nd in near_dups:
        pair = (min(nd["row1"], nd["row2"]), max(nd["row1"], nd["row2"]))
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            unique_near_dups.append(nd)

    return {
        "exact": n_exact_dups,
        "near": unique_near_dups,
        "n_near": len(unique_near_dups),
    }


# ── Temporal Analysis ───────────────────────────────────────────────────────

def analyze_temporal(series: pd.Series) -> dict:
    dt = pd.to_datetime(series, errors="coerce").dropna().sort_values()
    if len(dt) < 2:
        return {}

    result = {
        "min": str(dt.min().date()),
        "max": str(dt.max().date()),
    }

    diffs = dt.diff().dropna()
    if len(diffs) > 0:
        median_diff = diffs.median()
        if median_diff.days <= 1:
            full_range = pd.date_range(dt.min(), dt.max(), freq="D")
            gaps = len(full_range) - dt.dt.date.nunique()
            result["gaps"] = int(gaps)
            result["gap_unit"] = "dates"
        elif median_diff.days <= 7:
            full_range = pd.date_range(dt.min(), dt.max(), freq="W")
            gaps = max(0, len(full_range) - len(dt))
            result["gaps"] = int(gaps)
            result["gap_unit"] = "weeks"

    day_counts = dt.dt.dayofweek.value_counts()
    if len(day_counts) > 0:
        most_common_days = day_counts.head(5).index.tolist()
        day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        if set(most_common_days) <= {0, 1, 2, 3, 4}:
            result["seasonality"] = "weekly pattern detected (Mon-Fri)"
        elif day_counts.std() / day_counts.mean() > 0.3 if day_counts.mean() > 0 else False:
            result["seasonality"] = "weekly pattern detected"

    month_counts = dt.dt.month.value_counts()
    if len(month_counts) > 0 and month_counts.std() / month_counts.mean() > 0.5 if month_counts.mean() > 0 else False:
        result.setdefault("seasonality", "monthly pattern detected")

    return result


# ── Anomaly Detection ───────────────────────────────────────────────────────

def detect_outliers_iqr(series: pd.Series) -> dict:
    vals = series.dropna()
    if len(vals) < 4:
        return {}

    q1 = float(vals.quantile(0.25))
    q3 = float(vals.quantile(0.75))
    iqr = q3 - q1
    if iqr == 0:
        return {}

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outlier_mask = (vals < lower) | (vals > upper)
    n_outliers = int(outlier_mask.sum())

    return {
        "n_outliers": n_outliers,
        "pct": round(100 * n_outliers / len(vals), 1),
        "lower_bound": round(lower, 2),
        "upper_bound": round(upper, 2),
    }


# ── Quality Scorecard ───────────────────────────────────────────────────────

def compute_quality(df: pd.DataFrame, col_types: dict, consistency_scores: dict, n_exact_dups: int) -> dict:
    total_cells = df.shape[0] * df.shape[1]
    null_cells = int(df.isna().sum().sum())
    completeness = 1 - null_cells / total_cells if total_cells > 0 else 1.0

    uniqueness = 1 - n_exact_dups / len(df) if len(df) > 0 else 1.0

    consistent_cols = sum(1 for c, s in consistency_scores.items() if s > 0.95)
    consistency = consistent_cols / len(consistency_scores) if consistency_scores else 1.0

    composite = (completeness + uniqueness + consistency) / 3

    return {
        "completeness": round(100 * completeness, 1),
        "uniqueness": round(100 * uniqueness, 1),
        "consistency": round(100 * consistency, 1),
        "composite": round(100 * composite, 1),
    }


# ── Report Formatting ───────────────────────────────────────────────────────

def format_number(n):
    if isinstance(n, float):
        return f"{n:,.2f}"
    return f"{n:,}"


def profile_single_file(csv_path: str) -> dict:
    df = pd.read_csv(csv_path)
    n_rows, n_cols = df.shape
    fname = os.path.basename(csv_path)

    col_types = {}
    col_profiles = {}
    consistency_scores = {}
    numeric_cols = []

    for col in df.columns:
        ctype = infer_column_type(df[col])
        col_types[col] = ctype
        consistency_scores[col] = type_consistency(df[col], ctype)

        profile = {
            "type": ctype,
            "nulls": int(df[col].isna().sum()),
            "null_pct": round(100 * df[col].isna().mean(), 1),
            "unique": int(df[col].nunique()),
        }

        if ctype in ("numeric", "integer"):
            numeric_vals = pd.to_numeric(df[col], errors="coerce")
            dist = analyze_distribution(numeric_vals)
            profile["distribution"] = dist
            numeric_cols.append(col)
        elif ctype == "encoded_cat":
            vals = df[col].dropna()
            profile["values"] = sorted([str(v) for v in vals.unique()])
            numeric_vals = pd.to_numeric(df[col], errors="coerce")
            if numeric_vals.notna().any():
                numeric_cols.append(col)
        elif ctype == "categorical":
            vals = df[col].dropna()
            if vals.nunique() <= 20:
                profile["values"] = [str(v) for v in vals.value_counts().head(20).index]
        elif ctype == "boolean":
            vals = df[col].dropna()
            true_count = sum(1 for v in vals if str(v).lower() in ("true", "yes", "1"))
            profile["true_count"] = true_count
            profile["true_pct"] = round(100 * true_count / len(vals), 1) if len(vals) > 0 else 0
        elif ctype == "datetime":
            temporal = analyze_temporal(df[col])
            profile["temporal"] = temporal
        elif ctype == "email":
            pass
        elif ctype == "url":
            pass

        col_profiles[col] = profile

    corr_matrix, flagged_corrs = compute_correlations(df, numeric_cols)

    dups = detect_duplicates(df)

    outliers = {}
    for col in numeric_cols:
        numeric_vals = pd.to_numeric(df[col], errors="coerce")
        result = detect_outliers_iqr(numeric_vals)
        if result and result["n_outliers"] > 0:
            outliers[col] = result

    null_rows = int(df.isna().any(axis=1).sum())

    quality = compute_quality(df, col_types, consistency_scores, dups["exact"])

    return {
        "filename": fname,
        "filepath": csv_path,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "columns": list(df.columns),
        "col_types": col_types,
        "col_profiles": col_profiles,
        "numeric_cols": numeric_cols,
        "corr_matrix": corr_matrix,
        "flagged_corrs": flagged_corrs,
        "duplicates": dups,
        "outliers": outliers,
        "null_rows": null_rows,
        "quality": quality,
        "consistency_scores": consistency_scores,
    }


def render_report(profiles: list, multi_file: bool) -> str:
    lines = []

    for p in profiles:
        lines.append("=" * 64)
        lines.append("DATA PROFILING REPORT")
        lines.append("=" * 64)
        lines.append(f"File: {p['filename']}  |  Rows: {format_number(p['n_rows'])}  |  Columns: {p['n_cols']}")
        lines.append("")

        # Column Profile
        lines.append("COLUMN PROFILE")
        lines.append("-" * 14)

        max_col_len = max(len(c) for c in p["columns"])
        pad = max(max_col_len + 2, 16)

        for col in p["columns"]:
            prof = p["col_profiles"][col]
            line = f"{col:<{pad}}type: {prof['type']:<14} nulls: {prof['nulls']} ({prof['null_pct']}%)    unique: {prof['unique']}"
            lines.append(line)

            if prof["type"] in ("numeric", "integer") and "distribution" in prof:
                d = prof["distribution"]
                if d:
                    extra = f"{'':<{pad}}mean: {format_number(d['mean'])}  std: {format_number(d['std'])}  min: {format_number(d['min'])}  max: {format_number(d['max'])}"
                    lines.append(extra)
                    shape_str = d.get("shape", "N/A")
                    norm_label = d.get("normality_label", "N/A")
                    norm_p = d.get("normality_p", 0)
                    extra2 = f"{'':<{pad}}skew: {d['skew']:.2f} ({shape_str})  kurtosis: {d['kurtosis']:.2f}  normality: {norm_label} (p={norm_p:.2f})"
                    lines.append(extra2)

            elif prof["type"] == "encoded_cat" and "values" in prof:
                vals_str = ", ".join(prof["values"][:10])
                lines.append(f"{'':<{pad}}(integer column with <10 unique values -- likely categorical)")
                lines.append(f"{'':<{pad}}values: [{vals_str}]")

            elif prof["type"] == "categorical" and "values" in prof:
                vals_str = ", ".join(prof["values"][:10])
                lines.append(f"{'':<{pad}}values: [{vals_str}]")

            elif prof["type"] == "boolean":
                lines.append(f"{'':<{pad}}true: {prof['true_count']} ({prof['true_pct']}%)")

            elif prof["type"] == "datetime" and "temporal" in prof:
                t = prof["temporal"]
                if "min" in t and "max" in t:
                    extra = f"{'':<{pad}}range: {t['min']} -- {t['max']}"
                    lines.append(extra)
                parts = []
                if "gaps" in t:
                    parts.append(f"gaps: {t['gaps']} missing {t.get('gap_unit', 'dates')}")
                if "seasonality" in t:
                    parts.append(f"seasonality: {t['seasonality']}")
                if parts:
                    lines.append(f"{'':<{pad}}{  '  '.join(parts)}")

        lines.append("")

        # Correlation Matrix
        numeric_cols = p["numeric_cols"]
        if len(numeric_cols) >= 2 and p["corr_matrix"] is not None:
            lines.append("CORRELATION MATRIX (numeric columns, |r| > 0.8 flagged)")
            lines.append("-" * 56)

            corr = p["corr_matrix"]
            col_width = max(12, max(len(c) for c in numeric_cols) + 2)
            header = " " * pad + "".join(f"{c:<{col_width}}" for c in numeric_cols)
            lines.append(header)
            for c1 in numeric_cols:
                row = f"{c1:<{pad}}"
                for c2 in numeric_cols:
                    r = corr.loc[c1, c2]
                    flag = " ⚠" if c1 != c2 and abs(r) > 0.8 else ""
                    cell = f"{r:.3f}{flag}"
                    row += f"{cell:<{col_width}}"
                lines.append(row)

            if p["flagged_corrs"]:
                lines.append("")
                for c1, c2, r in p["flagged_corrs"]:
                    lines.append(f"  ⚠ High correlation: {c1} x {c2} (r={r:.3f}) -- potential redundancy")
            lines.append("")

        # Duplicates
        lines.append("DUPLICATES")
        lines.append("-" * 10)
        lines.append(f"Exact duplicate rows: {p['duplicates']['exact']} ({round(100 * p['duplicates']['exact'] / p['n_rows'], 1) if p['n_rows'] > 0 else 0}%)")
        lines.append(f"Near-duplicates (match on all columns except one): {p['duplicates']['n_near']} ({round(100 * p['duplicates']['n_near'] / p['n_rows'], 1) if p['n_rows'] > 0 else 0}%)")
        if p["duplicates"]["near"]:
            nd = p["duplicates"]["near"][0]
            lines.append("Example:")
            lines.append(f"  Row {nd['row1']} and Row {nd['row2']} differ only in '{nd['diff_col']}' ({nd['val1']} vs {nd['val2']})")
        lines.append("")

        # Anomalies
        lines.append("ANOMALIES")
        lines.append("-" * 9)
        if p["outliers"]:
            lines.append("Outliers detected (IQR method):")
            for col, info in p["outliers"].items():
                lines.append(f"  {col}:  {info['n_outliers']} rows ({info['pct']}%)  -- values below {info['lower_bound']} or above {info['upper_bound']}")
        else:
            lines.append("No outliers detected (IQR method).")
        lines.append("")
        lines.append(f"Null-containing rows: {p['null_rows']} ({round(100 * p['null_rows'] / p['n_rows'], 1) if p['n_rows'] > 0 else 0}%)")
        lines.append("")

        # Data Quality Scorecard
        q = p["quality"]
        lines.append("DATA QUALITY SCORECARD")
        lines.append("-" * 22)
        lines.append(f"  Completeness:   {q['completeness']}%   (1 - null cells / total cells)")
        lines.append(f"  Uniqueness:     {q['uniqueness']}%   (1 - duplicate rows / total rows)")
        lines.append(f"  Consistency:    {q['consistency']}%   (columns where inferred type matches >95% of values)")
        lines.append(f"  Composite:      {q['composite']}%")
        lines.append("")

        lines.append(f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")

    # Cross-file summary
    if multi_file and len(profiles) > 1:
        lines.append("=" * 64)
        lines.append("CROSS-FILE SUMMARY")
        lines.append("=" * 64)
        lines.append(f"Files profiled: {len(profiles)}")
        lines.append("")

        all_col_sets = [set(p["columns"]) for p in profiles]
        shared_cols = set.intersection(*all_col_sets) if all_col_sets else set()

        if shared_cols:
            shared_items = []
            for col in sorted(shared_cols):
                types_seen = set(p["col_types"][col] for p in profiles if col in p["col_types"])
                shared_items.append(f"{col} ({'/'.join(sorted(types_seen))})")
            lines.append("Shared columns across all files:")
            lines.append(f"  {', '.join(shared_items)}")
        else:
            lines.append("Shared columns across all files: (none)")
        lines.append("")

        # Schema inconsistencies
        all_cols = set()
        for p in profiles:
            all_cols.update(p["columns"])

        inconsistencies = []
        for col in sorted(all_cols):
            present_in = [p["filename"] for p in profiles if col in p["col_types"]]
            absent_from = [p["filename"] for p in profiles if col not in p["col_types"]]
            if present_in and absent_from:
                inconsistencies.append(f"  '{col}' present in {', '.join(present_in)} but missing from {', '.join(absent_from)}")

            types_by_file = {}
            for p in profiles:
                if col in p["col_types"]:
                    types_by_file[p["filename"]] = p["col_types"][col]
            if len(set(types_by_file.values())) > 1:
                parts = [f"{t} in {f}" for f, t in types_by_file.items()]
                inconsistencies.append(f"  '{col}' is {' but '.join(parts)}")

        lines.append("Schema inconsistencies:")
        if inconsistencies:
            lines.extend(inconsistencies)
        else:
            lines.append("  (none detected)")
        lines.append("")

        # Potential join keys
        lines.append("Potential join keys:")
        for col in sorted(shared_cols):
            parts = []
            for p in profiles:
                if col in p["col_profiles"]:
                    n_unique = p["col_profiles"][col]["unique"]
                    is_unique = "unique" if n_unique == p["n_rows"] else "non-unique"
                    parts.append(f"{is_unique} in {p['filename']} ({n_unique})")
            lines.append(f"  {col}: {', '.join(parts)}")
        lines.append("")
        lines.append("=" * 64)

    return "\n".join(lines)


# ── Self-Verification ───────────────────────────────────────────────────────

def verify_report(profiles: list, report_text: str) -> list:
    issues = []

    for p in profiles:
        for col in p["columns"]:
            if col not in report_text:
                issues.append(f"Column '{col}' from {p['filename']} not found in report")

        total_cells = p["n_rows"] * p["n_cols"]
        reported_null_sum = sum(pr["nulls"] for pr in p["col_profiles"].values())
        expected_completeness = round(100 * (1 - reported_null_sum / total_cells), 1) if total_cells > 0 else 100.0
        if abs(expected_completeness - p["quality"]["completeness"]) > 0.2:
            issues.append(
                f"{p['filename']}: completeness mismatch: computed {expected_completeness}% vs reported {p['quality']['completeness']}%"
            )

        expected_uniqueness = round(100 * (1 - p["duplicates"]["exact"] / p["n_rows"]), 1) if p["n_rows"] > 0 else 100.0
        if abs(expected_uniqueness - p["quality"]["uniqueness"]) > 0.2:
            issues.append(
                f"{p['filename']}: uniqueness mismatch: computed {expected_uniqueness}% vs reported {p['quality']['uniqueness']}%"
            )

    return issues


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <csv_file_or_directory>", file=sys.stderr)
        sys.exit(1)

    target = sys.argv[1]
    multi_file = False

    if os.path.isdir(target):
        csv_files = sorted(Path(target).glob("*.csv"))
        if not csv_files:
            print(f"No CSV files found in {target}", file=sys.stderr)
            sys.exit(1)
        multi_file = True
    elif os.path.isfile(target):
        csv_files = [Path(target)]
    else:
        print(f"Path not found: {target}", file=sys.stderr)
        sys.exit(1)

    profiles = []
    for csv_file in csv_files:
        profiles.append(profile_single_file(str(csv_file)))

    report = render_report(profiles, multi_file)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, "output")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "profile_report.txt")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)

    issues = verify_report(profiles, report)
    if issues:
        print("VERIFICATION WARNINGS:", file=sys.stderr)
        for issue in issues:
            print(f"  - {issue}", file=sys.stderr)
    else:
        print("Self-verification passed: all columns present, scores consistent.", file=sys.stderr)

    print(report)
    print(f"\nReport written to {output_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
