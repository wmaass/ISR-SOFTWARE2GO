#!/usr/bin/env python3
"""CSV Data Profiler — reads CSV files and produces a structured profiling report."""

import csv
import math
import os
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="Could not infer format")

try:
    from scipy import stats as sp_stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


# ── Type Inference ───────────────────────────────────────────────────────────

EMAIL_RE = re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$")
URL_RE = re.compile(r"^https?://[^\s]+$", re.IGNORECASE)

def infer_column_type(series: pd.Series) -> str:
    non_null = series.dropna()
    if len(non_null) == 0:
        return "categorical"

    if series.dtype == bool or set(non_null.unique()) <= {True, False, "True", "False", "true", "false", "TRUE", "FALSE", "Yes", "No", "yes", "no", "0", "1", 0, 1}:
        str_vals = set(str(v).lower() for v in non_null.unique())
        if str_vals <= {"true", "false", "yes", "no", "0", "1"}:
            return "boolean"

    if non_null.dtype.kind == "b":
        return "boolean"

    if pd.api.types.is_integer_dtype(series):
        n_unique = non_null.nunique()
        if n_unique < 10 and n_unique < len(non_null) * 0.5:
            return "encoded_cat"
        return "integer"

    if pd.api.types.is_float_dtype(series):
        if non_null.apply(lambda x: float(x).is_integer() if pd.notna(x) else True).all():
            n_unique = non_null.nunique()
            if n_unique < 10 and n_unique < len(non_null) * 0.05:
                return "encoded_cat"
        return "numeric"

    str_vals = non_null.astype(str)

    if str_vals.apply(lambda x: bool(EMAIL_RE.match(x))).mean() > 0.8:
        return "email"

    if str_vals.apply(lambda x: bool(URL_RE.match(x))).mean() > 0.8:
        return "url"

    try:
        pd.to_datetime(str_vals.head(min(50, len(str_vals))))
        success_rate = 0
        sample = str_vals.head(min(200, len(str_vals)))
        for v in sample:
            try:
                pd.to_datetime(v)
                success_rate += 1
            except (ValueError, TypeError):
                pass
        if success_rate / len(sample) > 0.8:
            return "datetime"
    except (ValueError, TypeError):
        pass

    return "categorical"


# ── Distribution Analysis ────────────────────────────────────────────────────

def distribution_stats(series: pd.Series) -> dict:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) < 2:
        return {}

    result = {
        "mean": float(s.mean()),
        "std": float(s.std()),
        "min": float(s.min()),
        "max": float(s.max()),
        "skew": float(s.skew()),
        "kurtosis": float(s.kurtosis()),
    }

    sk = result["skew"]
    ku = result["kurtosis"]

    if HAS_SCIPY and len(s) >= 8:
        if len(s) < 5000:
            try:
                stat, p = sp_stats.shapiro(s.sample(min(len(s), 5000)))
                result["normality_test"] = "Shapiro-Wilk"
                result["normality_p"] = float(p)
            except Exception:
                result["normality_test"] = "skew-kurtosis heuristic"
                result["normality_p"] = None
        else:
            try:
                stat, p = sp_stats.normaltest(s)
                result["normality_test"] = "D'Agostino-Pearson"
                result["normality_p"] = float(p)
            except Exception:
                result["normality_test"] = "skew-kurtosis heuristic"
                result["normality_p"] = None
    else:
        result["normality_test"] = "skew-kurtosis heuristic"
        result["normality_p"] = None

    if result["normality_p"] is not None:
        is_normal = result["normality_p"] > 0.05
    else:
        is_normal = abs(sk) < 0.5 and abs(ku) < 1.0

    if is_normal:
        result["shape"] = "normal"
    elif ku > 3:
        result["shape"] = "heavy-tailed"
    elif sk > 0.5:
        result["shape"] = "right-skewed"
    elif sk < -0.5:
        result["shape"] = "left-skewed"
    else:
        result["shape"] = "normal"

    return result


# ── Correlation Analysis ─────────────────────────────────────────────────────

def correlation_analysis(df: pd.DataFrame, numeric_cols: list) -> dict:
    if len(numeric_cols) < 2:
        return {"matrix": None, "flagged": []}

    num_df = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    corr = num_df.corr()

    flagged = []
    seen = set()
    for i, c1 in enumerate(numeric_cols):
        for j, c2 in enumerate(numeric_cols):
            if i >= j:
                continue
            r = corr.loc[c1, c2]
            if pd.notna(r) and abs(r) > 0.8:
                pair = tuple(sorted([c1, c2]))
                if pair not in seen:
                    flagged.append((c1, c2, float(r)))
                    seen.add(pair)

    return {"matrix": corr, "flagged": flagged}


# ── Duplicate Detection ──────────────────────────────────────────────────────

def detect_duplicates(df: pd.DataFrame) -> dict:
    exact_dupes = df.duplicated(keep=False)
    n_exact = int(exact_dupes.sum())
    n_exact_groups = int(df.duplicated(keep="first").sum())

    near_dupes = []
    if len(df) <= 50000:
        cols = list(df.columns)
        for skip_col in cols:
            subset = [c for c in cols if c != skip_col]
            duped = df.duplicated(subset=subset, keep=False)
            if duped.any() and not df.loc[duped].duplicated(keep=False).all():
                pairs = df[duped].groupby(subset)
                for _, group in pairs:
                    if len(group) > 1 and not group.duplicated(keep=False).all():
                        idx = group.index.tolist()
                        for k in range(min(len(idx) - 1, 2)):
                            r1, r2 = idx[k], idx[k + 1]
                            v1 = df.loc[r1, skip_col]
                            v2 = df.loc[r2, skip_col]
                            if str(v1) != str(v2):
                                near_dupes.append({
                                    "row1": int(r1) + 1,
                                    "row2": int(r2) + 1,
                                    "diff_col": skip_col,
                                    "val1": str(v1),
                                    "val2": str(v2),
                                })
                        if len(near_dupes) >= 5:
                            break
            if len(near_dupes) >= 5:
                break

    return {
        "exact_count": n_exact_groups,
        "exact_pct": n_exact_groups / len(df) * 100 if len(df) > 0 else 0,
        "near_dupes": near_dupes,
    }


# ── Temporal Analysis ────────────────────────────────────────────────────────

def temporal_analysis(series: pd.Series) -> dict:
    try:
        dt = pd.to_datetime(series.dropna())
    except (ValueError, TypeError):
        return {}

    if len(dt) < 2:
        return {}

    dt_sorted = dt.sort_values()
    result = {
        "range_start": str(dt_sorted.iloc[0].date()),
        "range_end": str(dt_sorted.iloc[-1].date()),
    }

    dates = dt_sorted.dt.date
    unique_dates = sorted(set(dates))
    if len(unique_dates) >= 2:
        diffs = [(unique_dates[i + 1] - unique_dates[i]).days for i in range(len(unique_dates) - 1)]
        if diffs:
            median_gap = sorted(diffs)[len(diffs) // 2]
            if median_gap <= 1:
                full_range = pd.date_range(start=min(unique_dates), end=max(unique_dates), freq="D")
                missing = set(full_range.date) - set(unique_dates)
                result["gaps"] = len(missing)
            else:
                result["gaps"] = sum(1 for d in diffs if d > median_gap * 2)

    dow_counts = dt.dt.dayofweek.value_counts()
    if len(dow_counts) > 0:
        weekday_sum = dow_counts.loc[dow_counts.index.isin([0, 1, 2, 3, 4])].sum()
        weekend_sum = dow_counts.loc[dow_counts.index.isin([5, 6])].sum()
        total = weekday_sum + weekend_sum
        if total > 0 and weekday_sum / total > 0.85:
            result["seasonality"] = "weekly pattern detected (Mon-Fri)"
        else:
            month_counts = dt.dt.month.value_counts()
            if len(month_counts) > 1:
                cv = month_counts.std() / month_counts.mean() if month_counts.mean() > 0 else 0
                if cv > 0.5:
                    result["seasonality"] = "monthly pattern detected"

    return result


# ── Anomaly Detection ────────────────────────────────────────────────────────

def detect_outliers(series: pd.Series) -> dict:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) < 4:
        return {}

    q1 = float(s.quantile(0.25))
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1
    if iqr == 0:
        return {}

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    n_outliers = int(((s < lower) | (s > upper)).sum())

    if n_outliers == 0:
        return {}

    return {
        "n_outliers": n_outliers,
        "pct": n_outliers / len(s) * 100,
        "lower_bound": lower,
        "upper_bound": upper,
    }


# ── Quality Scorecard ────────────────────────────────────────────────────────

def quality_scorecard(df: pd.DataFrame, col_types: dict, exact_dupes: int) -> dict:
    total_cells = df.shape[0] * df.shape[1]
    null_cells = int(df.isna().sum().sum())
    completeness = 1 - null_cells / total_cells if total_cells > 0 else 1

    uniqueness = 1 - exact_dupes / len(df) if len(df) > 0 else 1

    consistent_cols = 0
    for col in df.columns:
        inferred = col_types.get(col, "categorical")
        s = df[col].dropna()
        if len(s) == 0:
            consistent_cols += 1
            continue

        if inferred in ("integer", "numeric", "encoded_cat"):
            numeric_ok = pd.to_numeric(s, errors="coerce").notna().mean()
            if numeric_ok > 0.95:
                consistent_cols += 1
        elif inferred == "boolean":
            bool_vals = {"true", "false", "yes", "no", "0", "1"}
            match_rate = s.astype(str).str.lower().isin(bool_vals).mean()
            if match_rate > 0.95:
                consistent_cols += 1
        elif inferred == "datetime":
            ok = 0
            for v in s.head(min(100, len(s))):
                try:
                    pd.to_datetime(v)
                    ok += 1
                except (ValueError, TypeError):
                    pass
            if ok / min(100, len(s)) > 0.95:
                consistent_cols += 1
        elif inferred in ("email", "url"):
            pattern = EMAIL_RE if inferred == "email" else URL_RE
            match_rate = s.astype(str).apply(lambda x: bool(pattern.match(x))).mean()
            if match_rate > 0.95:
                consistent_cols += 1
        else:
            consistent_cols += 1

    consistency = consistent_cols / len(df.columns) if len(df.columns) > 0 else 1
    composite = (completeness + uniqueness + consistency) / 3

    return {
        "completeness": completeness,
        "uniqueness": uniqueness,
        "consistency": consistency,
        "composite": composite,
    }


# ── Self-Verification ────────────────────────────────────────────────────────

def verify_report(report: str, df: pd.DataFrame, col_types: dict, quality: dict) -> list:
    warnings = []

    for col in df.columns:
        if col not in report:
            warnings.append(f"VERIFY: Column '{col}' not found in report")

    total_cells = df.shape[0] * df.shape[1]
    null_cells = int(df.isna().sum().sum())
    expected_completeness = 1 - null_cells / total_cells if total_cells > 0 else 1
    if abs(quality["completeness"] - expected_completeness) > 0.001:
        warnings.append(f"VERIFY: Completeness mismatch: {quality['completeness']:.4f} vs expected {expected_completeness:.4f}")

    return warnings


# ── Report Formatting ────────────────────────────────────────────────────────

def format_number(n):
    if isinstance(n, float):
        if abs(n) >= 1000:
            return f"{n:,.2f}"
        return f"{n:.2f}"
    return f"{n:,}"


def profile_single_file(filepath: str) -> tuple:
    """Profile a single CSV file. Returns (report_text, file_info_dict)."""
    df = pd.read_csv(filepath)
    filename = os.path.basename(filepath)
    nrows, ncols = df.shape

    col_types = {}
    for col in df.columns:
        col_types[col] = infer_column_type(df[col])

    lines = []
    lines.append("=" * 64)
    lines.append("DATA PROFILING REPORT")
    lines.append("=" * 64)
    lines.append(f"File: {filename}  |  Rows: {nrows:,}  |  Columns: {ncols}")
    lines.append("")

    # Column Profile
    lines.append("COLUMN PROFILE")
    lines.append("-" * 14)

    numeric_cols = []
    max_col_len = max((len(c) for c in df.columns), default=12)
    col_pad = max(max_col_len + 2, 20)

    for col in df.columns:
        ctype = col_types[col]
        s = df[col]
        n_null = int(s.isna().sum())
        null_pct = n_null / nrows * 100 if nrows > 0 else 0
        n_unique = int(s.nunique())

        base = f"{col:<{col_pad}s}type: {ctype:<14s} nulls: {n_null} ({null_pct:.1f}%)    unique: {n_unique}"

        if ctype in ("numeric", "integer"):
            numeric_cols.append(col)
            stats = distribution_stats(s)
            if stats:
                base += f"  mean: {stats['mean']:.2f}  std: {stats['std']:.2f}  min: {stats['min']:.2f}  max: {stats['max']:.2f}"
                lines.append(base)
                norm_str = f"{stats['shape']}"
                if stats.get("normality_p") is not None:
                    norm_str += f" (p={stats['normality_p']:.2f})"
                lines.append(f"{'':<{col_pad}s}skew: {stats['skew']:.2f} ({stats['shape']})  kurtosis: {stats['kurtosis']:.2f}  normality: {norm_str}")
            else:
                lines.append(base)

        elif ctype == "encoded_cat":
            vals = sorted(s.dropna().unique())
            vals_str = ", ".join(str(v) for v in vals[:15])
            base += f"   values: [{vals_str}]"
            lines.append(base)
            lines.append(f"{'':<{col_pad}s}(integer column with <10 unique values — likely categorical)")

        elif ctype == "boolean":
            true_count = 0
            for v in s.dropna():
                sv = str(v).lower()
                if sv in ("true", "yes", "1"):
                    true_count += 1
            true_pct = true_count / nrows * 100 if nrows > 0 else 0
            base += f"   true: {true_count} ({true_pct:.1f}%)"
            lines.append(base)

        elif ctype == "datetime":
            temp = temporal_analysis(s)
            if temp:
                range_str = f"{temp.get('range_start', '?')} – {temp.get('range_end', '?')}"
                lines.append(base + f"   range: {range_str}")
                extra_parts = []
                if "gaps" in temp:
                    extra_parts.append(f"gaps: {temp['gaps']} missing dates")
                if "seasonality" in temp:
                    extra_parts.append(f"seasonality: {temp['seasonality']}")
                if extra_parts:
                    lines.append(f"{'':<{col_pad}s}" + "  ".join(extra_parts))
            else:
                lines.append(base)

        elif ctype == "categorical":
            if n_unique <= 20:
                vals = s.dropna().value_counts().index.tolist()
                vals_str = ", ".join(str(v) for v in vals[:15])
                lines.append(base + f"   values: [{vals_str}]")
            else:
                lines.append(base)

        elif ctype in ("email", "url"):
            lines.append(base)

        else:
            lines.append(base)

    lines.append("")

    # Correlation Matrix
    corr_result = correlation_analysis(df, numeric_cols)
    if corr_result["matrix"] is not None and len(numeric_cols) >= 2:
        lines.append("CORRELATION MATRIX (numeric columns, |r| > 0.8 flagged)")
        lines.append("-" * 56)

        max_nc_len = max((len(c) for c in numeric_cols), default=10)
        corr_col_w = max(max_nc_len + 2, 12)
        corr_row_pad = max(max_nc_len + 2, 16)

        header = " " * corr_row_pad
        for c in numeric_cols:
            header += f"{c:>{corr_col_w}s}"
        lines.append(header)

        for c1 in numeric_cols:
            row = f"{c1:<{corr_row_pad}s}"
            for c2 in numeric_cols:
                r = corr_result["matrix"].loc[c1, c2]
                flag = " ⚠" if abs(r) > 0.8 and c1 != c2 else ""
                row += f"{r:>{corr_col_w - len(flag)}.3f}{flag}"
            lines.append(row)

        for c1, c2, r in corr_result["flagged"]:
            lines.append(f"\n  ⚠ High correlation: {c1} × {c2} (r={r:.3f}) — potential redundancy")

        lines.append("")

    # Duplicates
    dup_result = detect_duplicates(df)
    lines.append("DUPLICATES")
    lines.append("-" * 10)
    lines.append(f"Exact duplicate rows: {dup_result['exact_count']} ({dup_result['exact_pct']:.1f}%)")
    lines.append(f"Near-duplicates (match on all columns except one): {len(dup_result['near_dupes'])} ({len(dup_result['near_dupes']) / nrows * 100:.1f}%)")
    if dup_result["near_dupes"]:
        lines.append("Example:")
        for nd in dup_result["near_dupes"][:3]:
            lines.append(f"  Row {nd['row1']} and Row {nd['row2']} differ only in '{nd['diff_col']}' ({nd['val1']} vs {nd['val2']})")
    lines.append("")

    # Anomalies
    lines.append("ANOMALIES")
    lines.append("-" * 9)
    lines.append("Outliers detected (IQR method):")
    any_outliers = False
    outlier_results = {}
    for col in numeric_cols:
        out = detect_outliers(df[col])
        if out:
            any_outliers = True
            outlier_results[col] = out
            lines.append(f"  {col}:  {out['n_outliers']} rows ({out['pct']:.1f}%)  — values below {out['lower_bound']:.2f} or above {out['upper_bound']:.2f}")
    if not any_outliers:
        lines.append("  (none detected)")
    lines.append("")

    null_rows = int(df.isna().any(axis=1).sum())
    lines.append(f"Null-containing rows: {null_rows} ({null_rows / nrows * 100:.1f}%)")
    lines.append("")

    # Data Quality Scorecard
    quality = quality_scorecard(df, col_types, dup_result["exact_count"])
    lines.append("DATA QUALITY SCORECARD")
    lines.append("-" * 22)
    lines.append(f"  Completeness:   {quality['completeness'] * 100:.1f}%   (1 − null cells / total cells)")
    lines.append(f"  Uniqueness:     {quality['uniqueness'] * 100:.1f}%   (1 − duplicate rows / total rows)")
    lines.append(f"  Consistency:    {quality['consistency'] * 100:.1f}%   (columns where inferred type matches >95% of values)")
    lines.append(f"  Composite:      {quality['composite'] * 100:.1f}%")
    lines.append("")

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines.append(f"Report generated: {now}")
    lines.append("")

    # Self-verification
    report_text = "\n".join(lines)
    warnings = verify_report(report_text, df, col_types, quality)
    if warnings:
        lines.append("SELF-VERIFICATION WARNINGS")
        lines.append("-" * 26)
        for w in warnings:
            lines.append(f"  {w}")
        lines.append("")

    file_info = {
        "filename": filename,
        "col_types": col_types,
        "nrows": nrows,
        "ncols": ncols,
        "columns": list(df.columns),
        "n_unique_per_col": {col: int(df[col].nunique()) for col in df.columns},
    }

    return "\n".join(lines), file_info


def cross_file_summary(file_infos: list) -> str:
    lines = []
    lines.append("=" * 64)
    lines.append("CROSS-FILE SUMMARY")
    lines.append("=" * 64)
    lines.append(f"Files profiled: {len(file_infos)}")
    lines.append("")

    all_cols = {}
    for fi in file_infos:
        for col in fi["columns"]:
            if col not in all_cols:
                all_cols[col] = []
            all_cols[col].append((fi["filename"], fi["col_types"].get(col, "unknown")))

    shared = {col: entries for col, entries in all_cols.items() if len(entries) == len(file_infos)}
    if shared:
        shared_strs = []
        for col, entries in shared.items():
            types = set(t for _, t in entries)
            shared_strs.append(f"{col} ({'/'.join(types)})")
        lines.append("Shared columns across all files:")
        lines.append(f"  {', '.join(shared_strs)}")
    else:
        lines.append("Shared columns across all files: (none)")
    lines.append("")

    # Schema inconsistencies
    lines.append("Schema inconsistencies:")
    any_inconsistency = False

    for col, entries in all_cols.items():
        present_files = [fn for fn, _ in entries]
        missing_files = [fi["filename"] for fi in file_infos if fi["filename"] not in present_files]
        if missing_files and present_files:
            lines.append(f"  '{col}' present in {', '.join(present_files)} but missing from {', '.join(missing_files)}")
            any_inconsistency = True

    for col, entries in all_cols.items():
        types = set(t for _, t in entries)
        if len(types) > 1:
            type_details = " but ".join(f"{t} in {fn}" for fn, t in entries)
            lines.append(f"  '{col}' is {type_details}")
            any_inconsistency = True

    if not any_inconsistency:
        lines.append("  (none)")
    lines.append("")

    # Potential join keys
    lines.append("Potential join keys:")
    any_keys = False
    for col in shared:
        descs = []
        for fi in file_infos:
            n_unique = fi["n_unique_per_col"].get(col, 0)
            is_unique = n_unique == fi["nrows"]
            status = f"unique in {fi['filename']} ({n_unique})" if is_unique else f"non-unique in {fi['filename']} ({n_unique})"
            descs.append(status)
        lines.append(f"  {col}: {', '.join(descs)}")
        any_keys = True

    if not any_keys:
        lines.append("  (no shared columns to serve as join keys)")

    lines.append("")
    lines.append("=" * 64)

    return "\n".join(lines)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print("Usage: csv_profiler.py <csv_file_or_directory>", file=sys.stderr)
        sys.exit(1)

    target = sys.argv[1]

    os.makedirs("output", exist_ok=True)
    output_path = "output/profile_report.txt"

    if os.path.isdir(target):
        csv_files = sorted(Path(target).glob("*.csv"))
        if not csv_files:
            print(f"No CSV files found in {target}", file=sys.stderr)
            sys.exit(1)

        full_report = []
        file_infos = []

        for csv_file in csv_files:
            report_text, file_info = profile_single_file(str(csv_file))
            full_report.append(report_text)
            file_infos.append(file_info)

        if len(file_infos) > 1:
            full_report.append(cross_file_summary(file_infos))

        final_report = "\n\n".join(full_report)

    elif os.path.isfile(target):
        final_report, _ = profile_single_file(target)

    else:
        print(f"Path not found: {target}", file=sys.stderr)
        sys.exit(1)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(final_report)

    print(f"Report written to {output_path}")
    print(final_report)


if __name__ == "__main__":
    main()
