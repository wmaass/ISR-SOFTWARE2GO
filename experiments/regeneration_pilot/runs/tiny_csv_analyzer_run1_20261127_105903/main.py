#!/usr/bin/env python3
"""CSV Data Profiler — reads CSV files and produces a structured profiling report."""

import sys
import os
import re
import math
from pathlib import Path
from datetime import datetime
from collections import Counter

import pandas as pd
import numpy as np
from scipy import stats


# ── Type Inference ───────────────────────────────────────────────────────────

EMAIL_RE = re.compile(r'^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$')
URL_RE = re.compile(r'^https?://\S+$', re.IGNORECASE)

def infer_column_type(series: pd.Series) -> str:
    non_null = series.dropna()
    if len(non_null) == 0:
        return "empty"

    if series.dtype == bool or set(non_null.astype(str).str.strip().str.lower().unique()) <= {
        "true", "false", "yes", "no", "1", "0", "t", "f", "y", "n"
    }:
        if series.dtype == bool:
            return "boolean"
        str_vals = set(non_null.astype(str).str.strip().str.lower().unique())
        if str_vals <= {"true", "false", "yes", "no", "t", "f", "y", "n", "1", "0"}:
            if not str_vals.issubset({"0", "1"}):
                return "boolean"

    if pd.api.types.is_integer_dtype(series):
        n_unique = non_null.nunique()
        if n_unique < 10:
            return "encoded_cat"
        return "integer"

    if pd.api.types.is_float_dtype(series):
        if non_null.apply(lambda x: float(x).is_integer() if pd.notna(x) else True).all():
            n_unique = non_null.nunique()
            if n_unique < 10:
                return "encoded_cat"
        return "numeric"

    str_vals = non_null.astype(str).str.strip()
    sample = str_vals.head(min(200, len(str_vals)))

    email_frac = sample.apply(lambda x: bool(EMAIL_RE.match(x))).mean()
    if email_frac > 0.8:
        return "email"

    url_frac = sample.apply(lambda x: bool(URL_RE.match(x))).mean()
    if url_frac > 0.8:
        return "url"

    try:
        parsed = pd.to_datetime(sample, format="mixed")
        if parsed.notna().mean() > 0.8:
            years = parsed.dropna().dt.year
            if (years < 1900).all() or (years > 2100).all():
                pass
            else:
                return "datetime"
    except (ValueError, TypeError):
        pass

    try:
        numeric_vals = pd.to_numeric(str_vals, errors='coerce')
        valid_frac = numeric_vals.notna().mean()
        if valid_frac > 0.9:
            if (numeric_vals.dropna() == numeric_vals.dropna().astype(int)).all():
                n_unique = numeric_vals.dropna().nunique()
                if n_unique < 10:
                    return "encoded_cat"
                return "integer"
            return "numeric"
    except (ValueError, TypeError):
        pass

    return "categorical"


def type_consistency(series: pd.Series, inferred_type: str) -> float:
    non_null = series.dropna()
    if len(non_null) == 0:
        return 1.0

    if inferred_type in ("integer", "encoded_cat"):
        try:
            converted = pd.to_numeric(non_null, errors='coerce')
            valid = converted.notna().sum()
            if inferred_type == "integer" or inferred_type == "encoded_cat":
                int_check = converted.dropna().apply(lambda x: float(x).is_integer())
                return int_check.sum() / len(non_null) if len(non_null) > 0 else 1.0
        except (ValueError, TypeError):
            return 0.0

    if inferred_type == "numeric":
        converted = pd.to_numeric(non_null.astype(str), errors='coerce')
        return converted.notna().sum() / len(non_null)

    if inferred_type == "boolean":
        valid = non_null.astype(str).str.strip().str.lower().isin(
            {"true", "false", "yes", "no", "1", "0", "t", "f", "y", "n"}
        )
        return valid.sum() / len(non_null)

    if inferred_type == "datetime":
        try:
            converted = pd.to_datetime(non_null, errors='coerce', format="mixed")
            return converted.notna().sum() / len(non_null)
        except Exception:
            return 0.0

    if inferred_type == "email":
        matches = non_null.astype(str).apply(lambda x: bool(EMAIL_RE.match(x.strip())))
        return matches.sum() / len(non_null)

    if inferred_type == "url":
        matches = non_null.astype(str).apply(lambda x: bool(URL_RE.match(x.strip())))
        return matches.sum() / len(non_null)

    return 1.0


# ── Distribution Analysis ────────────────────────────────────────────────────

def distribution_stats(series: pd.Series) -> dict:
    vals = pd.to_numeric(series, errors='coerce').dropna()
    if len(vals) < 3:
        return {}

    result = {
        "mean": vals.mean(),
        "std": vals.std(),
        "min": vals.min(),
        "max": vals.max(),
        "skew": vals.skew(),
        "kurtosis": vals.kurtosis(),
    }

    skew = result["skew"]
    kurt = result["kurtosis"]
    if abs(skew) < 0.5:
        result["shape"] = "normal"
    elif skew > 0:
        result["shape"] = "right-skewed"
    else:
        result["shape"] = "left-skewed"
    if kurt > 3:
        result["shape"] = "heavy-tailed"

    n = len(vals)
    try:
        if n < 5000:
            stat, p = stats.shapiro(vals.sample(min(n, 5000), random_state=42))
            result["normality_test"] = "Shapiro-Wilk"
        else:
            stat, p = stats.normaltest(vals)
            result["normality_test"] = "D'Agostino-Pearson"
        result["normality_p"] = p
        result["normality_verdict"] = "normal" if p > 0.05 else "non-normal"
    except Exception:
        result["normality_test"] = "skipped"
        result["normality_p"] = None
        result["normality_verdict"] = "unknown"

    return result


# ── Correlation Analysis ─────────────────────────────────────────────────────

def correlation_analysis(df: pd.DataFrame, numeric_cols: list) -> dict:
    if len(numeric_cols) < 2:
        return {"matrix": None, "flagged": []}

    num_df = df[numeric_cols].apply(pd.to_numeric, errors='coerce')
    corr = num_df.corr()

    flagged = []
    for i in range(len(numeric_cols)):
        for j in range(i + 1, len(numeric_cols)):
            r = corr.iloc[i, j]
            if pd.notna(r) and abs(r) > 0.8:
                flagged.append((numeric_cols[i], numeric_cols[j], r))

    return {"matrix": corr, "flagged": flagged}


# ── Duplicate Detection ──────────────────────────────────────────────────────

def detect_duplicates(df: pd.DataFrame) -> dict:
    n = len(df)
    exact_mask = df.duplicated(keep=False)
    exact_count = df.duplicated(keep='first').sum()

    near_dupes = []
    if n <= 50000 and len(df.columns) >= 2:
        cols = list(df.columns)
        for skip_col in cols:
            check_cols = [c for c in cols if c != skip_col]
            duped = df.duplicated(subset=check_cols, keep=False)
            if duped.sum() > 0:
                groups = df[duped].groupby(check_cols, dropna=False)
                for _, group in groups:
                    if len(group) >= 2 and len(group) <= 10:
                        idx = group.index.tolist()
                        for a in range(len(idx)):
                            for b in range(a + 1, len(idx)):
                                val_a = df.loc[idx[a], skip_col]
                                val_b = df.loc[idx[b], skip_col]
                                if str(val_a) != str(val_b):
                                    near_dupes.append({
                                        "row_a": idx[a] + 1,
                                        "row_b": idx[b] + 1,
                                        "diff_col": skip_col,
                                        "val_a": val_a,
                                        "val_b": val_b,
                                    })
                    if len(near_dupes) >= 20:
                        break
                if len(near_dupes) >= 20:
                    break

    return {"exact_count": exact_count, "near_dupes": near_dupes}


# ── Temporal Analysis ────────────────────────────────────────────────────────

def temporal_analysis(series: pd.Series) -> dict:
    dt = pd.to_datetime(series, errors='coerce', format="mixed").dropna()
    if len(dt) < 2:
        return {}

    dt_sorted = dt.sort_values()
    result = {
        "range_start": str(dt_sorted.iloc[0].date()),
        "range_end": str(dt_sorted.iloc[-1].date()),
    }

    diffs = dt_sorted.diff().dropna()
    if len(diffs) > 0:
        median_diff = diffs.median()
        if median_diff.days >= 1:
            date_index = pd.DatetimeIndex(dt_sorted)
            full_range = pd.date_range(date_index.min(), date_index.max(), freq='D')
            present_dates = set(date_index.normalize())
            missing_dates = set(full_range) - present_dates
            result["missing_dates"] = len(missing_dates)

    day_counts = dt.dt.day_name().value_counts()
    weekday_total = sum(day_counts.get(d, 0) for d in
                        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"])
    weekend_total = sum(day_counts.get(d, 0) for d in ["Saturday", "Sunday"])
    total = weekday_total + weekend_total
    if total > 0:
        weekday_pct = weekday_total / total
        if weekday_pct > 0.85:
            result["seasonality"] = "weekly pattern detected (Mon-Fri)"
        elif weekday_pct < 0.15:
            result["seasonality"] = "weekend-heavy pattern detected"

    month_counts = dt.dt.month.value_counts()
    if len(month_counts) >= 6:
        cv = month_counts.std() / month_counts.mean() if month_counts.mean() > 0 else 0
        if cv > 0.5:
            result["seasonality"] = result.get("seasonality", "") + " monthly variation detected"

    return result


# ── Anomaly Detection ────────────────────────────────────────────────────────

def detect_outliers_iqr(series: pd.Series) -> dict:
    vals = pd.to_numeric(series, errors='coerce').dropna()
    if len(vals) < 4:
        return {}

    q1 = vals.quantile(0.25)
    q3 = vals.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return {}

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outlier_mask = (vals < lower) | (vals > upper)
    n_outliers = outlier_mask.sum()

    return {
        "n_outliers": int(n_outliers),
        "lower_bound": lower,
        "upper_bound": upper,
        "pct": n_outliers / len(vals) * 100,
    }


# ── Quality Scorecard ────────────────────────────────────────────────────────

def quality_scorecard(df: pd.DataFrame, exact_dup_count: int,
                      type_consistencies: dict) -> dict:
    total_cells = df.shape[0] * df.shape[1]
    null_cells = df.isna().sum().sum()
    completeness = 1 - (null_cells / total_cells) if total_cells > 0 else 1.0

    uniqueness = 1 - (exact_dup_count / len(df)) if len(df) > 0 else 1.0

    consistent_cols = sum(1 for v in type_consistencies.values() if v > 0.95)
    consistency = consistent_cols / len(type_consistencies) if type_consistencies else 1.0

    composite = (completeness + uniqueness + consistency) / 3

    return {
        "completeness": completeness * 100,
        "uniqueness": uniqueness * 100,
        "consistency": consistency * 100,
        "composite": composite * 100,
    }


# ── Profile a single file ───────────────────────────────────────────────────

def profile_file(csv_path: str) -> dict:
    df = pd.read_csv(csv_path)
    nrows, ncols = df.shape
    filename = os.path.basename(csv_path)

    col_profiles = {}
    type_consistencies = {}
    numeric_cols = []

    for col in df.columns:
        series = df[col]
        ctype = infer_column_type(series)
        tc = type_consistency(series, ctype)
        type_consistencies[col] = tc

        null_count = int(series.isna().sum())
        null_pct = null_count / nrows * 100 if nrows > 0 else 0
        n_unique = series.nunique()

        profile = {
            "type": ctype,
            "nulls": null_count,
            "null_pct": null_pct,
            "unique": n_unique,
        }

        if ctype in ("numeric", "integer", "encoded_cat"):
            dist = distribution_stats(series)
            profile["distribution"] = dist
            if ctype in ("numeric", "integer"):
                numeric_cols.append(col)

        if ctype == "categorical":
            vals = series.dropna().astype(str).value_counts()
            if len(vals) <= 20:
                profile["values"] = list(vals.index)
            else:
                profile["top_values"] = list(vals.head(10).index)
                profile["n_total_values"] = len(vals)

        if ctype == "encoded_cat":
            vals = series.dropna().value_counts()
            profile["values"] = [str(v) for v in vals.index.tolist()]

        if ctype == "boolean":
            str_vals = series.dropna().astype(str).str.strip().str.lower()
            true_count = str_vals.isin({"true", "yes", "1", "t", "y"}).sum()
            profile["true_count"] = int(true_count)
            profile["true_pct"] = true_count / len(str_vals) * 100 if len(str_vals) > 0 else 0

        if ctype == "datetime":
            profile["temporal"] = temporal_analysis(series)

        if ctype in ("numeric", "integer"):
            outliers = detect_outliers_iqr(series)
            if outliers:
                profile["outliers"] = outliers

        col_profiles[col] = profile

    corr = correlation_analysis(df, numeric_cols)
    dupes = detect_duplicates(df)

    all_outliers = {}
    for col, p in col_profiles.items():
        if "outliers" in p and p["outliers"].get("n_outliers", 0) > 0:
            all_outliers[col] = p["outliers"]

    null_rows = int(df.isna().any(axis=1).sum())

    quality = quality_scorecard(df, dupes["exact_count"], type_consistencies)

    return {
        "filename": filename,
        "filepath": csv_path,
        "nrows": nrows,
        "ncols": ncols,
        "columns": list(df.columns),
        "col_profiles": col_profiles,
        "numeric_cols": numeric_cols,
        "correlation": corr,
        "duplicates": dupes,
        "outliers": all_outliers,
        "null_rows": null_rows,
        "quality": quality,
        "type_consistencies": type_consistencies,
    }


# ── Self-Verification ────────────────────────────────────────────────────────

def verify_profile(profile: dict) -> list:
    issues = []

    reported_cols = set(profile["col_profiles"].keys())
    input_cols = set(profile["columns"])
    if reported_cols != input_cols:
        missing = input_cols - reported_cols
        issues.append(f"Missing columns in profile: {missing}")

    total_null_cells = sum(p["nulls"] for p in profile["col_profiles"].values())
    expected_null_pct = (1 - profile["quality"]["completeness"] / 100)
    actual_null_pct = total_null_cells / (profile["nrows"] * profile["ncols"]) \
        if profile["nrows"] * profile["ncols"] > 0 else 0
    if abs(expected_null_pct - actual_null_pct) > 0.001:
        issues.append(
            f"Null consistency: completeness implies {expected_null_pct:.4f} null fraction, "
            f"but column nulls sum to {actual_null_pct:.4f}"
        )

    dup_pct = profile["duplicates"]["exact_count"] / profile["nrows"] * 100 \
        if profile["nrows"] > 0 else 0
    uniqueness_expected = 100 - dup_pct
    if abs(profile["quality"]["uniqueness"] - uniqueness_expected) > 0.1:
        issues.append(
            f"Uniqueness inconsistency: score={profile['quality']['uniqueness']:.1f}%, "
            f"but duplicates imply {uniqueness_expected:.1f}%"
        )

    return issues


# ── Report Formatting ────────────────────────────────────────────────────────

def fmt_num(n, decimals=2):
    if isinstance(n, float):
        if n == int(n) and decimals == 0:
            return f"{int(n):,}"
        return f"{n:,.{decimals}f}"
    return f"{n:,}"


def format_report(profiles: list) -> str:
    lines = []

    for prof in profiles:
        lines.append("=" * 64)
        lines.append("DATA PROFILING REPORT")
        lines.append("=" * 64)
        lines.append(
            f"File: {prof['filename']}  |  Rows: {fmt_num(prof['nrows'], 0)}  |  "
            f"Columns: {prof['ncols']}"
        )
        lines.append("")

        # Column Profile
        lines.append("COLUMN PROFILE")
        lines.append("-" * 14)
        for col in prof["columns"]:
            p = prof["col_profiles"][col]
            pad = max(24, len(col) + 1)
            col_label = col.ljust(pad)
            main = (
                f"{col_label}type: {p['type']:<14s} "
                f"nulls: {p['nulls']} ({p['null_pct']:.1f}%)    "
                f"unique: {p['unique']}"
            )
            lines.append(main)

            if p["type"] in ("numeric", "integer") and "distribution" in p and p["distribution"]:
                d = p["distribution"]
                indent = " " * pad
                lines.append(
                    f"{indent}mean: {fmt_num(d.get('mean', 0))}  "
                    f"std: {fmt_num(d.get('std', 0))}  "
                    f"min: {fmt_num(d.get('min', 0))}  "
                    f"max: {fmt_num(d.get('max', 0))}"
                )
                shape = d.get("shape", "")
                skew_val = d.get("skew", 0)
                kurt_val = d.get("kurtosis", 0)
                norm_test = d.get("normality_test", "")
                norm_p = d.get("normality_p")
                norm_verdict = d.get("normality_verdict", "")
                skew_line = f"{indent}skew: {skew_val:.2f} ({shape})  kurtosis: {kurt_val:.2f}"
                if norm_p is not None:
                    skew_line += f"  normality: {norm_verdict} (p={norm_p:.2g})"
                lines.append(skew_line)

            if p["type"] == "categorical":
                indent = " " * pad
                if "values" in p:
                    vals_str = ", ".join(str(v) for v in p["values"])
                    lines.append(f"{indent}values: [{vals_str}]")
                elif "top_values" in p:
                    vals_str = ", ".join(str(v) for v in p["top_values"])
                    lines.append(
                        f"{indent}top values: [{vals_str}] "
                        f"({p['n_total_values']} total)"
                    )

            if p["type"] == "encoded_cat":
                indent = " " * pad
                vals_str = ", ".join(str(v) for v in p.get("values", []))
                lines.append(f"{indent}values: [{vals_str}]")
                lines.append(
                    f"{indent}(integer column with <10 unique values — likely categorical)"
                )

            if p["type"] == "boolean":
                indent = " " * pad
                lines.append(
                    f"{indent}true: {p['true_count']} ({p['true_pct']:.1f}%)"
                )

            if p["type"] == "datetime" and p.get("temporal"):
                indent = " " * pad
                t = p["temporal"]
                range_str = f"range: {t.get('range_start', '?')} – {t.get('range_end', '?')}"
                lines.append(f"{indent}{range_str}")
                extra = []
                if "missing_dates" in t:
                    extra.append(f"gaps: {t['missing_dates']} missing dates")
                if "seasonality" in t:
                    extra.append(f"seasonality: {t['seasonality']}")
                if extra:
                    lines.append(f"{indent}{'  '.join(extra)}")

        lines.append("")

        # Correlation Matrix
        corr = prof["correlation"]
        if corr["matrix"] is not None and len(prof["numeric_cols"]) >= 2:
            lines.append("CORRELATION MATRIX (numeric columns, |r| > 0.8 flagged)")
            lines.append("-" * 56)
            ncols_display = prof["numeric_cols"]
            header = " " * 20 + "  ".join(c[:10].ljust(10) for c in ncols_display)
            lines.append(header)
            for col_i in ncols_display:
                row_vals = []
                for col_j in ncols_display:
                    r = corr["matrix"].loc[col_i, col_j]
                    flag = " ⚠" if col_i != col_j and pd.notna(r) and abs(r) > 0.8 else ""
                    row_vals.append(f"{r:.3f}{flag}".ljust(10))
                lines.append(f"{col_i[:20].ljust(20)}{'  '.join(row_vals)}")

            if corr["flagged"]:
                lines.append("")
                for c1, c2, r in corr["flagged"]:
                    lines.append(
                        f"  ⚠ High correlation: {c1} × {c2} (r={r:.3f}) "
                        f"— potential redundancy"
                    )
            lines.append("")

        # Duplicates
        lines.append("DUPLICATES")
        lines.append("-" * 10)
        dupes = prof["duplicates"]
        lines.append(
            f"Exact duplicate rows: {dupes['exact_count']} "
            f"({dupes['exact_count'] / prof['nrows'] * 100:.1f}%)"
            if prof["nrows"] > 0 else "Exact duplicate rows: 0"
        )
        near = dupes["near_dupes"]
        lines.append(
            f"Near-duplicates (match on all columns except one): {len(near)} "
            f"({len(near) / prof['nrows'] * 100:.1f}%)"
            if prof["nrows"] > 0 else "Near-duplicates: 0"
        )
        if near:
            lines.append("Example:")
            ex = near[0]
            lines.append(
                f"  Row {ex['row_a']} and Row {ex['row_b']} differ only in "
                f"'{ex['diff_col']}' ({ex['val_a']} vs {ex['val_b']})"
            )
        lines.append("")

        # Anomalies
        lines.append("ANOMALIES")
        lines.append("-" * 9)
        if prof["outliers"]:
            lines.append("Outliers detected (IQR method):")
            for col, o in prof["outliers"].items():
                lines.append(
                    f"  {col}:  {o['n_outliers']} rows ({o['pct']:.1f}%)  "
                    f"— values below {fmt_num(o['lower_bound'])} or above "
                    f"{fmt_num(o['upper_bound'])}"
                )
        else:
            lines.append("No outliers detected (IQR method).")
        lines.append("")
        lines.append(
            f"Null-containing rows: {prof['null_rows']} "
            f"({prof['null_rows'] / prof['nrows'] * 100:.1f}%)"
            if prof["nrows"] > 0 else "Null-containing rows: 0"
        )
        lines.append("")

        # Data Quality Scorecard
        lines.append("DATA QUALITY SCORECARD")
        lines.append("-" * 22)
        q = prof["quality"]
        lines.append(
            f"  Completeness:   {q['completeness']:.1f}%   "
            f"(1 − null cells / total cells)"
        )
        lines.append(
            f"  Uniqueness:     {q['uniqueness']:.1f}%   "
            f"(1 − duplicate rows / total rows)"
        )
        lines.append(
            f"  Consistency:    {q['consistency']:.1f}%   "
            f"(columns where inferred type matches >95% of values)"
        )
        lines.append(f"  Composite:      {q['composite']:.1f}%")
        lines.append("")

        # Self-verification
        issues = verify_profile(prof)
        if issues:
            lines.append("SELF-VERIFICATION WARNINGS")
            lines.append("-" * 26)
            for issue in issues:
                lines.append(f"  ⚠ {issue}")
            lines.append("")

        lines.append(f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")

    # Cross-file summary
    if len(profiles) > 1:
        lines.append("=" * 64)
        lines.append("CROSS-FILE SUMMARY")
        lines.append("=" * 64)
        lines.append(f"Files profiled: {len(profiles)}")
        lines.append("")

        all_col_sets = [set(p["columns"]) for p in profiles]
        shared = set.intersection(*all_col_sets) if all_col_sets else set()
        if shared:
            lines.append("Shared columns across all files:")
            shared_typed = []
            for col in sorted(shared):
                ctype = profiles[0]["col_profiles"][col]["type"]
                shared_typed.append(f"{col} ({ctype})")
            lines.append(f"  {', '.join(shared_typed)}")
            lines.append("")

        # Schema inconsistencies
        all_cols = set()
        for p in profiles:
            all_cols.update(p["columns"])

        inconsistencies = []
        for col in sorted(all_cols):
            present_in = [p["filename"] for p in profiles if col in p["col_profiles"]]
            absent_from = [p["filename"] for p in profiles if col not in p["col_profiles"]]
            if present_in and absent_from:
                inconsistencies.append(
                    f"'{col}' present in {', '.join(present_in)} but missing from "
                    f"{', '.join(absent_from)}"
                )

            types_by_file = {}
            for p in profiles:
                if col in p["col_profiles"]:
                    types_by_file[p["filename"]] = p["col_profiles"][col]["type"]
            if len(set(types_by_file.values())) > 1:
                parts = [f"{t} in {f}" for f, t in types_by_file.items()]
                inconsistencies.append(f"'{col}' is {' but '.join(parts)}")

        if inconsistencies:
            lines.append("Schema inconsistencies:")
            for inc in inconsistencies:
                lines.append(f"  {inc}")
            lines.append("")

        # Potential join keys
        lines.append("Potential join keys:")
        for col in sorted(shared):
            parts = []
            for p in profiles:
                n_unique = p["col_profiles"][col]["unique"]
                is_unique = n_unique == p["nrows"]
                parts.append(
                    f"{'unique' if is_unique else 'non-unique'} in "
                    f"{p['filename']} ({n_unique})"
                )
            lines.append(f"  {col}: {', '.join(parts)}")
        lines.append("")
        lines.append("=" * 64)

    return "\n".join(lines)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <csv_file_or_directory>", file=sys.stderr)
        sys.exit(1)

    target = sys.argv[1]
    csv_files = []

    if os.path.isdir(target):
        csv_files = sorted(str(p) for p in Path(target).glob("*.csv"))
        if not csv_files:
            print(f"No CSV files found in {target}", file=sys.stderr)
            sys.exit(1)
    elif os.path.isfile(target):
        csv_files = [target]
    else:
        print(f"Path not found: {target}", file=sys.stderr)
        sys.exit(1)

    profiles = []
    for csv_path in csv_files:
        print(f"Profiling: {csv_path}", file=sys.stderr)
        prof = profile_file(csv_path)
        profiles.append(prof)

    report = format_report(profiles)

    output_dir = Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "profile_report.txt"
    output_path.write_text(report, encoding="utf-8")
    print(f"Report written to {output_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
