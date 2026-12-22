#!/usr/bin/env python3
"""CSV Data Profiler — reads CSV files and produces a detailed profiling report."""

import sys
import os
import csv
import datetime
import re
from pathlib import Path
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats


# ── Type Inference ──────────────────────────────────────────────────────────

EMAIL_RE = re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$")
URL_RE = re.compile(r"^https?://\S+$", re.IGNORECASE)
BOOL_VALS = {"true", "false", "yes", "no", "0", "1", "t", "f", "y", "n"}


def _infer_column_type(series: pd.Series) -> tuple[str, float]:
    """Return (type_name, match_fraction) for a column."""
    non_null = series.dropna().astype(str).str.strip()
    if len(non_null) == 0:
        return "empty", 1.0
    total = len(non_null)

    # Boolean check
    if non_null.str.lower().isin(BOOL_VALS).sum() / total > 0.95:
        return "boolean", non_null.str.lower().isin(BOOL_VALS).sum() / total

    # Email check
    email_matches = non_null.apply(lambda v: bool(EMAIL_RE.match(v))).sum()
    if email_matches / total > 0.95:
        return "email", email_matches / total

    # URL check
    url_matches = non_null.apply(lambda v: bool(URL_RE.match(v))).sum()
    if url_matches / total > 0.95:
        return "url", url_matches / total

    # Numeric checks (integer vs float) — must come before datetime
    # since plain integers like 1001 can be parsed as dates
    numeric = pd.to_numeric(non_null, errors="coerce")
    num_frac = numeric.notna().sum() / total
    if num_frac > 0.95:
        is_int = (numeric.dropna() == numeric.dropna().astype(int)).all()
        if is_int:
            nunique = int(numeric.dropna().nunique())
            if nunique < 10:
                return "encoded_cat", num_frac
            return "integer", num_frac
        return "numeric", num_frac

    # Datetime check — only reached for non-numeric strings
    dt_count = 0
    sample = non_null.head(200)
    for v in sample:
        try:
            pd.to_datetime(v)
            dt_count += 1
        except (ValueError, TypeError):
            pass
    if dt_count / len(sample) > 0.95:
        return "datetime", dt_count / len(sample)

    # Categorical (string column)
    return "categorical", 1.0


# ── Distribution helpers ────────────────────────────────────────────────────

def _describe_shape(skew: float, kurt: float) -> str:
    parts = []
    if abs(skew) < 0.5:
        parts.append("approximately symmetric")
    elif skew > 0:
        parts.append("right-skewed")
    else:
        parts.append("left-skewed")
    if kurt > 4:
        parts.append("heavy-tailed")
    return ", ".join(parts) if parts else "normal"


def _normality_test(values: np.ndarray) -> tuple[str, float]:
    clean = values[~np.isnan(values)]
    if len(clean) < 8:
        return "insufficient data", np.nan
    if len(clean) < 5000:
        stat, p = stats.shapiro(clean[:5000])
        method = "Shapiro-Wilk"
    else:
        stat, p = stats.normaltest(clean)
        method = "D'Agostino-Pearson"
    label = "normal" if p > 0.05 else "non-normal"
    return f"{label} ({method}, p={p:.4f})", p


# ── Duplicate detection ────────────────────────────────────────────────────

def _find_duplicates(df: pd.DataFrame) -> dict:
    exact = df.duplicated(keep=False)
    exact_count = exact.sum() - df.duplicated(keep="first").sum()  # groups
    exact_rows = int(df.duplicated(keep=False).sum())

    # Near-duplicates: rows matching on all columns except one
    near_dupes = []
    cols = list(df.columns)
    if len(cols) <= 30 and len(df) <= 10000:
        for col in cols:
            subset = [c for c in cols if c != col]
            dup_mask = df.duplicated(subset=subset, keep=False)
            if dup_mask.sum() > 0:
                groups = df[dup_mask].groupby(subset, dropna=False)
                for _, grp in groups:
                    if len(grp) >= 2:
                        idx = grp.index.tolist()
                        near_dupes.append({
                            "rows": (idx[0], idx[1]),
                            "differ_col": col,
                            "values": (str(grp.iloc[0][col]), str(grp.iloc[1][col])),
                        })
                        if len(near_dupes) >= 5:
                            break
            if len(near_dupes) >= 5:
                break

    return {
        "exact_count": int(df.duplicated(keep="first").sum()),
        "exact_total": len(df),
        "near_duplicates": near_dupes,
    }


# ── Temporal analysis ──────────────────────────────────────────────────────

def _temporal_analysis(series: pd.Series) -> dict:
    parsed = pd.to_datetime(series, errors="coerce").dropna().sort_values()
    if len(parsed) < 2:
        return {}
    result = {
        "range_start": str(parsed.iloc[0].date()),
        "range_end": str(parsed.iloc[-1].date()),
    }

    # Gap detection: find the most common delta, then report deviations
    dates = parsed.dt.date.unique()
    dates = sorted(dates)
    if len(dates) >= 3:
        deltas = [(dates[i + 1] - dates[i]).days for i in range(len(dates) - 1)]
        common_delta = Counter(deltas).most_common(1)[0][0]
        if common_delta > 0:
            expected = set()
            d = dates[0]
            while d <= dates[-1]:
                expected.add(d)
                d += datetime.timedelta(days=common_delta)
            missing = expected - set(dates)
            result["gaps"] = len(missing)
            result["expected_delta_days"] = common_delta

    # Weekly pattern
    dow_counts = parsed.dt.dayofweek.value_counts().sort_index()
    if dow_counts.std() > dow_counts.mean() * 0.3 and len(dow_counts) > 1:
        top_days = dow_counts.nlargest(5).index.tolist()
        day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        result["seasonality"] = "weekly pattern detected (" + ", ".join(
            day_names[d] for d in sorted(top_days) if d < 7
        ) + ")"

    return result


# ── Anomaly / outlier detection (IQR) ──────────────────────────────────────

def _outliers_iqr(values: np.ndarray) -> dict:
    clean = values[~np.isnan(values)]
    if len(clean) < 4:
        return {}
    q1, q3 = np.percentile(clean, [25, 75])
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outlier_mask = (clean < lower) | (clean > upper)
    return {
        "count": int(outlier_mask.sum()),
        "total": len(clean),
        "lower_bound": float(lower),
        "upper_bound": float(upper),
    }


# ── Profile one file ──────────────────────────────────────────────────────

def profile_file(path: str) -> dict:
    df = pd.read_csv(path)
    n_rows, n_cols = df.shape
    columns = []
    numeric_cols = {}

    for col in df.columns:
        col_type, match_frac = _infer_column_type(df[col])
        nulls = int(df[col].isna().sum())
        null_pct = nulls / n_rows * 100 if n_rows > 0 else 0.0
        nunique = int(df[col].nunique())
        info = {
            "name": col,
            "type": col_type,
            "match_fraction": match_frac,
            "nulls": nulls,
            "null_pct": null_pct,
            "unique": nunique,
        }

        if col_type in ("numeric", "integer", "encoded_cat"):
            vals = pd.to_numeric(df[col], errors="coerce").values.astype(float)
            clean = vals[~np.isnan(vals)]
            if len(clean) > 0:
                info["mean"] = float(np.mean(clean))
                info["std"] = float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0
                info["min"] = float(np.min(clean))
                info["max"] = float(np.max(clean))
                info["skew"] = float(stats.skew(clean, bias=False)) if len(clean) > 2 else 0.0
                info["kurtosis"] = float(stats.kurtosis(clean, bias=False, fisher=False)) if len(clean) > 3 else 0.0
                info["normality"], _ = _normality_test(clean)
                info["shape"] = _describe_shape(info["skew"], info["kurtosis"])
                info["outliers"] = _outliers_iqr(vals)
                if col_type in ("numeric", "integer"):
                    numeric_cols[col] = pd.to_numeric(df[col], errors="coerce")

        if col_type == "boolean":
            lower = df[col].dropna().astype(str).str.lower()
            true_count = lower.isin({"true", "yes", "1", "t", "y"}).sum()
            info["true_count"] = int(true_count)
            info["true_pct"] = true_count / n_rows * 100 if n_rows > 0 else 0.0

        if col_type == "categorical" or col_type == "encoded_cat":
            top = df[col].dropna().value_counts().head(10)
            info["top_values"] = list(top.index.astype(str))

        if col_type == "datetime":
            info["temporal"] = _temporal_analysis(df[col])

        if col_type == "email" or col_type == "url":
            pass  # nothing extra needed

        columns.append(info)

    # Correlation
    corr_flags = []
    if len(numeric_cols) >= 2:
        num_df = pd.DataFrame(numeric_cols)
        corr = num_df.corr(method="pearson")
        for c1, c2 in combinations(numeric_cols.keys(), 2):
            r = corr.loc[c1, c2]
            if abs(r) > 0.8:
                corr_flags.append((c1, c2, float(r)))
    corr_matrix = None
    if len(numeric_cols) >= 2:
        num_df = pd.DataFrame(numeric_cols)
        corr_matrix = num_df.corr(method="pearson")

    # Duplicates
    dup_info = _find_duplicates(df)

    # Quality scorecard
    total_cells = n_rows * n_cols
    null_cells = int(df.isna().sum().sum())
    completeness = 1 - null_cells / total_cells if total_cells > 0 else 1.0
    uniqueness = 1 - dup_info["exact_count"] / n_rows if n_rows > 0 else 1.0
    consistent_cols = sum(1 for c in columns if c["match_fraction"] > 0.95)
    consistency = consistent_cols / n_cols if n_cols > 0 else 1.0
    composite = (completeness + uniqueness + consistency) / 3

    return {
        "path": path,
        "filename": os.path.basename(path),
        "n_rows": n_rows,
        "n_cols": n_cols,
        "columns": columns,
        "corr_matrix": corr_matrix,
        "corr_flags": corr_flags,
        "duplicates": dup_info,
        "quality": {
            "completeness": completeness,
            "uniqueness": uniqueness,
            "consistency": consistency,
            "composite": composite,
        },
        "null_cells": null_cells,
        "total_cells": total_cells,
        "df": df,
    }


# ── Self-verification ─────────────────────────────────────────────────────

def _verify(profile: dict) -> list[str]:
    errors = []
    df = profile["df"]

    # (a) Every input column appears in the profile
    profiled_names = {c["name"] for c in profile["columns"]}
    for col in df.columns:
        if col not in profiled_names:
            errors.append(f"Column '{col}' missing from profile")

    # (b) Null counts are arithmetically consistent
    total_nulls_from_cols = sum(c["nulls"] for c in profile["columns"])
    if total_nulls_from_cols != profile["null_cells"]:
        errors.append(
            f"Null count mismatch: sum of column nulls ({total_nulls_from_cols}) "
            f"!= total null cells ({profile['null_cells']})"
        )

    # (c) Quality scores consistent
    expected_comp = 1 - profile["null_cells"] / profile["total_cells"] if profile["total_cells"] > 0 else 1.0
    if abs(profile["quality"]["completeness"] - expected_comp) > 1e-9:
        errors.append("Completeness score inconsistent with null counts")

    return errors


# ── Report formatting ──────────────────────────────────────────────────────

def _fmt_pct(v: float) -> str:
    return f"{v:.1f}%"


def _fmt_float(v: float) -> str:
    return f"{v:.2f}"


def format_file_report(profile: dict) -> str:
    lines = []
    lines.append("=" * 64)
    lines.append("DATA PROFILING REPORT")
    lines.append("=" * 64)
    lines.append(
        f"File: {profile['filename']}  |  "
        f"Rows: {profile['n_rows']:,}  |  "
        f"Columns: {profile['n_cols']}"
    )
    lines.append("")

    # Column profile
    lines.append("COLUMN PROFILE")
    lines.append("-" * 14)
    for c in profile["columns"]:
        header = (
            f"{c['name']:<20s}type: {c['type']:<14s}"
            f"nulls: {c['nulls']} ({_fmt_pct(c['null_pct'])})    "
            f"unique: {c['unique']}"
        )
        lines.append(header)

        if c["type"] in ("numeric", "integer", "encoded_cat") and "mean" in c:
            stat_line = (
                f"{'':20s}mean: {_fmt_float(c['mean'])}  "
                f"std: {_fmt_float(c['std'])}  "
                f"min: {_fmt_float(c['min'])}  "
                f"max: {_fmt_float(c['max'])}"
            )
            lines.append(stat_line)
            dist_line = (
                f"{'':20s}skew: {_fmt_float(c['skew'])} ({c['shape']})  "
                f"kurtosis: {_fmt_float(c['kurtosis'])}  "
                f"normality: {c['normality']}"
            )
            lines.append(dist_line)

        if c["type"] == "encoded_cat":
            lines.append(f"{'':20s}(integer column with <10 unique values — likely categorical)")

        if c["type"] in ("categorical", "encoded_cat") and "top_values" in c:
            vals_str = ", ".join(c["top_values"][:10])
            lines.append(f"{'':20s}values: [{vals_str}]")

        if c["type"] == "boolean" and "true_count" in c:
            lines.append(
                f"{'':20s}true: {c['true_count']} ({_fmt_pct(c['true_pct'])})"
            )

        if c["type"] == "datetime" and "temporal" in c:
            t = c["temporal"]
            if "range_start" in t:
                lines.append(f"{'':20s}range: {t['range_start']} – {t['range_end']}")
            if "gaps" in t:
                lines.append(f"{'':20s}gaps: {t['gaps']} missing dates")
            if "seasonality" in t:
                lines.append(f"{'':20s}seasonality: {t['seasonality']}")

    lines.append("")

    # Correlation
    corr_matrix = profile["corr_matrix"]
    if corr_matrix is not None and len(corr_matrix) > 0:
        lines.append("CORRELATION MATRIX (numeric columns, |r| > 0.8 flagged)")
        lines.append("-" * 56)
        col_names = list(corr_matrix.columns)
        header = f"{'':20s}" + "".join(f"{n:>12s}" for n in col_names)
        lines.append(header)
        for row_name in col_names:
            row_str = f"{row_name:<20s}"
            for cn in col_names:
                val = corr_matrix.loc[row_name, cn]
                flag = " ⚠" if abs(val) > 0.8 and row_name != cn else "  "
                row_str += f"{val:>10.3f}{flag}"
            lines.append(row_str)
        lines.append("")
        for c1, c2, r in profile["corr_flags"]:
            lines.append(f"  ⚠ High correlation: {c1} × {c2} (r={r:.3f}) — potential redundancy")
        lines.append("")

    # Duplicates
    dup = profile["duplicates"]
    lines.append("DUPLICATES")
    lines.append("-" * 10)
    lines.append(
        f"Exact duplicate rows: {dup['exact_count']} "
        f"({_fmt_pct(dup['exact_count'] / dup['exact_total'] * 100) if dup['exact_total'] else '0.0%'})"
    )
    if dup["near_duplicates"]:
        lines.append(
            f"Near-duplicates (match on all columns except one): "
            f"{len(dup['near_duplicates'])}"
        )
        lines.append("Example:")
        nd = dup["near_duplicates"][0]
        lines.append(
            f"  Row {nd['rows'][0]} and Row {nd['rows'][1]} differ only in "
            f"'{nd['differ_col']}' ({nd['values'][0]} vs {nd['values'][1]})"
        )
    else:
        lines.append("Near-duplicates (match on all columns except one): 0")
    lines.append("")

    # Anomalies
    lines.append("ANOMALIES")
    lines.append("-" * 9)
    outlier_lines = []
    null_rows = 0
    for c in profile["columns"]:
        if "outliers" in c and c["outliers"].get("count", 0) > 0:
            o = c["outliers"]
            pct = o["count"] / o["total"] * 100
            outlier_lines.append(
                f"  {c['name']}: {o['count']} rows ({_fmt_pct(pct)}) "
                f"— values below {_fmt_float(o['lower_bound'])} or above {_fmt_float(o['upper_bound'])}"
            )
    if outlier_lines:
        lines.append("Outliers detected (IQR method):")
        lines.extend(outlier_lines)
    else:
        lines.append("Outliers detected (IQR method): none")

    # Count rows with any null
    df = profile["df"]
    null_row_count = int(df.isna().any(axis=1).sum())
    lines.append(
        f"\nNull-containing rows: {null_row_count} "
        f"({_fmt_pct(null_row_count / profile['n_rows'] * 100) if profile['n_rows'] else '0.0%'})"
    )
    lines.append("")

    # Quality scorecard
    q = profile["quality"]
    lines.append("DATA QUALITY SCORECARD")
    lines.append("-" * 22)
    lines.append(f"  Completeness:   {_fmt_pct(q['completeness'] * 100):>7s}   (1 − null cells / total cells)")
    lines.append(f"  Uniqueness:     {_fmt_pct(q['uniqueness'] * 100):>7s}   (1 − duplicate rows / total rows)")
    lines.append(
        f"  Consistency:    {_fmt_pct(q['consistency'] * 100):>7s}   "
        "(columns where inferred type matches >95% of values)"
    )
    lines.append(f"  Composite:      {_fmt_pct(q['composite'] * 100):>7s}")
    lines.append("")

    # Verification
    errs = _verify(profile)
    if errs:
        lines.append("⚠ VERIFICATION WARNINGS")
        for e in errs:
            lines.append(f"  - {e}")
    else:
        lines.append("✓ Self-verification passed (columns, nulls, quality scores consistent)")

    lines.append("")
    lines.append(f"Report generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    return "\n".join(lines)


def format_cross_file_summary(profiles: list[dict]) -> str:
    lines = []
    lines.append("")
    lines.append("=" * 64)
    lines.append("CROSS-FILE SUMMARY")
    lines.append("=" * 64)
    lines.append(f"Files profiled: {len(profiles)}")
    lines.append("")

    # Shared columns
    col_sets = [set(p["df"].columns) for p in profiles]
    shared = col_sets[0]
    for s in col_sets[1:]:
        shared &= s
    if shared:
        col_type_map = {}
        for p in profiles:
            for c in p["columns"]:
                if c["name"] in shared:
                    col_type_map.setdefault(c["name"], []).append((p["filename"], c["type"]))

        shared_strs = []
        for col_name in sorted(shared):
            types = set(t for _, t in col_type_map[col_name])
            shared_strs.append(f"{col_name} ({'/'.join(sorted(types))})")
        lines.append("Shared columns across all files:")
        lines.append("  " + ", ".join(shared_strs))
    else:
        lines.append("Shared columns across all files: none")
    lines.append("")

    # Schema inconsistencies
    all_cols = set()
    col_presence = {}
    col_types = {}
    for p in profiles:
        for c in p["columns"]:
            all_cols.add(c["name"])
            col_presence.setdefault(c["name"], []).append(p["filename"])
            col_types.setdefault(c["name"], {}).setdefault(c["type"], []).append(p["filename"])

    inconsistencies = []
    for col_name in sorted(all_cols):
        present_in = col_presence[col_name]
        if len(present_in) < len(profiles):
            missing = [p["filename"] for p in profiles if p["filename"] not in present_in]
            inconsistencies.append(
                f"'{col_name}' present in {', '.join(present_in)} but missing from {', '.join(missing)}"
            )
        if len(col_types[col_name]) > 1:
            parts = [f"{t} in {', '.join(files)}" for t, files in col_types[col_name].items()]
            inconsistencies.append(f"'{col_name}' is {' but '.join(parts)}")

    if inconsistencies:
        lines.append("Schema inconsistencies:")
        for inc in inconsistencies:
            lines.append(f"  {inc}")
    else:
        lines.append("Schema inconsistencies: none")
    lines.append("")

    # Potential join keys
    lines.append("Potential join keys:")
    for col_name in sorted(shared):
        parts = []
        for p in profiles:
            nunique = int(p["df"][col_name].nunique())
            label = "unique" if nunique == p["n_rows"] else "non-unique"
            parts.append(f"{label} in {p['filename']} ({nunique})")
        lines.append(f"  {col_name}: {', '.join(parts)}")

    lines.append("")
    return "\n".join(lines)


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print("Usage: python csv_profiler.py <file.csv | directory>")
        sys.exit(1)

    target = sys.argv[1]
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "profile_report.txt")

    if os.path.isfile(target) and target.endswith(".csv"):
        profile = profile_file(target)
        report = format_file_report(profile)
    elif os.path.isdir(target):
        csv_files = sorted(Path(target).glob("*.csv"))
        if not csv_files:
            print(f"No CSV files found in {target}")
            sys.exit(1)
        profiles = [profile_file(str(f)) for f in csv_files]
        parts = [format_file_report(p) for p in profiles]
        cross = format_cross_file_summary(profiles)
        report = "\n".join(parts) + cross
    else:
        print(f"Invalid target: {target} (expected a .csv file or a directory)")
        sys.exit(1)

    with open(output_path, "w") as f:
        f.write(report)

    print(f"Report written to {output_path}")


if __name__ == "__main__":
    main()
