#!/usr/bin/env python3
"""CSV Data Profiler — reads CSV files and produces a structured profiling report."""

import sys
import os
import re
import csv
from pathlib import Path
from datetime import datetime
from collections import Counter
from itertools import combinations

import warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", message="Could not infer format")

OUTPUT_DIR = Path("output")
REPORT_FILE = OUTPUT_DIR / "profile_report.txt"

# ── Type inference ───────────────────────────────────────────────────────────

EMAIL_RE = re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$")
URL_RE = re.compile(r"^https?://[^\s]+$")

def infer_type(series: pd.Series) -> str:
    non_null = series.dropna()
    if len(non_null) == 0:
        return "categorical"

    if series.dtype == bool or set(non_null.astype(str).str.strip().str.lower().unique()) <= {
        "true", "false", "yes", "no", "1", "0", "t", "f", "y", "n"
    }:
        return "boolean"

    if pd.api.types.is_integer_dtype(series):
        if non_null.nunique() < 10:
            return "encoded_categorical"
        return "integer"

    if pd.api.types.is_float_dtype(series):
        if non_null.nunique() < 10:
            return "encoded_categorical"
        return "numeric"

    str_vals = non_null.astype(str).str.strip()

    email_frac = str_vals.apply(lambda v: bool(EMAIL_RE.match(v))).mean()
    if email_frac > 0.8:
        return "email"

    url_frac = str_vals.apply(lambda v: bool(URL_RE.match(v))).mean()
    if url_frac > 0.8:
        return "url"

    try:
        sample = str_vals.head(50)
        parsed_sample = pd.to_datetime(sample, errors="coerce")
        if parsed_sample.notna().mean() > 0.8:
            has_digit = sample.str.contains(r"\d", regex=True).mean() > 0.8
            if has_digit:
                parsed_all = pd.to_datetime(str_vals, errors="coerce")
                if parsed_all.notna().mean() > 0.8:
                    return "datetime"
    except (ValueError, TypeError):
        pass

    if non_null.nunique() < 10:
        try:
            numeric = pd.to_numeric(str_vals, errors="coerce")
            if numeric.notna().mean() > 0.95:
                return "encoded_categorical"
        except Exception:
            pass

    return "categorical"


def type_match_pct(series: pd.Series, inferred_type: str) -> float:
    non_null = series.dropna()
    if len(non_null) == 0:
        return 100.0

    if inferred_type in ("integer", "encoded_categorical"):
        if pd.api.types.is_integer_dtype(series):
            return 100.0
        try:
            numeric = pd.to_numeric(non_null, errors="coerce")
            match_rate = numeric.notna().mean()
            if inferred_type == "integer":
                int_rate = (numeric.dropna() == numeric.dropna().astype(int)).mean() if numeric.notna().any() else 0
                return round(match_rate * int_rate * 100, 1)
            return round(match_rate * 100, 1)
        except Exception:
            return 0.0

    if inferred_type == "numeric":
        if pd.api.types.is_numeric_dtype(series):
            return 100.0
        numeric = pd.to_numeric(non_null, errors="coerce")
        return round(numeric.notna().mean() * 100, 1)

    if inferred_type == "boolean":
        bool_vals = {"true", "false", "yes", "no", "1", "0", "t", "f", "y", "n"}
        return round(non_null.astype(str).str.strip().str.lower().isin(bool_vals).mean() * 100, 1)

    if inferred_type == "datetime":
        try:
            parsed = pd.to_datetime(non_null, errors="coerce")
            return round(parsed.notna().mean() * 100, 1)
        except Exception:
            return 0.0

    if inferred_type == "email":
        return round(non_null.astype(str).apply(lambda v: bool(EMAIL_RE.match(v.strip()))).mean() * 100, 1)

    if inferred_type == "url":
        return round(non_null.astype(str).apply(lambda v: bool(URL_RE.match(v.strip()))).mean() * 100, 1)

    return 100.0


# ── Distribution analysis ────────────────────────────────────────────────────

def distribution_stats(series: pd.Series) -> dict | None:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) < 3:
        return None

    result = {
        "mean": round(float(s.mean()), 2),
        "std": round(float(s.std()), 2),
        "min": round(float(s.min()), 2),
        "max": round(float(s.max()), 2),
        "skew": round(float(s.skew()), 2),
        "kurtosis": round(float(s.kurtosis()), 2),
    }

    if len(s) < 5000:
        try:
            stat_val, p_val = stats.shapiro(s.sample(min(len(s), 5000), random_state=42))
            result["normality_test"] = "Shapiro-Wilk"
        except Exception:
            stat_val, p_val = stats.normaltest(s)
            result["normality_test"] = "D'Agostino-Pearson"
    else:
        stat_val, p_val = stats.normaltest(s)
        result["normality_test"] = "D'Agostino-Pearson"

    result["normality_p"] = round(float(p_val), 4)
    result["normality_label"] = "normal" if p_val > 0.05 else "non-normal"

    skew = result["skew"]
    kurt = result["kurtosis"]
    if abs(skew) < 0.5:
        result["shape"] = "approximately symmetric"
    elif skew > 0:
        result["shape"] = "right-skewed"
    else:
        result["shape"] = "left-skewed"

    if kurt > 3:
        result["shape"] += ", heavy-tailed"
    elif kurt < -1:
        result["shape"] += ", light-tailed"

    return result


# ── Outlier detection (IQR) ──────────────────────────────────────────────────

def detect_outliers(series: pd.Series) -> dict | None:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) == 0:
        return None

    q1 = float(s.quantile(0.25))
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1
    if iqr == 0:
        return None

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    mask = (s < lower) | (s > upper)
    n_outliers = int(mask.sum())
    if n_outliers == 0:
        return None

    return {
        "n": n_outliers,
        "pct": round(n_outliers / len(s) * 100, 1),
        "lower_bound": round(lower, 2),
        "upper_bound": round(upper, 2),
        "q1": round(q1, 2),
        "q3": round(q3, 2),
        "iqr": round(iqr, 2),
    }


# ── Duplicate detection ─────────────────────────────────────────────────────

def detect_duplicates(df: pd.DataFrame) -> dict:
    exact_dupes = df.duplicated(keep=False)
    n_exact = int(exact_dupes.sum())
    exact_groups = df[exact_dupes].groupby(list(df.columns)).size().reset_index(name="_count_")
    n_exact_groups = len(exact_groups[exact_groups["_count_"] > 1])

    near_dupes = []
    n_near = 0
    example = None
    cols = list(df.columns)
    if len(cols) > 1 and len(df) <= 10000:
        for skip_col in cols:
            check_cols = [c for c in cols if c != skip_col]
            duped = df.duplicated(subset=check_cols, keep=False)
            groups = df[duped].groupby(check_cols).filter(lambda g: len(g) > 1)
            if len(groups) > 0 and example is None:
                group_key = groups.iloc[0][check_cols].to_dict()
                match = df.loc[(df[check_cols] == pd.Series(group_key)).all(axis=1)]
                if len(match) >= 2:
                    r1, r2 = match.index[0], match.index[1]
                    diff_val1 = df.loc[r1, skip_col]
                    diff_val2 = df.loc[r2, skip_col]
                    example = {
                        "row1": int(r1) + 2,
                        "row2": int(r2) + 2,
                        "diff_col": skip_col,
                        "val1": str(diff_val1),
                        "val2": str(diff_val2),
                    }
            near_dupes.append((skip_col, int(duped.sum())))

    n_near_total = sum(c for _, c in near_dupes if c > 0) if near_dupes else 0

    return {
        "exact_count": n_exact,
        "exact_pct": round(n_exact / len(df) * 100, 1) if len(df) > 0 else 0,
        "near_dupes": near_dupes,
        "near_total": n_near_total,
        "example": example,
    }


# ── Temporal analysis ────────────────────────────────────────────────────────

def temporal_analysis(series: pd.Series) -> dict | None:
    try:
        dt = pd.to_datetime(series, errors="coerce")
    except Exception:
        return None

    dt_valid = dt.dropna().sort_values()
    if len(dt_valid) < 2:
        return None

    result = {
        "range_start": str(dt_valid.iloc[0].date()),
        "range_end": str(dt_valid.iloc[-1].date()),
    }

    daily = dt_valid.dt.date.value_counts().sort_index()
    all_dates = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    missing_dates = set(all_dates.date) - set(daily.index)
    result["missing_dates"] = len(missing_dates)

    day_of_week = dt_valid.dt.dayofweek.value_counts().sort_index()
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    if len(day_of_week) >= 2:
        mean_count = day_of_week.mean()
        std_count = day_of_week.std()
        if std_count > 0 and std_count / mean_count > 0.3:
            top_days = day_of_week.nlargest(3).index.tolist()
            result["weekly_pattern"] = [day_names[d] for d in top_days]

    monthly = dt_valid.dt.month.value_counts().sort_index()
    if len(monthly) >= 3:
        mean_m = monthly.mean()
        std_m = monthly.std()
        if std_m > 0 and std_m / mean_m > 0.3:
            result["monthly_variation"] = True

    return result


# ── Correlation analysis ─────────────────────────────────────────────────────

def correlation_analysis(df: pd.DataFrame) -> dict:
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 2:
        return {"matrix": None, "flagged": []}

    corr = numeric_df.corr()
    flagged = []
    seen = set()
    for c1, c2 in combinations(corr.columns, 2):
        r = corr.loc[c1, c2]
        if abs(r) > 0.8 and (c1, c2) not in seen:
            flagged.append((c1, c2, round(float(r), 3)))
            seen.add((c1, c2))

    return {"matrix": corr, "flagged": flagged}


# ── Quality scorecard ────────────────────────────────────────────────────────

def quality_scorecard(df: pd.DataFrame, type_map: dict, dupes: dict) -> dict:
    total_cells = df.shape[0] * df.shape[1]
    null_cells = int(df.isna().sum().sum())
    completeness = round((1 - null_cells / total_cells) * 100, 1) if total_cells > 0 else 100.0

    uniqueness = round((1 - dupes["exact_count"] / len(df)) * 100, 1) if len(df) > 0 else 100.0

    consistent_cols = 0
    for col in df.columns:
        pct = type_match_pct(df[col], type_map.get(col, "categorical"))
        if pct >= 95.0:
            consistent_cols += 1
    consistency = round(consistent_cols / len(df.columns) * 100, 1) if len(df.columns) > 0 else 100.0

    composite = round((completeness + uniqueness + consistency) / 3, 1)

    return {
        "completeness": completeness,
        "uniqueness": uniqueness,
        "consistency": consistency,
        "composite": composite,
    }


# ── Profile a single file ───────────────────────────────────────────────────

def profile_file(csv_path: Path) -> dict:
    df = pd.read_csv(csv_path)
    nrows, ncols = df.shape

    type_map = {}
    col_profiles = []
    for col in df.columns:
        itype = infer_type(df[col])
        type_map[col] = itype
        nulls = int(df[col].isna().sum())
        null_pct = round(nulls / nrows * 100, 1) if nrows > 0 else 0
        unique = int(df[col].nunique())

        profile = {
            "name": col,
            "type": itype,
            "nulls": nulls,
            "null_pct": null_pct,
            "unique": unique,
        }

        if itype in ("integer", "numeric", "encoded_categorical"):
            dist = distribution_stats(df[col])
            if dist:
                profile["distribution"] = dist

        if itype == "categorical":
            vals = df[col].dropna().value_counts()
            if len(vals) <= 20:
                profile["values"] = list(vals.index)
            else:
                profile["top_values"] = list(vals.head(10).index)
                profile["n_values"] = len(vals)

        if itype == "boolean":
            vals = df[col].dropna().astype(str).str.strip().str.lower()
            true_vals = vals.isin(["true", "yes", "1", "t", "y"])
            profile["true_count"] = int(true_vals.sum())
            profile["true_pct"] = round(true_vals.sum() / len(vals) * 100, 1) if len(vals) > 0 else 0

        if itype == "datetime":
            temp = temporal_analysis(df[col])
            if temp:
                profile["temporal"] = temp

        col_profiles.append(profile)

    outliers = {}
    for col in df.select_dtypes(include=[np.number]).columns:
        o = detect_outliers(df[col])
        if o:
            outliers[col] = o

    corr = correlation_analysis(df)
    dupes = detect_duplicates(df)
    quality = quality_scorecard(df, type_map, dupes)

    return {
        "file": csv_path.name,
        "path": str(csv_path),
        "nrows": nrows,
        "ncols": ncols,
        "columns": df.columns.tolist(),
        "type_map": type_map,
        "col_profiles": col_profiles,
        "outliers": outliers,
        "correlation": corr,
        "duplicates": dupes,
        "quality": quality,
    }


# ── Self-verification ────────────────────────────────────────────────────────

def verify(profiles: list[dict]) -> list[str]:
    issues = []
    for p in profiles:
        profiled_cols = {cp["name"] for cp in p["col_profiles"]}
        input_cols = set(p["columns"])
        missing = input_cols - profiled_cols
        if missing:
            issues.append(f"{p['file']}: columns missing from profile: {missing}")

        total_nulls_reported = sum(cp["nulls"] for cp in p["col_profiles"])
        total_nulls_check = sum(
            int(pd.read_csv(p["path"])[col].isna().sum()) for col in p["columns"]
        )
        if total_nulls_reported != total_nulls_check:
            issues.append(
                f"{p['file']}: null count mismatch — reported {total_nulls_reported}, computed {total_nulls_check}"
            )

        q = p["quality"]
        nrows = p["nrows"]
        ncols = p["ncols"]
        total_cells = nrows * ncols
        expected_completeness = round((1 - total_nulls_reported / total_cells) * 100, 1) if total_cells else 100.0
        if abs(q["completeness"] - expected_completeness) > 0.2:
            issues.append(
                f"{p['file']}: completeness inconsistency — score {q['completeness']}% vs computed {expected_completeness}%"
            )

    return issues


# ── Report formatting ────────────────────────────────────────────────────────

def format_report(profiles: list[dict], verification_issues: list[str]) -> str:
    lines = []

    for p in profiles:
        lines.append("=" * 64)
        lines.append("DATA PROFILING REPORT")
        lines.append("=" * 64)
        lines.append(f"File: {p['file']}  |  Rows: {p['nrows']:,}  |  Columns: {p['ncols']}")
        lines.append("")

        # Column profile
        lines.append("COLUMN PROFILE")
        lines.append("-" * 14)
        for cp in p["col_profiles"]:
            main = f"{cp['name']:<28}type: {cp['type']:<20}nulls: {cp['nulls']} ({cp['null_pct']}%)    unique: {cp['unique']}"
            lines.append(main)

            pad = " " * 28
            if "distribution" in cp:
                d = cp["distribution"]
                stat_line = (
                    f"{pad}mean: {d['mean']}  std: {d['std']}  "
                    f"min: {d['min']}  max: {d['max']}"
                )
                lines.append(stat_line)
                shape_line = (
                    f"{pad}skew: {d['skew']} ({d['shape']})  "
                    f"kurtosis: {d['kurtosis']}  "
                    f"normality: {d['normality_label']} (p={d['normality_p']}, {d['normality_test']})"
                )
                lines.append(shape_line)

            if "values" in cp:
                lines.append(f"{pad}values: {cp['values']}")
            elif "top_values" in cp:
                lines.append(f"{pad}top values ({cp['n_values']} total): {cp['top_values']}")

            if "true_count" in cp:
                lines.append(f"{pad}true: {cp['true_count']} ({cp['true_pct']}%)")

            if "temporal" in cp:
                t = cp["temporal"]
                lines.append(f"{pad}range: {t['range_start']} – {t['range_end']}")
                if t.get("missing_dates"):
                    lines.append(f"{pad}gaps: {t['missing_dates']} missing dates")
                if t.get("weekly_pattern"):
                    lines.append(f"{pad}seasonality: weekly pattern detected ({', '.join(t['weekly_pattern'])})")
                if t.get("monthly_variation"):
                    lines.append(f"{pad}monthly variation detected")

            if cp["type"] == "encoded_categorical":
                lines.append(f"{pad}(integer/numeric column with <10 unique values — likely categorical)")

        lines.append("")

        # Correlation
        corr = p["correlation"]
        if corr["matrix"] is not None and len(corr["matrix"].columns) >= 2:
            lines.append("CORRELATION MATRIX (numeric columns, |r| > 0.8 flagged)")
            lines.append("-" * 56)
            mat = corr["matrix"]
            cw = 12
            lw = max(len(c) for c in mat.columns)
            lw = min(max(lw, 16), 24)
            header = " " * lw + "".join(f"{c[:cw]:<{cw}}" for c in mat.columns)
            lines.append(header)
            for row_name in mat.index:
                cells = []
                for c in mat.columns:
                    r_val = mat.loc[row_name, c]
                    flag = " ⚠" if abs(r_val) > 0.8 and row_name != c else ""
                    cells.append(f"{r_val:.3f}{flag:<{cw - 5}}")
                lines.append(f"{row_name[:lw]:<{lw}}{''.join(cells)}")
            lines.append("")
            if corr["flagged"]:
                for c1, c2, r in corr["flagged"]:
                    lines.append(f"  ⚠ High correlation: {c1} × {c2} (r={r}) — potential redundancy")
                lines.append("")

        # Duplicates
        lines.append("DUPLICATES")
        lines.append("-" * 10)
        d = p["duplicates"]
        lines.append(f"Exact duplicate rows: {d['exact_count']} ({d['exact_pct']}%)")
        if d["near_total"] > 0:
            near_cols = [(col, n) for col, n in d["near_dupes"] if n > 0]
            if near_cols:
                total_near = sum(n for _, n in near_cols)
                lines.append(
                    f"Near-duplicates (match on all columns except one): {total_near} rows involved"
                )
        else:
            lines.append("Near-duplicates (match on all columns except one): 0")
        if d["example"]:
            ex = d["example"]
            lines.append(f"Example:")
            lines.append(
                f"  Row {ex['row1']} and Row {ex['row2']} differ only in '{ex['diff_col']}' "
                f"({ex['val1']} vs {ex['val2']})"
            )
        lines.append("")

        # Anomalies
        lines.append("ANOMALIES")
        lines.append("-" * 9)
        if p["outliers"]:
            lines.append("Outliers detected (IQR method):")
            for col, o in p["outliers"].items():
                lines.append(
                    f"  {col}: {o['n']} rows ({o['pct']}%) — "
                    f"values below {o['lower_bound']} or above {o['upper_bound']}  "
                    f"[Q1={o['q1']}, Q3={o['q3']}, IQR={o['iqr']}]"
                )
        else:
            lines.append("No outliers detected via IQR method.")

        null_rows = sum(1 for cp in p["col_profiles"] if cp["nulls"] > 0)
        total_null_cells = sum(cp["nulls"] for cp in p["col_profiles"])
        lines.append("")
        lines.append(f"Columns with nulls: {null_rows}/{p['ncols']}")
        lines.append(f"Total null cells: {total_null_cells}")
        lines.append("")

        # Quality scorecard
        lines.append("DATA QUALITY SCORECARD")
        lines.append("-" * 22)
        q = p["quality"]
        lines.append(f"  Completeness:   {q['completeness']}%   (1 − null cells / total cells)")
        lines.append(f"  Uniqueness:     {q['uniqueness']}%   (1 − duplicate rows / total rows)")
        lines.append(f"  Consistency:    {q['consistency']}%   (columns where inferred type matches >95% of values)")
        lines.append(f"  Composite:      {q['composite']}%")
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
            for col in sorted(shared):
                types_per_file = [p["type_map"].get(col, "?") for p in profiles]
                lines.append(f"  {col} ({', '.join(set(types_per_file))})")
            lines.append("")

        # Schema inconsistencies
        all_cols = set.union(*all_col_sets) if all_col_sets else set()
        inconsistencies = []
        for col in sorted(all_cols):
            present_in = [p["file"] for p in profiles if col in set(p["columns"])]
            absent_from = [p["file"] for p in profiles if col not in set(p["columns"])]
            if present_in and absent_from:
                inconsistencies.append(
                    f"  '{col}' present in {', '.join(present_in)} but missing from {', '.join(absent_from)}"
                )
            types_seen = {p["type_map"][col] for p in profiles if col in p["type_map"]}
            if len(types_seen) > 1:
                type_detail = ", ".join(
                    f"{p['type_map'].get(col, '?')} in {p['file']}"
                    for p in profiles if col in p["type_map"]
                )
                inconsistencies.append(f"  '{col}' has different types: {type_detail}")

        if inconsistencies:
            lines.append("Schema inconsistencies:")
            lines.extend(inconsistencies)
            lines.append("")

        # Potential join keys
        lines.append("Potential join keys:")
        for col in sorted(shared):
            info_parts = []
            for p in profiles:
                n_unique = next(
                    (cp["unique"] for cp in p["col_profiles"] if cp["name"] == col), 0
                )
                label = "unique" if n_unique == p["nrows"] else f"non-unique ({n_unique})"
                info_parts.append(f"{label} in {p['file']}")
            lines.append(f"  {col}: {', '.join(info_parts)}")
        lines.append("")

    # Verification
    if verification_issues:
        lines.append("SELF-VERIFICATION ISSUES")
        lines.append("-" * 24)
        for issue in verification_issues:
            lines.append(f"  ⚠ {issue}")
        lines.append("")
    else:
        lines.append("SELF-VERIFICATION: All checks passed.")
        lines.append("")

    lines.append(f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append("=" * 64)

    return "\n".join(lines)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print("Usage: python csv_profiler.py <csv_file_or_directory>", file=sys.stderr)
        sys.exit(1)

    target = Path(sys.argv[1])
    csv_files = []

    if target.is_dir():
        csv_files = sorted(target.glob("*.csv"))
        if not csv_files:
            print(f"No CSV files found in {target}", file=sys.stderr)
            sys.exit(1)
    elif target.is_file() and target.suffix.lower() == ".csv":
        csv_files = [target]
    else:
        print(f"Not a CSV file or directory: {target}", file=sys.stderr)
        sys.exit(1)

    print(f"Profiling {len(csv_files)} file(s)...", file=sys.stderr)

    profiles = []
    for f in csv_files:
        print(f"  Processing: {f.name}", file=sys.stderr)
        p = profile_file(f)
        profiles.append(p)

    issues = verify(profiles)
    report = format_report(profiles, issues)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(report, encoding="utf-8")
    print(f"\nReport written to {REPORT_FILE}", file=sys.stderr)


if __name__ == "__main__":
    main()
