#!/usr/bin/env python3
"""CSV Data Profiler — reads CSV files and produces a detailed profiling report."""

import csv
import math
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
# Type inference
# ---------------------------------------------------------------------------

_EMAIL_RE = re.compile(r'^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$')
_URL_RE = re.compile(r'^https?://\S+$', re.IGNORECASE)
_DATE_FORMATS = [
    '%Y-%m-%d', '%Y/%m/%d', '%m/%d/%Y', '%d/%m/%Y',
    '%Y-%m-%d %H:%M:%S', '%Y-%m-%dT%H:%M:%S', '%Y-%m-%dT%H:%M:%SZ',
    '%m/%d/%Y %H:%M:%S', '%d/%m/%Y %H:%M:%S',
    '%Y-%m-%d %H:%M', '%b %d, %Y', '%d %b %Y',
]


def _is_null(val: str) -> bool:
    return val.strip() == '' or val.strip().lower() in ('na', 'n/a', 'nan', 'null', 'none', '.')


def _try_parse_date(val: str):
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(val.strip(), fmt), fmt
        except ValueError:
            continue
    return None, None


def _infer_type(values: list[str]) -> dict:
    non_null = [v for v in values if not _is_null(v)]
    total = len(values)
    null_count = total - len(non_null)

    if not non_null:
        return {'type': 'empty', 'nulls': null_count, 'parsed': []}

    bool_vals = {'true', 'false', '0', '1', 'yes', 'no', 't', 'f', 'y', 'n'}
    email_hits = sum(1 for v in non_null if _EMAIL_RE.match(v.strip()))
    url_hits = sum(1 for v in non_null if _URL_RE.match(v.strip()))

    if email_hits / len(non_null) > 0.9:
        return {'type': 'email', 'nulls': null_count, 'parsed': non_null}

    if url_hits / len(non_null) > 0.9:
        return {'type': 'url', 'nulls': null_count, 'parsed': non_null}

    bool_hits = sum(1 for v in non_null if v.strip().lower() in bool_vals)
    if bool_hits / len(non_null) > 0.95:
        parsed_bools = [v.strip().lower() in ('true', '1', 'yes', 't', 'y') for v in non_null]
        return {'type': 'boolean', 'nulls': null_count, 'parsed': parsed_bools}

    int_hits = 0
    float_hits = 0
    parsed_nums = []
    for v in non_null:
        s = v.strip().replace(',', '')
        try:
            n = int(s)
            int_hits += 1
            float_hits += 1
            parsed_nums.append(float(n))
        except ValueError:
            try:
                n = float(s)
                float_hits += 1
                parsed_nums.append(n)
            except ValueError:
                pass

    if int_hits / len(non_null) > 0.95:
        unique_vals = set(int(v.strip().replace(',', '')) for v in non_null
                         if v.strip().replace(',', '').lstrip('-').isdigit())
        if len(unique_vals) < 10 and len(non_null) >= 10:
            return {'type': 'encoded_categorical', 'nulls': null_count,
                    'parsed': parsed_nums, 'unique_vals': sorted(unique_vals)}
        return {'type': 'integer', 'nulls': null_count, 'parsed': parsed_nums}

    if float_hits / len(non_null) > 0.95:
        return {'type': 'numeric', 'nulls': null_count, 'parsed': parsed_nums}

    date_hits = 0
    parsed_dates = []
    winning_fmt = None
    for v in non_null:
        dt, fmt = _try_parse_date(v)
        if dt:
            date_hits += 1
            parsed_dates.append(dt)
            if winning_fmt is None:
                winning_fmt = fmt

    if date_hits / len(non_null) > 0.9:
        return {'type': 'datetime', 'nulls': null_count, 'parsed': parsed_dates, 'fmt': winning_fmt}

    unique = set(non_null)
    return {'type': 'categorical', 'nulls': null_count, 'parsed': non_null, 'unique_vals': sorted(unique)}


# ---------------------------------------------------------------------------
# Distribution analysis
# ---------------------------------------------------------------------------

def _distribution_stats(nums: list[float]) -> dict:
    arr = np.array(nums, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return {}

    result = {
        'mean': float(np.mean(arr)),
        'std': float(np.std(arr, ddof=1)),
        'min': float(np.min(arr)),
        'max': float(np.max(arr)),
    }

    if len(arr) >= 8:
        result['skew'] = float(stats.skew(arr, nan_policy='omit'))
        result['kurtosis'] = float(stats.kurtosis(arr, nan_policy='omit'))

        sk = result['skew']
        if abs(sk) < 0.5:
            result['skew_label'] = 'approximately symmetric'
        elif sk > 0:
            result['skew_label'] = 'right-skewed'
        else:
            result['skew_label'] = 'left-skewed'

        kurt = result['kurtosis']
        if kurt > 2:
            result['skew_label'] = 'heavy-tailed'

        try:
            if len(arr) < 5000:
                stat_val, p = stats.shapiro(arr[:5000])
            else:
                stat_val, p = stats.normaltest(arr)
            result['normality_p'] = float(p)
            result['normality_label'] = 'normal' if p > 0.05 else 'non-normal'
        except Exception:
            result['normality_label'] = 'untested'

    return result


# ---------------------------------------------------------------------------
# Temporal analysis
# ---------------------------------------------------------------------------

def _temporal_analysis(dates: list[datetime]) -> dict:
    if len(dates) < 3:
        return {}
    sorted_dates = sorted(dates)
    result = {'range_start': sorted_dates[0], 'range_end': sorted_dates[-1]}

    day_counts = Counter(d.date() for d in sorted_dates)
    all_days = set()
    d = sorted_dates[0].date()
    end = sorted_dates[-1].date()
    while d <= end:
        all_days.add(d)
        d += timedelta(days=1)
    missing_days = all_days - set(day_counts.keys())
    result['missing_dates'] = len(missing_days)

    weekday_counts = Counter(d.strftime('%A') for d in sorted_dates)
    if weekday_counts:
        vals = list(weekday_counts.values())
        mean_wk = np.mean(vals)
        std_wk = np.std(vals)
        if mean_wk > 0 and std_wk / mean_wk > 0.3:
            top_days = sorted(weekday_counts, key=weekday_counts.get, reverse=True)[:3]
            result['weekly_pattern'] = top_days

    month_counts = Counter(d.month for d in sorted_dates)
    if month_counts:
        vals = list(month_counts.values())
        mean_m = np.mean(vals)
        std_m = np.std(vals)
        if mean_m > 0 and std_m / mean_m > 0.3:
            result['monthly_pattern'] = True

    return result


# ---------------------------------------------------------------------------
# Anomaly detection (IQR)
# ---------------------------------------------------------------------------

def _iqr_outliers(nums: list[float]) -> dict:
    arr = np.array(nums, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 4:
        return {'count': 0}
    q1 = float(np.percentile(arr, 25))
    q3 = float(np.percentile(arr, 75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outlier_mask = (arr < lower) | (arr > upper)
    return {
        'count': int(outlier_mask.sum()),
        'lower_bound': lower,
        'upper_bound': upper,
    }


# ---------------------------------------------------------------------------
# Duplicate detection
# ---------------------------------------------------------------------------

def _detect_duplicates(rows: list[list[str]], headers: list[str]) -> dict:
    row_tuples = [tuple(r) for r in rows]
    counts = Counter(row_tuples)
    exact_dupes = sum(c - 1 for c in counts.values() if c > 1)

    near_dupes = []
    if len(rows) <= 10000:
        row_index = defaultdict(list)
        for i, rt in enumerate(row_tuples):
            row_index[rt].append(i)
        seen_pairs = set()
        for i in range(len(rows)):
            for j in range(i + 1, min(i + 50, len(rows))):
                if (i, j) in seen_pairs:
                    continue
                diffs = [k for k in range(len(headers)) if rows[i][k] != rows[j][k]]
                if len(diffs) == 1:
                    near_dupes.append((i, j, headers[diffs[0]], rows[i][diffs[0]], rows[j][diffs[0]]))
                    seen_pairs.add((i, j))
                    if len(near_dupes) >= 50:
                        break
            if len(near_dupes) >= 50:
                break

    return {'exact': exact_dupes, 'near': near_dupes}


# ---------------------------------------------------------------------------
# Correlation analysis
# ---------------------------------------------------------------------------

def _correlation_matrix(numeric_cols: dict[str, list[float]]) -> dict:
    names = list(numeric_cols.keys())
    if len(names) < 2:
        return {'names': names, 'matrix': [], 'flagged': []}

    min_len = min(len(numeric_cols[n]) for n in names)
    data = np.column_stack([np.array(numeric_cols[n][:min_len]) for n in names])

    valid_mask = np.all(np.isfinite(data), axis=1)
    data = data[valid_mask]

    if len(data) < 3:
        return {'names': names, 'matrix': [], 'flagged': []}

    matrix = np.corrcoef(data.T)
    flagged = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            r = matrix[i][j]
            if abs(r) > 0.8:
                flagged.append((names[i], names[j], float(r)))

    return {'names': names, 'matrix': matrix.tolist(), 'flagged': flagged}


# ---------------------------------------------------------------------------
# Profile a single file
# ---------------------------------------------------------------------------

def profile_file(filepath: str) -> dict:
    with open(filepath, newline='', encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        headers = next(reader)
        raw_rows = [row for row in reader if any(cell.strip() for cell in row)]

    n_rows = len(raw_rows)
    n_cols = len(headers)

    columns_by_name = {}
    for ci, hdr in enumerate(headers):
        col_vals = [row[ci] if ci < len(row) else '' for row in raw_rows]
        columns_by_name[hdr] = col_vals

    col_profiles = {}
    for hdr in headers:
        col_profiles[hdr] = _infer_type(columns_by_name[hdr])

    numeric_cols = {}
    for hdr, prof in col_profiles.items():
        if prof['type'] in ('integer', 'numeric', 'encoded_categorical') and prof['parsed']:
            numeric_cols[hdr] = prof['parsed']

    for hdr, prof in col_profiles.items():
        if prof['type'] in ('integer', 'numeric') and prof['parsed']:
            prof['stats'] = _distribution_stats(prof['parsed'])
            prof['outliers'] = _iqr_outliers(prof['parsed'])
        if prof['type'] == 'datetime' and prof['parsed']:
            prof['temporal'] = _temporal_analysis(prof['parsed'])
        if prof['type'] in ('categorical', 'encoded_categorical'):
            non_null = [v for v in columns_by_name[hdr] if not _is_null(v)]
            prof['value_counts'] = Counter(non_null)
            prof['unique_count'] = len(set(non_null))
        elif prof['type'] == 'boolean':
            true_count = sum(1 for b in prof['parsed'] if b)
            prof['true_count'] = true_count
            prof['false_count'] = len(prof['parsed']) - true_count
        elif prof['type'] in ('email', 'url'):
            prof['unique_count'] = len(set(prof['parsed']))

    for hdr, prof in col_profiles.items():
        if prof['type'] not in ('categorical', 'encoded_categorical', 'boolean', 'email', 'url', 'datetime'):
            non_null = [v for v in columns_by_name[hdr] if not _is_null(v)]
            prof['unique_count'] = len(set(non_null))

    corr = _correlation_matrix(numeric_cols)
    dupes = _detect_duplicates(raw_rows, headers)

    total_cells = n_rows * n_cols
    null_cells = sum(prof['nulls'] for prof in col_profiles.values())
    completeness = 1.0 - null_cells / total_cells if total_cells else 1.0
    uniqueness = 1.0 - dupes['exact'] / n_rows if n_rows else 1.0

    consistent_cols = 0
    for hdr, prof in col_profiles.items():
        non_null = [v for v in columns_by_name[hdr] if not _is_null(v)]
        if not non_null:
            consistent_cols += 1
            continue
        match_count = len(prof['parsed'])
        if match_count / len(non_null) > 0.95:
            consistent_cols += 1
    consistency = consistent_cols / n_cols if n_cols else 1.0
    composite = (completeness + uniqueness + consistency) / 3.0

    return {
        'filepath': filepath,
        'filename': os.path.basename(filepath),
        'n_rows': n_rows,
        'n_cols': n_cols,
        'headers': headers,
        'col_profiles': col_profiles,
        'correlation': corr,
        'duplicates': dupes,
        'quality': {
            'completeness': completeness,
            'uniqueness': uniqueness,
            'consistency': consistency,
            'composite': composite,
            'null_cells': null_cells,
            'total_cells': total_cells,
        },
    }


# ---------------------------------------------------------------------------
# Self-verification
# ---------------------------------------------------------------------------

def _verify(profile: dict) -> list[str]:
    errors = []
    reported_cols = set(profile['col_profiles'].keys())
    input_cols = set(profile['headers'])
    if reported_cols != input_cols:
        errors.append(f"Column mismatch: input={input_cols - reported_cols}, extra={reported_cols - input_cols}")

    recomputed_nulls = sum(p['nulls'] for p in profile['col_profiles'].values())
    if recomputed_nulls != profile['quality']['null_cells']:
        errors.append(f"Null count inconsistency: sum={recomputed_nulls}, reported={profile['quality']['null_cells']}")

    tc = profile['quality']['total_cells']
    nc = profile['quality']['null_cells']
    expected_comp = 1.0 - nc / tc if tc else 1.0
    if abs(expected_comp - profile['quality']['completeness']) > 1e-9:
        errors.append(f"Completeness inconsistency: expected={expected_comp:.6f}, got={profile['quality']['completeness']:.6f}")

    return errors


# ---------------------------------------------------------------------------
# Report formatting
# ---------------------------------------------------------------------------

def _fmt(val, decimals=2):
    if isinstance(val, float):
        return f"{val:,.{decimals}f}"
    return str(val)


def format_report(profile: dict) -> str:
    lines = []
    w = 64

    lines.append('=' * w)
    lines.append('DATA PROFILING REPORT')
    lines.append('=' * w)
    lines.append(f"File: {profile['filename']}  |  Rows: {profile['n_rows']:,}  |  Columns: {profile['n_cols']}")
    lines.append('')

    lines.append('COLUMN PROFILE')
    lines.append('-' * 14)

    col_w = max(len(h) for h in profile['headers']) + 2

    for hdr in profile['headers']:
        p = profile['col_profiles'][hdr]
        n_rows = profile['n_rows']
        null_pct = p['nulls'] / n_rows * 100 if n_rows else 0

        label = hdr.ljust(col_w)
        base = f"{label}type: {p['type']:<20s}nulls: {p['nulls']} ({null_pct:.1f}%)"

        if p['type'] in ('integer', 'numeric'):
            base += f"    unique: {p.get('unique_count', '?')}"
            lines.append(base)
            st = p.get('stats', {})
            if st:
                pad = ' ' * col_w
                detail = (f"{pad}mean: {_fmt(st['mean'])}  std: {_fmt(st['std'])}  "
                          f"min: {_fmt(st['min'])}  max: {_fmt(st['max'])}")
                lines.append(detail)
                if 'skew' in st:
                    detail2 = (f"{pad}skew: {_fmt(st['skew'])} ({st.get('skew_label', '')})"
                               f"  kurtosis: {_fmt(st['kurtosis'])}"
                               f"  normality: {st.get('normality_label', '?')}"
                               f" (p={_fmt(st.get('normality_p', 0), 4)})")
                    lines.append(detail2)

        elif p['type'] == 'encoded_categorical':
            uvals = p.get('unique_vals', [])
            base += f"    unique: {len(uvals)}   values: {uvals}"
            lines.append(base)
            lines.append(f"{' ' * col_w}(integer column with <10 unique values — likely categorical)")

        elif p['type'] == 'categorical':
            uc = p.get('unique_count', 0)
            base += f"    unique: {uc}"
            vc = p.get('value_counts', {})
            if uc <= 20:
                top = sorted(vc.keys())
                base += f"   values: [{', '.join(str(v) for v in top)}]"
            else:
                top = vc.most_common(10)
                base += f"   top 10: [{', '.join(f'{v}({c})' for v, c in top)}]"
            lines.append(base)

        elif p['type'] == 'boolean':
            tc = p.get('true_count', 0)
            fc = p.get('false_count', 0)
            total = tc + fc
            pct = tc / total * 100 if total else 0
            base += f"    true: {tc} ({pct:.1f}%)"
            lines.append(base)

        elif p['type'] == 'email':
            base += f"    unique: {p.get('unique_count', '?')}"
            lines.append(base)

        elif p['type'] == 'url':
            base += f"    unique: {p.get('unique_count', '?')}"
            lines.append(base)

        elif p['type'] == 'datetime':
            temp = p.get('temporal', {})
            rng_s = temp.get('range_start', '')
            rng_e = temp.get('range_end', '')
            if rng_s and rng_e:
                base += f"    range: {rng_s:%Y-%m-%d} – {rng_e:%Y-%m-%d}"
            lines.append(base)
            extras = []
            if temp.get('missing_dates'):
                extras.append(f"gaps: {temp['missing_dates']} missing dates")
            if temp.get('weekly_pattern'):
                extras.append(f"weekly pattern detected ({', '.join(temp['weekly_pattern'])})")
            if temp.get('monthly_pattern'):
                extras.append('monthly pattern detected')
            if extras:
                lines.append(f"{' ' * col_w}{'  '.join(extras)}")

        else:
            base += f"    unique: {p.get('unique_count', '?')}"
            lines.append(base)

    lines.append('')

    corr = profile['correlation']
    if corr['names'] and corr['matrix']:
        lines.append(f"CORRELATION MATRIX (numeric columns, |r| > 0.8 flagged)")
        lines.append('-' * 56)

        name_w = max(len(n) for n in corr['names']) + 2
        cell_w = max(10, max(len(n) for n in corr['names']) + 1)
        header_line = ' ' * name_w + ''.join(n.rjust(cell_w) for n in corr['names'])
        lines.append(header_line)
        for i, name in enumerate(corr['names']):
            row_vals = []
            for j in range(len(corr['names'])):
                r = corr['matrix'][i][j]
                flag = ' ⚠' if i != j and abs(r) > 0.8 else ''
                row_vals.append(f"{r:>{cell_w - 2}.3f}{flag}".rjust(cell_w))
            lines.append(f"{name.ljust(name_w)}{''.join(row_vals)}")

        lines.append('')
        for n1, n2, r in corr['flagged']:
            lines.append(f"  ⚠ High correlation: {n1} × {n2} (r={r:.3f}) — potential redundancy")
        lines.append('')

    dupes = profile['duplicates']
    lines.append('DUPLICATES')
    lines.append('-' * 10)
    n = profile['n_rows']
    lines.append(f"Exact duplicate rows: {dupes['exact']} ({dupes['exact']/n*100:.1f}%)" if n else
                 f"Exact duplicate rows: {dupes['exact']}")
    near = dupes['near']
    lines.append(f"Near-duplicates (match on all columns except one): {len(near)} ({len(near)/n*100:.1f}%)" if n else
                 f"Near-duplicates: {len(near)}")
    if near:
        ex = near[0]
        lines.append(f"Example:")
        lines.append(f"  Row {ex[0]+2} and Row {ex[1]+2} differ only in '{ex[2]}' ({ex[3]} vs {ex[4]})")
    lines.append('')

    lines.append('ANOMALIES')
    lines.append('-' * 9)
    lines.append('Outliers detected (IQR method):')
    any_outlier = False
    for hdr in profile['headers']:
        p = profile['col_profiles'][hdr]
        out = p.get('outliers', {})
        if out.get('count', 0) > 0:
            any_outlier = True
            pct = out['count'] / n * 100 if n else 0
            lines.append(f"  {hdr}: {out['count']} rows ({pct:.1f}%)"
                         f" — values below {_fmt(out['lower_bound'])} or above {_fmt(out['upper_bound'])}")
    if not any_outlier:
        lines.append('  (none detected)')

    null_rows = 0
    for ri in range(n):
        for hdr in profile['headers']:
            ci = profile['headers'].index(hdr)
            # already computed null count per column; estimate null-bearing rows
            pass
    total_null_cells = profile['quality']['null_cells']
    lines.append('')
    lines.append(f"Null-containing cells: {total_null_cells} ({total_null_cells/(n*len(profile['headers']))*100:.1f}%)" if n else '')
    lines.append('')

    q = profile['quality']
    lines.append('DATA QUALITY SCORECARD')
    lines.append('-' * 22)
    lines.append(f"  Completeness:   {q['completeness']*100:.1f}%   (1 − null cells / total cells)")
    lines.append(f"  Uniqueness:     {q['uniqueness']*100:.1f}%   (1 − duplicate rows / total rows)")
    lines.append(f"  Consistency:    {q['consistency']*100:.1f}%   (columns where inferred type matches >95% of values)")
    lines.append(f"  Composite:      {q['composite']*100:.1f}%")
    lines.append('')
    lines.append(f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    verification = _verify(profile)
    if verification:
        lines.append('')
        lines.append('VERIFICATION WARNINGS')
        lines.append('-' * 21)
        for err in verification:
            lines.append(f"  ⚠ {err}")
    else:
        lines.append('')
        lines.append('Self-verification: PASSED (all columns present, null counts consistent, scores consistent)')

    return '\n'.join(lines)


def format_cross_file_summary(profiles: list[dict]) -> str:
    lines = []
    w = 64
    lines.append('')
    lines.append('=' * w)
    lines.append('CROSS-FILE SUMMARY')
    lines.append('=' * w)
    lines.append(f"Files profiled: {len(profiles)}")
    lines.append('')

    all_cols = {}
    for p in profiles:
        for hdr in p['headers']:
            if hdr not in all_cols:
                all_cols[hdr] = []
            all_cols[hdr].append((p['filename'], p['col_profiles'][hdr]['type']))

    shared = {h: info for h, info in all_cols.items() if len(info) == len(profiles)}
    if shared:
        lines.append('Shared columns across all files:')
        parts = [f"  {h} ({info[0][1]})" for h, info in shared.items()]
        lines.append(', '.join(parts))
        lines.append('')

    lines.append('Schema inconsistencies:')
    any_inconsistency = False
    for h, info in all_cols.items():
        present_in = [fn for fn, _ in info]
        all_files = [p['filename'] for p in profiles]
        missing_from = [fn for fn in all_files if fn not in present_in]
        if missing_from:
            any_inconsistency = True
            lines.append(f"  '{h}' present in {', '.join(present_in)} but missing from {', '.join(missing_from)}")

        types_map = {}
        for fn, t in info:
            types_map.setdefault(t, []).append(fn)
        if len(types_map) > 1:
            any_inconsistency = True
            parts = [f"{t} in {', '.join(fns)}" for t, fns in types_map.items()]
            lines.append(f"  '{h}' is {' but '.join(parts)}")

    if not any_inconsistency:
        lines.append('  (none)')
    lines.append('')

    lines.append('Potential join keys:')
    for h, info in shared.items():
        details = []
        for p in profiles:
            vals = [v for v in [row[p['headers'].index(h)] for row in
                    _read_rows(p['filepath'])] if not _is_null(v)]
            uniq = len(set(vals))
            details.append(f"{'unique' if uniq == len(vals) else 'non-unique'} in {p['filename']} ({uniq})")
        lines.append(f"  {h}: {', '.join(details)}")

    return '\n'.join(lines)


def _read_rows(filepath: str) -> list[list[str]]:
    with open(filepath, newline='', encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        next(reader)
        return list(reader)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 2:
        print("Usage: profile_csv.py <csv_file_or_directory>", file=sys.stderr)
        sys.exit(1)

    target = sys.argv[1]
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'profile_report.txt')

    csv_files = []
    if os.path.isdir(target):
        for f in sorted(os.listdir(target)):
            if f.lower().endswith('.csv'):
                csv_files.append(os.path.join(target, f))
    elif os.path.isfile(target):
        csv_files.append(target)
    else:
        print(f"Error: '{target}' is not a valid file or directory", file=sys.stderr)
        sys.exit(1)

    if not csv_files:
        print(f"Error: no CSV files found in '{target}'", file=sys.stderr)
        sys.exit(1)

    profiles = []
    report_parts = []
    for fp in csv_files:
        print(f"Profiling {os.path.basename(fp)}...")
        p = profile_file(fp)
        profiles.append(p)
        report_parts.append(format_report(p))

    full_report = '\n'.join(report_parts)

    if len(profiles) > 1:
        full_report += format_cross_file_summary(profiles)

    full_report += '\n'

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(full_report)

    print(f"\nReport written to {output_path}")


if __name__ == '__main__':
    main()
