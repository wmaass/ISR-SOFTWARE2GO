# CSV Data Profiler

## Data

You will receive one or more CSV files. If a single file path is given as a command-line argument, profile that file. If a directory path is given, profile every CSV file in the directory and produce a cross-file summary.

## Target Output

Here is an example of the output a data analyst would produce after examining a CSV dataset:

```
================================================================
DATA PROFILING REPORT
================================================================
File: sales_data.csv  |  Rows: 1,000  |  Columns: 6

COLUMN PROFILE
--------------
order_id        type: integer      nulls: 0 (0.0%)    unique: 1000
customer_email  type: email        nulls: 5 (0.5%)    unique: 812
revenue         type: numeric      nulls: 12 (1.2%)   mean: 4823.11  std: 1204.33  min: 201.50  max: 9987.00
                skew: 0.34 (right-skewed)  kurtosis: 2.81  normality: normal (p=0.12)
region          type: categorical  nulls: 0 (0.0%)    unique: 4   values: [North, South, East, West]
order_date      type: datetime     nulls: 3 (0.3%)    range: 2022-01-01 – 2023-12-31
                gaps: 14 missing dates  seasonality: weekly pattern detected (Mon–Fri)
is_returned     type: boolean      nulls: 0 (0.0%)    true: 147 (14.7%)
status_code     type: encoded_cat  nulls: 0 (0.0%)    unique: 3   values: [1, 2, 3]
                (integer column with <10 unique values — likely categorical)

CORRELATION MATRIX (numeric columns, |r| > 0.8 flagged)
--------------------------------------------------------
                revenue   quantity
revenue         1.000     0.847 ⚠
quantity        0.847     1.000

  ⚠ High correlation: revenue × quantity (r=0.847) — potential redundancy

DUPLICATES
----------
Exact duplicate rows: 3 (0.3%)
Near-duplicates (match on all columns except one): 7 (0.7%)
Example:
  Row 142 and Row 891 differ only in 'order_date' (2023-03-15 vs 2023-03-16)

ANOMALIES
---------
Outliers detected (IQR method):
  revenue:  23 rows (2.3%)  — values below 102.50 or above 8,412.00
  quantity: 5 rows (0.5%)

Null-containing rows: 15 (1.5%)

DATA QUALITY SCORECARD
----------------------
  Completeness:   98.3%   (1 − null cells / total cells)
  Uniqueness:     99.7%   (1 − duplicate rows / total rows)
  Consistency:    100.0%  (columns where inferred type matches >95% of values)
  Composite:      97.7%

Report generated: 2024-03-15 09:42:11

================================================================
CROSS-FILE SUMMARY (if multiple files profiled)
================================================================
Files profiled: 3

Shared columns across all files:
  order_id (integer), customer_email (email), revenue (numeric)

Schema inconsistencies:
  'region' present in sales_data.csv and orders.csv but missing from returns.csv
  'quantity' is integer in sales_data.csv but numeric (with decimals) in orders.csv

Potential join keys:
  order_id: unique in sales_data.csv (1000), non-unique in returns.csv (147)
  customer_email: shared across all 3 files

================================================================
```

## Requirements

Build a system that reads CSV files and produces a report like the one above. The system must:

1. **Type inference**: Detect at minimum: integer, numeric, categorical, datetime, boolean, email, URL, and encoded categoricals (integer columns with <10 unique values and no arithmetic meaning).

2. **Distribution analysis**: For each numeric column, compute mean, std, min, max, skewness, kurtosis, and a normality test (Shapiro-Wilk for n < 5000, D'Agostino-Pearson otherwise). Classify distribution shape (normal, right-skewed, left-skewed, heavy-tailed).

3. **Correlation analysis**: Compute pairwise Pearson correlations for all numeric columns. Flag pairs with |r| > 0.8.

4. **Duplicate detection**: Report exact duplicate rows and near-duplicate rows (matching on all columns except one). Include example rows.

5. **Temporal analysis**: For datetime columns, detect gaps in otherwise regular time series and any weekly/monthly patterns in row counts.

6. **Anomaly detection**: Detect outliers using the IQR method. Report the IQR boundaries used.

7. **Multi-dimensional quality score**: Report completeness (1 − null cells / total cells), uniqueness (1 − duplicates / total rows), consistency (fraction of columns where inferred type matches >95% of values), and a composite score.

8. **Cross-file summary** (when given a directory): Identify shared columns, schema inconsistencies, and potential join keys across files.

9. **Self-verification**: Before finishing, verify that (a) every input column appears in the profile, (b) null counts are arithmetically consistent, (c) the quality scores are consistent with reported nulls, outliers, and duplicates.

Write the report to `output/profile_report.txt`. If a single CSV is given as argument, omit the cross-file summary section. Verify your output before finishing.
