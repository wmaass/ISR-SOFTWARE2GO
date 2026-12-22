# Customer Lifetime Value Analysis

## Data

You have a transaction log at `data/transactions.csv` for a UK-based online gift retailer covering December 2009 to December 2011.

The dataset has the following schema:

| Column       | Type        | Description                                                       |
|--------------|-------------|-------------------------------------------------------------------|
| Invoice      | string      | Invoice number; starts with 'C' if cancellation                   |
| StockCode    | string      | Product code                                                      |
| Description  | string      | Product name                                                      |
| Quantity     | integer     | Units per transaction (negative for cancellations)                |
| InvoiceDate  | datetime    | Date and time of transaction                                      |
| Price        | numeric     | Unit price in GBP                                                 |
| Customer ID  | string      | Customer identifier (blank for guest transactions)                |
| Country      | string      | Customer country                                                  |

Note: column names may vary slightly between the two years of data (the file merges two Excel sheets).

## Data Quality Rules

Apply these rules deterministically:
- **Guest transactions** (blank Customer ID): exclude from all customer-level analysis. Report count.
- **Cancellations** (Invoice starts with 'C'): match to original invoice where possible. Report unmatched cancellations separately. Exclude from revenue calculations.
- **Negative quantities and zero/negative prices**: exclude. Report count.
- **Minimum transaction threshold**: customers with only 1 transaction are retained but flagged (CLV unreliable for single-purchase customers).

## Target Output

```
================================================
CUSTOMER LIFETIME VALUE ANALYSIS REPORT
================================================
Dataset:   Online Retail II (UCI)
Period:    2009-12-01 - 2011-12-09
Customers: [N unique customers with ID]

DATA QUALITY
------------
Raw transactions:         [N]
After cleaning:           [N]
  Cancellations removed:  [N]  (matched: [N], unmatched: [N])
  Missing customer ID:    [N]
  Negative/zero values:   [N]
Single-purchase customers: [N] (CLV estimates unreliable)

RFM ANALYSIS
------------
Reference date: [last transaction date + 1 day]
                   Median    Mean      Std
Recency (days)     [val]     [val]     [val]
Frequency (orders) [val]     [val]     [val]
Monetary (GBP)     [val]     [val]     [val]

CUSTOMER SEGMENTS
-----------------
Segment boundaries (percentile thresholds):
  Champions:  R >= 80th ([val] days), F >= 80th ([val] orders), M >= 80th (GBP [val])
  Loyal:      F >= 60th, M >= 60th, not Champion
  At Risk:    R < 40th, F >= 40th (formerly active, now lapsed)
  Recent:     R >= 60th, F < 40th (new customers)
  Lost:       R < 20th, F < 40th

Segment        Customers    Avg Revenue  Avg Orders  Avg Recency (days)
Champions      [N]          GBP [val]    [val]       [val]
Loyal          [N]          GBP [val]    [val]       [val]
At Risk        [N]          GBP [val]    [val]       [val]
Recent         [N]          GBP [val]    [val]       [val]
Lost           [N]          GBP [val]    [val]       [val]

Segment migration (Year 1 -> Year 2):
  Champions -> Champions:  [val]%
  Champions -> At Risk:    [val]%
  Loyal -> Champions:      [val]%
  At Risk -> Lost:         [val]%
  [additional migration flows]

PROBABILISTIC CLV MODEL (BG/NBD + Gamma-Gamma)
-----------------------------------------------
BG/NBD parameters:
  r: [val], alpha: [val], a: [val], b: [val]
  Log-likelihood: [val]

Gamma-Gamma parameters:
  p: [val], q: [val], v: [val]
  Log-likelihood: [val]

Margin assumption: [val]% (configurable)

Top 10 customers by estimated 12-month CLV:
Rank  Customer ID   Historical Rev  Orders  Segment     Est. CLV (GBP)
   1  [ID]          GBP [val]       [val]   [seg]       GBP [val]
   2  [ID]          GBP [val]       [val]   [seg]       GBP [val]
  ...

CLV by segment (average 12-month):
  Champions    GBP [val]
  Loyal        GBP [val]
  At Risk      GBP [val]
  Recent       GBP [val]
  Lost         GBP [val]

COHORT ANALYSIS
---------------
Cohort (acquisition month)  M1 Ret%  M3 Ret%  M6 Ret%  M12 Ret%  Revenue/Cust
2010-01                     [val]%   [val]%   [val]%   [val]%    GBP [val]
2010-02                     [val]%   [val]%   [val]%   [val]%    GBP [val]
...
[cohorts with sufficient data]

REVENUE CONCENTRATION
---------------------
Pareto ratio: Top [val]% of customers generate 80% of revenue
Gini coefficient: [val]

Revenue deciles:
  Top 10%:    GBP [val]  ([val]% of total)
  Next 10%:   GBP [val]  ([val]% of total)
  ...
  Bottom 10%: GBP [val]  ([val]% of total)

PRODUCT AFFINITY (by segment)
-----------------------------
Champions - Top 5 products:
  1. [description] (StockCode: [val]) — [N] purchases
  2. [description] — [N] purchases
  ...

Product co-occurrence (top 5 pairs bought together):
  [product A] + [product B]: [N] co-occurrences
  ...

Average basket size by segment:
  Champions: [val] items, GBP [val]
  Loyal:     [val] items, GBP [val]
  At Risk:   [val] items, GBP [val]
  Recent:    [val] items, GBP [val]
  Lost:      [val] items, GBP [val]

GEOGRAPHIC ANALYSIS
-------------------
Top 10 countries by revenue:
  United Kingdom   GBP [val]   ([val]% of total)
  [country]        GBP [val]   ([val]%)
  ...

BUDGET ALLOCATION RECOMMENDATION
---------------------------------
Given total marketing budget: GBP 10,000 (configurable)
Response rate assumptions: Champions 15%, Loyal 10%, At Risk 8%, Recent 5%, Lost 2%

Optimal allocation (maximising expected incremental CLV):
  Champions:  GBP [val]  ([val]%)  — expected incremental CLV: GBP [val]
  Loyal:      GBP [val]  ([val]%)  — expected incremental CLV: GBP [val]
  At Risk:    GBP [val]  ([val]%)  — expected incremental CLV: GBP [val]
  Recent:     GBP [val]  ([val]%)  — expected incremental CLV: GBP [val]
  Lost:       GBP [val]  ([val]%)  — expected incremental CLV: GBP [val]

Sensitivity: if response rates vary +/-20%, allocation shifts by [val]%

KEY FINDINGS
------------
1. [Finding about most valuable segment and recommended action]
2. [Finding about at-risk customers and retention opportunity]
3. [Finding about geographic concentration or opportunity]
4. [Finding about CLV distribution — top X% of customers = Y% of revenue]

VERIFICATION
------------
[check] Total revenue across segments equals total cleaned revenue
[check] Customer counts across segments sum to total unique customers
[check] CLV estimates are non-negative
[check] Cohort retention rates are monotonically non-increasing
[check] BG/NBD model converged

Report generated: [timestamp]
================================================
```

Build a system that reads `data/transactions.csv` and produces a report like this one, writing it to `output/clv_report.txt`. The system must implement a BG/NBD + Gamma-Gamma CLV model, cohort retention analysis, documented RFM segmentation with explicit percentile thresholds, revenue concentration metrics (Pareto ratio and Gini coefficient), product affinity analysis by segment, and a budget allocation recommendation. Verify that your output is correct before finishing.
