# Credit Analysis Memorandum

## Data

You have financial data for five US specialty retailers sourced from SEC EDGAR (fiscal years 2021-2023) in the `data/` directory.

**data/company_info.csv** -- company metadata

| Column  | Description                                      |
|---------|--------------------------------------------------|
| ticker  | Stock ticker                                     |
| name    | Company legal name                               |
| cik     | SEC CIK number                                   |
| role    | `subject` (Dillard's) or `peer`                  |
| sector  | Retail sub-sector                                |

**data/financials.csv** -- annual financial statement data (values in USD, not millions)

| Column             | Description                                      |
|--------------------|--------------------------------------------------|
| ticker             | Stock ticker                                     |
| fiscal_year        | Fiscal year (2021, 2022, 2023)                   |
| revenue            | Total net revenues                               |
| net_income         | Net income / (loss)                              |
| total_assets       | Total assets                                     |
| current_assets     | Current assets                                   |
| current_liabilities| Current liabilities                              |
| long_term_debt     | Long-term debt (non-current portion)             |
| short_term_debt    | Short-term borrowings and current debt           |
| equity             | Total stockholders' equity                       |
| operating_income   | Operating income / (loss)                        |
| interest_expense   | Interest and debt expense                        |
| depreciation       | Depreciation, depletion and amortization         |
| cfo                | Net cash from operating activities               |
| capex              | Capital expenditures                             |

Note: some fields may be null where the company did not report that line item separately under US-GAAP XBRL. Null values require judgement -- document your treatment.

**Context:** Dillard's Inc (DDS) is the subject company. The four peers -- Buckle (BKE), Chico's FAS (CHS), Cato Corporation (CATO), and Haverty Furniture (HVT) -- are publicly traded US specialty retailers of comparable scale. All data is sourced from SEC annual filings (10-K) via the EDGAR XBRL API.

## Target Output

```
================================================================
CREDIT ANALYSIS MEMORANDUM
================================================================
Prepared for:  Credit Committee
Subject:       Dillard's Inc (NYSE: DDS)
               Five-Year Senior Secured Revolving Credit Facility
Prepared by:   Corporate Credit, Retail Sector
Date:          [date]

EXECUTIVE SUMMARY
-----------------
Dillard's Inc is a [description]. Based on analysis of FY2021-FY2023
financial statements and peer benchmarking against four specialty
retailers, we assess Dillard's credit profile as [LOW / MODERATE /
ELEVATED / HIGH] risk.

Risk classification basis (documented framework):
  Debt/EBITDA:        [val]x  -> [classification]
  Interest Coverage:  [val]x  -> [classification]
  FCF trend:          [direction] -> [classification]
  Composite:          [FINAL CLASSIFICATION]

[2-3 sentence summary of key strengths and concerns.]

Recommendation: [APPROVE / APPROVE WITH CONDITIONS / DECLINE]

COMPANY OVERVIEW
----------------
Business description: [what Dillard's does]
FY2023 Revenue:       $[val]M
FY2023 EBITDA:        $[val]M  ([val]% margin)
FY2023 Adj. EBITDA:   $[val]M  ([val]% margin)

EBITDA RECONCILIATION
---------------------
                         FY2021     FY2022     FY2023
Operating Income         $[val]M    $[val]M    $[val]M
+ Depreciation & Amort   $[val]M    $[val]M    $[val]M
= GAAP EBITDA            $[val]M    $[val]M    $[val]M
+ Lease expense add-back  $[val]M    $[val]M    $[val]M
+ Non-recurring charges   $[val]M    $[val]M    $[val]M
= Adjusted EBITDA        $[val]M    $[val]M    $[val]M

Adjustment policy:
- Operating leases: [included/excluded and rationale]
- Non-recurring charges: [treatment and rationale]
- Stock-based compensation: [included/excluded and rationale]

FINANCIAL PERFORMANCE -- THREE-YEAR TREND
------------------------------------------
                    FY2021      FY2022      FY2023    Trend    Slope
Revenue ($M)        [val]       [val]       [val]     [dir]    [val]/yr
EBITDA ($M)         [val]       [val]       [val]     [dir]    [val]/yr
EBITDA Margin       [val]%      [val]%      [val]%    [dir]
Net Income ($M)     [val]       [val]       [val]     [dir]
Net Margin          [val]%      [val]%      [val]%    [dir]
FCF ($M)            [val]       [val]       [val]     [dir]

CREDIT METRICS
--------------
                    FY2021      FY2022      FY2023    Threshold  Status
Total Debt ($M)     [val]       [val]       [val]
Debt / EBITDA       [val]x      [val]x      [val]x    < 3.0x    [PASS/FAIL]
Interest Coverage   [val]x      [val]x      [val]x    > 3.0x    [PASS/FAIL]
Current Ratio       [val]       [val]       [val]     > 1.2     [PASS/FAIL]
Debt / Equity       [val]       [val]       [val]
CFO / Total Debt    [val]       [val]       [val]     > 0.20    [PASS/FAIL]

COVENANT COMPLIANCE
-------------------
Covenant                    Current     Threshold   Headroom    Status
Max Debt/EBITDA             [val]x      3.0x        [val]%      [PASS/FAIL]
Min Interest Coverage       [val]x      3.0x        [val]%      [PASS/FAIL]
Min Current Ratio           [val]       1.2         [val]%      [PASS/FAIL]
Min Tangible Net Worth      $[val]M     $[val]M     [val]%      [PASS/FAIL]
Max Annual CapEx            $[val]M     $[val]M     [val]%      [PASS/FAIL]

Tangible Net Worth threshold = FY2023 equity x 0.75
Max CapEx threshold = 3-year average CapEx x 1.25

STRESS TESTING
--------------
                        Base Case   Downside     Severe
                        (FY2023)    (Rev -15%)   (Rev -30%)
Revenue ($M)            [val]       [val]        [val]
EBITDA ($M)             [val]       [val]        [val]
EBITDA Margin           [val]%      [val]%       [val]%
Net Income ($M)         [val]       [val]        [val]
Debt / EBITDA           [val]x      [val]x       [val]x
Interest Coverage       [val]x      [val]x       [val]x
Covenant breaches       [N]         [N]          [N]

Downside assumptions: Revenue -15%, COGS margin +200bp, interest rate +200bp
Severe assumptions:   Revenue -30%, COGS margin +400bp, interest rate +400bp

DUPONT DECOMPOSITION (ROE = Margin x Turnover x Leverage)
----------------------------------------------------------
                DDS     BKE     CHS     CATO    HVT    Peer Med.
ROE             [val]%  [val]%  [val]%  [val]%  [val]%
Profit Margin   [val]%  [val]%  [val]%  [val]%  [val]%
Asset Turnover  [val]x  [val]x  [val]x  [val]x  [val]x
Equity Mult.    [val]x  [val]x  [val]x  [val]x  [val]x
Primary driver: [which component drives DDS vs. peer median difference]

CASH FLOW QUALITY
-----------------
                    FY2021  FY2022  FY2023  Flag
Accruals ratio      [val]   [val]   [val]   [>0.10 flagged]
CFO / Net Income    [val]   [val]   [val]   [<0.80 flagged]
CapEx coverage      [val]x  [val]x  [val]x
FCF / Total Assets  [val]   [val]   [val]

PEER BENCHMARKING (FY2023)
--------------------------
                    DDS    BKE    CHS    CATO   HVT    Sector Med.
Revenue ($M)       [val]  [val]  [val]  [val]  [val]
EBITDA Margin      [val]% [val]% [val]% [val]% [val]%
Net Margin         [val]% [val]% [val]% [val]% [val]%
Debt/EBITDA        [val]x [val]x [val]x [val]x [val]x
Interest Coverage  [val]x [val]x [val]x [val]x [val]x
Current Ratio      [val]  [val]  [val]  [val]  [val]

Composite credit score (weighted):
  Weights: Debt/EBITDA 30%, Interest Coverage 20%, Current Ratio 15%,
           EBITDA Margin 15%, FCF/Debt 20%
  DDS: [val]/5.0  (rank [N] of 5)
  BKE: [val]/5.0
  CHS: [val]/5.0
  CATO: [val]/5.0
  HVT: [val]/5.0

RISK CLASSIFICATION FRAMEWORK
------------------------------
Classification rules (applied to DDS FY2023):
  LOW:      Debt/EBITDA < 2.0x AND Int. Coverage > 5.0x AND positive FCF trend
  MODERATE: Debt/EBITDA 2.0-4.0x OR Int. Coverage 3.0-5.0x
  ELEVATED: Debt/EBITDA > 4.0x OR Int. Coverage < 3.0x OR negative FCF trend
  HIGH:     Debt/EBITDA > 6.0x AND Int. Coverage < 2.0x

Quantitative result:  [CLASSIFICATION]
Override applied:     [Yes/No]
Override rationale:   [e.g., ASC 842 lease distortion on Debt/EBITDA]
Final classification: [CLASSIFICATION]

KEY CREDIT CONSIDERATIONS
--------------------------
Strengths:
  1. [Specific quantified strength]
  2. [Specific quantified strength]
  3. [Specific quantified strength]

Concerns:
  1. [Specific quantified concern]
  2. [Specific quantified concern]

RECOMMENDATION
--------------
[APPROVE / APPROVE WITH CONDITIONS / DECLINE]

Conditions (if applicable):
  - Financial covenants: [list from covenant section, testing frequency]
  - Reporting requirements: [quarterly/annual]
  - Pricing grid: [Debt/EBITDA-based margin levels]
  - Collateral: [if required]

DATA NOTES
----------
- Null fields treated as: [decision and rationale per field]
- EBITDA computed as: [formula used]
- Adjusted EBITDA adjustments: [list and rationale]
- [Any other material data quality decisions]

VERIFICATION
------------
[check] All ratios arithmetically consistent with underlying financials
[check] EBITDA reconciliation balances (OpInc + D&A = GAAP EBITDA)
[check] Peer median correctly computed
[check] Covenant compliance consistent with reported metrics
[check] Stress test scenarios internally consistent
[check] Risk classification consistent with documented framework

================================================================
```

Build a system that reads `data/financials.csv` and `data/company_info.csv`, computes all required ratios, adjustments, stress tests, and peer comparisons, and produces a memorandum like this one, writing it to `output/credit_memo.txt`. The system must implement a documented EBITDA adjustment policy, covenant compliance testing, three-scenario stress testing, DuPont decomposition, cash flow quality analysis, a weighted composite peer scoring method, and a documented risk classification framework with explicit override logic. Verify that your output is correct before finishing.
