# PRD: Revising Experiment Cases to Realistic Functional Requirements

## Motivation

The IFRS consolidation case (Track 5) was revised to scope its prospective analysis to
**functional requirements only** — the domain logic, output artifacts, and
human-in-the-loop controls that constitute the domain-specific core — while
deliberately excluding infrastructure concerns (data connectors, pipeline
orchestration, authentication, config/deploy, provenance logging). This PRD applies
the same principle to Tracks 1–4 so that all five experiments share a consistent
methodology: requirements reflect what a domain expert would expect from a
production-grade analytical system, without conflating domain complexity with IT
infrastructure complexity.

### Guiding Principles

1. **Functional realism**: Requirements should reflect what a competent analyst or
   domain expert would actually need from the system's outputs, not what an IT
   department would need to deploy it.
2. **Exclude infrastructure**: No system integration, cybersecurity, authentication,
   CI/CD, monitoring dashboards, deployment pipelines, or scheduled execution.
3. **Exclude persistence**: No database storage, model registries, or result
   archiving. The system reads files and writes output files.
4. **Include domain depth**: Add the analytical methods, validation checks, edge-case
   handling, and domain-specific output artifacts that a production analyst would
   require but that the current experiments omit.
5. **Include self-verification**: Every system must verify its own output against
   stated criteria before reporting results.
6. **Keep data format unchanged**: Input remains structured files (CSV/Excel). No live
   API connectors.

---

## Track 1: CSV Data Profiler (Tiny)

### Current State

The experiment produces a column-level profile with type inference, null detection,
IQR outlier detection, and a data quality score. It handles one CSV file and produces
one report. **322 LOC, α_in = 1.0.**

### What a Production Analyst Would Additionally Expect

The current system is a minimal profiler. A data analyst receiving an unfamiliar
dataset would need deeper diagnostics before trusting it for downstream analysis.

### Revised Functional Requirements

**R1.1 — Multi-file profiling.** Accept a directory of CSV files (not just one).
Produce a per-file profile plus a cross-file summary identifying shared columns,
schema inconsistencies, and potential join keys.

**R1.2 — Richer type inference.** Detect additional types beyond the current five:
- Email addresses, phone numbers, URLs (pattern-based)
- Currency amounts (detect currency symbols/formatting)
- Encoded categoricals (e.g., 1/2/3 that represent labels, not quantities —
  heuristic: integer column with <10 unique values and no arithmetic meaning)

**R1.3 — Correlation analysis.** For numeric columns, compute pairwise Pearson
correlations. Flag highly correlated pairs (|r| > 0.8) as potential redundancy.

**R1.4 — Distribution characterisation.** For each numeric column, report skewness,
kurtosis, and a normality test (Shapiro-Wilk for n < 5000, D'Agostino-Pearson
otherwise). Classify distribution shape (normal, right-skewed, left-skewed,
heavy-tailed, uniform).

**R1.5 — Duplicate detection.** Identify exact duplicate rows and near-duplicate rows
(matching on all columns except one). Report counts and example rows.

**R1.6 — Temporal analysis.** For datetime columns, detect gaps (missing dates in
otherwise regular time series), seasonality (weekly/monthly patterns in row counts),
and date range coverage.

**R1.7 — Data quality scoring (extended).** The current score counts rows free of
nulls and outliers. Extend to a multi-dimensional score:
- Completeness: 1 − (null cells / total cells)
- Uniqueness: 1 − (duplicate rows / total rows)
- Consistency: fraction of columns where inferred type matches >95% of values
- Timeliness: for datetime columns, fraction of data within the expected recency
  window (parameterised)

Report each dimension separately and a composite score.

**R1.8 — Self-verification.** Verify that: (a) every column in the input appears in
the profile, (b) null counts sum correctly, (c) the quality score is arithmetically
consistent with reported nulls, outliers, and duplicates.

### Estimated Scope

- **Tasks**: 6 easy (file I/O, type inference, null detection, outlier detection,
  report formatting, self-verification) + 3 medium (correlation analysis, distribution
  characterisation, duplicate/near-duplicate detection) + 0 hard = **9 tasks**
- **LOC**: ~1.2K
- **Modules**: ~4

---

## Track 2: Customer Churn Analysis (Small)

### Current State

The experiment trains three classifiers, computes AUC/precision/recall/F1, extracts
feature importances, and produces segment-level churn rates. It handles one dataset
and produces one report. **236 LOC, α_in = 1.0.**

### What a Production Analyst Would Additionally Expect

A marketing analytics team receiving this report would ask: How confident are we in
these numbers? Which customers should we target? What would happen if we intervened?
The current system provides descriptive analytics but no prescriptive guidance.

### Revised Functional Requirements

**R2.1 — Proper model validation.** Use stratified k-fold cross-validation (k=5) for
all model comparisons. Report mean ± standard deviation for each metric. The current
single train/test split is insufficient for reliable model comparison.

**R2.2 — Hyperparameter tuning.** For the best-performing model, perform grid or
randomised search over a documented hyperparameter space. Report the tuned parameters
and the performance improvement over defaults.

**R2.3 — Calibration analysis.** Produce a reliability diagram (calibration curve) for
the best model. Report the Brier score and expected calibration error (ECE). A
well-calibrated model is essential for setting intervention thresholds.

**R2.4 — SHAP-based feature explanation.** Replace raw feature importance with SHAP
values. Produce:
- Global feature importance (mean |SHAP|)
- Directional effects (positive SHAP = increases churn probability)
- Top 3 interaction effects (SHAP interaction values)

**R2.5 — Customer-level churn scoring.** Produce a scored customer list
(`output/churn_scores.csv`) with columns: customer_id, churn_probability,
risk_tier (High/Medium/Low based on documented thresholds), top_3_drivers
(SHAP-based explanation per customer).

**R2.6 — Retention ROI analysis.** Given configurable assumptions (average revenue per
customer, retention intervention cost, intervention success rate), compute:
- Expected revenue at risk (sum of churn_probability × annual_revenue per customer)
- Expected ROI of a retention campaign targeting High-risk customers
- Break-even intervention cost

**R2.7 — Segment-level action recommendations.** For each segment (contract type,
tenure bucket, internet service), produce a specific, quantified recommendation:
e.g., "Month-to-month fiber optic customers (n=1,234, 48.3% churn rate) represent
$X in at-risk revenue. Offering a 12-month contract discount of Y% would break even
at Z% conversion."

**R2.8 — Statistical rigour.** Report confidence intervals (95%) for all churn rates.
For segment comparisons, report chi-squared test p-values. Flag segments where sample
size is too small for reliable inference (n < 30).

**R2.9 — Self-verification.** Verify that: (a) all customers appear exactly once in
the scored output, (b) churn probabilities sum to approximately the known churn count,
(c) segment churn rates are consistent with the overall rate (weighted average check),
(d) cross-validation folds are disjoint and complete.

### Estimated Scope

- **Tasks**: 4 easy (data loading, basic EDA, report formatting, self-verification) +
  5 medium (cross-validation pipeline, hyperparameter tuning, calibration analysis,
  segment statistics with CI, retention ROI model) + 2 hard (SHAP explanation with
  interaction effects, customer-level scoring with per-customer explanations) =
  **11 tasks**
- **LOC**: ~2.5K
- **Modules**: ~6

---

## Track 3: Customer Lifetime Value Analysis (Medium)

### Current State

The experiment cleans transaction data, computes RFM metrics, assigns customers to
five segments, estimates CLV, and produces geographic analysis. It handles one dataset
and produces one report. **205 LOC, α_in = 0.923** (single failure: customer count
discrepancy from ambiguous guest-transaction handling).

### What a Production Analyst Would Additionally Expect

A head of CRM receiving this report would ask: How reliable are these CLV estimates?
What drives the differences between segments? How should we allocate marketing budget
across segments? The current system provides segmentation but no forward-looking value
estimation or actionable budget guidance.

### Revised Functional Requirements

**R3.1 — Explicit data quality rules.** Document and apply deterministic rules for
every data quality decision:
- Guest transactions (blank Customer ID): exclude, with count reported
- Cancellations: match to original invoice where possible; report unmatched
  cancellations separately
- Negative quantities and zero/negative prices: exclude, with count reported
- Minimum transaction threshold: customers with only 1 transaction are flagged but
  retained (CLV unreliable for single-purchase customers — note this in output)

**R3.2 — Probabilistic CLV model.** Implement a BG/NBD (Beta-Geometric/Negative
Binomial Distribution) model for purchase frequency and a Gamma-Gamma model for
monetary value. Report:
- Expected number of purchases in next 12 months per customer
- Expected average transaction value
- CLV = E[purchases] × E[transaction value] × margin (configurable)
- Model fit statistics (log-likelihood, AIC/BIC)

This replaces the current ad-hoc CLV estimation with an industry-standard
probabilistic approach.

**R3.3 — Cohort analysis.** Group customers by acquisition month (first purchase
month). For each cohort, compute:
- Retention rate at months 1, 3, 6, 12
- Revenue per customer over time
- Cohort-level CLV comparison

Present as a cohort retention matrix.

**R3.4 — RFM segmentation with documented thresholds.** Replace implicit segmentation
with explicit, documented rules:
- Define segment boundaries as RFM percentile thresholds (e.g., Champions:
  R ≥ 80th, F ≥ 80th, M ≥ 80th)
- Report the actual values corresponding to each percentile boundary
- Produce a segment migration matrix if the data spans sufficient time (which
  segment did customers move to/from between Year 1 and Year 2?)

**R3.5 — Revenue concentration analysis.** Compute:
- Pareto ratio: what percentage of customers generate 80% of revenue?
- Gini coefficient of customer revenue distribution
- Revenue decile table (top 10%, next 10%, etc.)

**R3.6 — Product affinity analysis.** For the top 5 customer segments, identify:
- Top 10 most frequently purchased products
- Product co-occurrence matrix (products frequently bought together)
- Average basket size and composition by segment

**R3.7 — Budget allocation recommendation.** Based on segment CLV and size, recommend
marketing budget allocation across segments using a simple optimisation:
- Input: total budget (configurable), per-segment response rate assumptions
- Output: optimal allocation maximising expected incremental CLV
- Sensitivity: how does the allocation change if response rates vary ±20%?

**R3.8 — Self-verification.** Verify that: (a) total revenue across segments equals
total cleaned revenue, (b) customer counts across segments sum to total unique
customers, (c) CLV estimates are non-negative, (d) cohort retention rates are
monotonically non-increasing, (e) BG/NBD model convergence is achieved.

### Estimated Scope

- **Tasks**: 5 easy (data loading, cleaning with documented rules, report formatting,
  geographic aggregation, self-verification) + 6 medium (RFM computation with
  documented thresholds, cohort analysis, revenue concentration, product affinity,
  segment migration matrix, budget allocation model) + 3 hard (BG/NBD + Gamma-Gamma
  CLV model with fit statistics, SHAP or sensitivity analysis on CLV drivers,
  end-to-end validation with cross-checks) = **14 tasks**
- **LOC**: ~3.5K
- **Modules**: ~8

---

## Track 4: Credit Analysis Memorandum (Large)

### Current State

The experiment computes financial ratios, EBITDA, peer benchmarking, and produces a
credit memorandum with risk classification and recommendation. It handles one subject
company with four peers across three fiscal years. **522 LOC, α_in = 1.0.**

### What a Production Analyst Would Additionally Expect

A credit committee reviewing this memo would ask: What happens under stress? How does
this compare to our historical portfolio? Are the covenant thresholds appropriate? Is
the EBITDA calculation consistent with our credit policy? The current system provides a
snapshot analysis but no forward-looking stress testing, policy-based adjustments, or
portfolio context.

### Revised Functional Requirements

**R4.1 — Policy-based EBITDA adjustments.** Define and apply a documented adjustment
policy:
- Operating leases: add back lease expense to EBITDA (post-ASC 842 adjustment)
- Non-recurring charges: identify and add back restructuring charges,
  impairments, and other one-time items (if detectable from line items)
- Stock-based compensation: document whether included or excluded
- Report both GAAP EBITDA and Adjusted EBITDA with a reconciliation table

**R4.2 — Covenant framework.** Define a standard covenant package for a senior secured
revolver and test the subject company against it:
- Maximum Debt/EBITDA: 3.0×
- Minimum Interest Coverage: 3.0×
- Minimum Current Ratio: 1.2×
- Minimum Tangible Net Worth: $X (derived from FY2023 equity × 0.75)
- Maximum Annual CapEx: $X (derived from 3-year average × 1.25)

For each covenant, report: current value, threshold, headroom (%), and whether the
company passes. Produce a covenant compliance summary table.

**R4.3 — Stress testing.** Apply three scenarios to the subject company's FY2023
financials:
- **Base case**: FY2023 actuals
- **Downside**: Revenue −15%, COGS margin +200bp, interest rate +200bp
- **Severe**: Revenue −30%, COGS margin +400bp, interest rate +400bp

For each scenario, recompute all credit metrics and covenant compliance. Identify
which covenants would be breached under each scenario.

**R4.4 — DuPont decomposition.** Decompose ROE into its three components (profit
margin × asset turnover × equity multiplier) for the subject company and all peers
across all three years. Identify which component drives performance differences
between DDS and the peer median.

**R4.5 — Cash flow quality analysis.** Compute:
- Accruals ratio: (Net Income − CFO) / Total Assets — flag if > 0.10
- CFO/Net Income ratio — flag if persistently < 0.8 (earnings quality concern)
- CapEx coverage: CFO / CapEx — assess reinvestment capacity
- Free cash flow yield: FCF / Enterprise Value (if market data available) or
  FCF / Total Assets as proxy

Produce a cash flow quality scorecard per company.

**R4.6 — Trend analysis with statistical support.** For key metrics (revenue, EBITDA
margin, Debt/EBITDA), fit a simple linear trend over the 3-year window. Report:
- Slope (annual rate of change)
- Direction (improving/deteriorating/stable, with quantified thresholds)
- Whether the trend is statistically meaningful given only 3 data points (caveat)

**R4.7 — Peer ranking methodology.** Replace implicit ranking with a documented
composite scoring method:
- Define weights for each metric (e.g., Debt/EBITDA 30%, Interest Coverage 20%,
  Current Ratio 15%, EBITDA Margin 15%, FCF/Debt 20%)
- Normalise each metric to a 1–5 scale across the peer group
- Compute weighted composite score per company
- Report the ranking with the composite scores and individual metric scores

**R4.8 — Risk classification framework.** Replace implicit judgment with a documented
decision framework:
- LOW: Debt/EBITDA < 2.0× AND Interest Coverage > 5.0× AND positive FCF trend
- MODERATE: Debt/EBITDA 2.0–4.0× OR Interest Coverage 3.0–5.0×
- ELEVATED: Debt/EBITDA > 4.0× OR Interest Coverage < 3.0× OR negative FCF trend
- HIGH: Debt/EBITDA > 6.0× AND Interest Coverage < 2.0×

Apply the framework to the subject company. If the quantitative classification
conflicts with qualitative factors (e.g., ASC 842 distortion), document the override
and rationale.

**R4.9 — Recommendation with conditions.** If the recommendation is APPROVE WITH
CONDITIONS, specify the conditions:
- Required covenants (from R4.2) and testing frequency
- Financial reporting requirements (quarterly vs. annual)
- Pricing grid tied to Debt/EBITDA levels
- Any required collateral or guarantees

**R4.10 — Self-verification.** Verify that: (a) all ratios are arithmetically
consistent with the underlying financials, (b) EBITDA reconciliation balances, (c)
peer median is correctly computed, (d) covenant compliance is consistent with reported
metrics, (e) stress test scenarios produce internally consistent financials (e.g.,
lower revenue flows through to lower net income and CFO), (f) risk classification is
consistent with the documented framework.

### Estimated Scope

- **Tasks**: 5 easy (data loading, ratio calculation, report formatting, peer table
  generation, self-verification) + 8 medium (EBITDA adjustment policy, covenant
  framework, DuPont decomposition, cash flow quality scorecard, trend analysis, peer
  composite scoring, risk classification framework, recommendation with conditions) +
  3 hard (stress testing with scenario-dependent recomputation, end-to-end validation
  across scenarios, cross-metric consistency verification) = **16 tasks**
- **LOC**: ~4.5K
- **Modules**: ~9

---

## Summary: Revised Tier Estimates

| Dimension | Tiny (CSV) | Small (Churn) | Medium (CLV) | Large (Credit) | XL (IFRS) |
|-----------|-----------|---------------|--------------|----------------|-----------|
| Easy tasks | 6 | 4 | 5 | 5 | 6 |
| Medium tasks | 3 | 5 | 6 | 8 | 10 |
| Hard tasks | 0 | 2 | 3 | 3 | 20 |
| **Total tasks** | **9** | **11** | **14** | **16** | **36** |
| Est. LOC | ~1.2K | ~2.5K | ~3.5K | ~4.5K | ~8K |
| Modules | ~4 | ~6 | ~8 | ~9 | ~10 |

### Cost Model (same formula as Table 4)

| Component | Tiny | Small | Medium | Large | XL (IFRS) |
|-----------|------|-------|--------|-------|-----------|
| Easy cost (tasks × $3.50 / 0.775) | $27 | $18 | $23 | $23 | $27 |
| Medium cost (tasks × $3.50 / 0.45) | $23 | $39 | $47 | $62 | $78 |
| Hard cost (tasks × $3.50 / 0.20) | — | $35 | $53 | $53 | $350 |
| Component subtotal | $50 | $92 | $123 | $138 | $455 |
| Integration (rounds × $/round) | 1 × $4 | 2 × $7 | 3 × $8 | 3 × $10 | 4 × $8 |
| Integration cost | $4 | $14 | $24 | $30 | $32 |
| **Total synthesis cost** | **~$54** | **~$106** | **~$147** | **~$168** | **~$490** |
| Implied tokens (@ $8.52/M) | ~6.3M | ~12.4M | ~17.3M | ~19.7M | ~58M |

### Annual Generate vs. Buy

| Dimension | Tiny | Small | Medium | Large | XL (IFRS) |
|-----------|------|-------|--------|-------|-----------|
| Synthesis frequency | Daily | Bi-weekly | Monthly | Monthly | Quarterly |
| Annual Generate cost | ~$14K | ~$2,756 | ~$1,764 | ~$2,016 | ~$1,960 |
| Annual Buy cost | $300 | $125K | $25K | $25K | $1.2M |
| Gen/Buy ratio | ~47:1 | 1:45 | 1:14 | 1:12 | 1:612 |

---

## What This PRD Deliberately Excludes

The following are **out of scope** for all five tracks. They represent real production
requirements but are infrastructure concerns whose synthesis difficulty is well
characterised by existing software engineering benchmarks and would obscure the
domain-specific synthesis challenge:

- **System integration**: API connectors, database adapters, message queues, ETL
  pipelines
- **Cybersecurity**: Authentication, authorisation, encryption at rest/in transit,
  secrets management
- **Infrastructure**: CI/CD pipelines, containerisation, cloud deployment, auto-scaling
- **Observability**: Logging frameworks, monitoring dashboards, alerting, distributed
  tracing
- **Data persistence**: Database storage, model registries, result archiving, backup
- **Scheduling**: Cron jobs, workflow orchestrators, retry logic, dead-letter queues
- **Configuration management**: Environment-specific config, feature flags, A/B testing
  infrastructure
- **Provenance**: Audit trails, data lineage tracking, compliance logging

---

## Implementation Notes

1. **Each track's PROMPT.md should be updated** to reflect the revised requirements
   before re-running experiments. The PROMPT.md provides the target artifact
   specification — it should include example output for every new output artifact.

2. **Evaluation criteria must be updated** to cover the new requirements. Each new
   requirement (R1.1–R4.10) implies at least one structural check and, where
   applicable, a computational check with tolerance.

3. **Ground truth data must be prepared** for new computational checks (e.g., BG/NBD
   model parameters, stress test outputs, covenant compliance results).

4. **The experiments should be run independently** — each track is a separate synthesis
   task. The revised requirements are designed so that each track can be re-run without
   dependencies on the others.

5. **Table 4 in the paper should be updated** to reflect the revised task
   decomposition, LOC estimates, and cost model for all tiers.
