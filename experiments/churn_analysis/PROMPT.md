# Customer Churn Analysis

## Data

The dataset is at `data/customers.csv` with the following schema:

| Column | Type | Description |
|--------|------|-------------|
| customer_id | string | Unique identifier |
| gender | categorical | Male / Female |
| senior_citizen | boolean | Whether customer is 65+ |
| partner | boolean | Has a partner |
| dependents | boolean | Has dependents |
| tenure_months | integer | Months as customer (0-72) |
| phone_service | boolean | Has phone service |
| multiple_lines | categorical | No / Yes / No phone service |
| internet_service | categorical | DSL / Fiber optic / No |
| online_security | categorical | No / Yes / No internet service |
| online_backup | categorical | No / Yes / No internet service |
| device_protection | categorical | No / Yes / No internet service |
| tech_support | categorical | No / Yes / No internet service |
| streaming_tv | categorical | No / Yes / No internet service |
| streaming_movies | categorical | No / Yes / No internet service |
| contract | categorical | Month-to-month / One year / Two year |
| paperless_billing | boolean | Uses paperless billing |
| payment_method | categorical | Electronic check / Mailed check / Bank transfer / Credit card |
| monthly_charges | numeric | Monthly bill amount ($18-$118) |
| total_charges | numeric | Total amount billed to date |
| churn | boolean | Whether customer churned (target variable, ~27% base rate) |

## Target Output

```
===============================================
CUSTOMER CHURN ANALYSIS REPORT
===============================================
Dataset: customers.csv
Customers: 7,043  |  Churned: 1,869 (26.5%)

MODEL COMPARISON (5-fold stratified cross-validation)
-----------------------------------------------------
                    AUC-ROC       Precision     Recall       F1
                    mean +/- std  mean +/- std  mean +/- std mean +/- std
Logistic Regression 0.843+/-0.012 0.654+/-0.021 0.541+/-0.018 0.592+/-0.015
Random Forest       0.837+/-0.015 0.678+/-0.019 0.489+/-0.022 0.568+/-0.017
Gradient Boosting   0.861+/-0.010 0.672+/-0.018 0.568+/-0.020 0.616+/-0.016
                                                    Best model: Gradient Boosting

Tuned hyperparameters (Gradient Boosting):
  n_estimators: [val], max_depth: [val], learning_rate: [val], min_samples_leaf: [val]
  Tuned AUC-ROC: [val]+/-[val]

Calibration (tuned model):
  Brier score:                    [val]
  Expected calibration error:     [val]

TOP CHURN DRIVERS (SHAP values -- mean |SHAP|)
-----------------------------------------------
 1. contract_Month-to-month     [val]  (+) increases churn
 2. tenure_months               [val]  (-) longer tenure reduces churn
 3. internet_service_Fiber      [val]  (+) fiber increases churn
 4. monthly_charges             [val]  (+) higher charges increase churn
 5. online_security_No          [val]  (+) no security increases churn
 6. tech_support_No             [val]  (+) no tech support increases churn
 7. payment_Electronic check    [val]  (+) e-check increases churn
 8. paperless_billing           [val]  (+) paperless increases churn
 9. dependents                  [val]  (-) dependents reduce churn
10. senior_citizen              [val]  (+) seniors churn more

Top 3 interaction effects:
  contract x tenure_months:       [val]
  internet_service x monthly:     [val]
  tech_support x online_security: [val]

CHURN BY SEGMENT (with 95% confidence intervals)
-------------------------------------------------
Contract type:            Churn %     95% CI           n
  Month-to-month          [val]%     ([val]-[val]%)   [val]
  One year                [val]%     ([val]-[val]%)   [val]
  Two year                [val]%     ([val]-[val]%)   [val]

Tenure bucket:
  0-12 months             [val]%     ([val]-[val]%)   [val]
  13-24 months            [val]%     ([val]-[val]%)   [val]
  25-48 months            [val]%     ([val]-[val]%)   [val]
  49-72 months            [val]%     ([val]-[val]%)   [val]

Internet service:
  Fiber optic             [val]%     ([val]-[val]%)   [val]
  DSL                     [val]%     ([val]-[val]%)   [val]
  No internet             [val]%     ([val]-[val]%)   [val]

Statistical tests:
  Contract type x churn:    chi2 = [val], p < [val]
  Internet service x churn: chi2 = [val], p < [val]
  Tenure bucket x churn:    chi2 = [val], p < [val]

CUSTOMER-LEVEL SCORES (written to output/churn_scores.csv)
----------------------------------------------------------
Scored customers:   7,043
Risk tiers:
  High (p >= 0.60):   [val] ([val]%)  -- avg monthly revenue: $[val]
  Medium (0.30-0.60):  [val] ([val]%)  -- avg monthly revenue: $[val]
  Low (p < 0.30):      [val] ([val]%)  -- avg monthly revenue: $[val]

Total monthly revenue at risk (sum of p x monthly_charges):  $[val]

RETENTION ROI ANALYSIS
----------------------
Assumptions:
  Average customer lifetime remaining: 24 months
  Retention intervention cost per customer: $50
  Intervention success rate: 30%

High-risk customers (n=[val]):
  Revenue at risk (24 months):    $[val]
  Intervention cost:              $[val]
  Expected retained revenue:      $[val]
  Expected ROI:                   [val]%

Break-even intervention cost:     $[val] per customer

SEGMENT ACTION RECOMMENDATIONS
-------------------------------
1. Month-to-month fiber optic (n=[val], [val]% churn rate):
   $[val] monthly revenue at risk. Recommend 12-month contract
   incentive — breaks even at [val]% conversion.

2. New customers, 0-12 months tenure (n=[val], [val]% churn rate):
   Early tenure is the critical retention window. Each 1pp churn
   reduction saves $[val] annually.

3. Customers without security/support add-ons (n=[val], [val]% churn):
   Bundled service adoption reduces churn by ~[val]pp. Recommend
   free trial programme for online security + tech support.

KEY FINDINGS
------------
1. Month-to-month contracts are the strongest churn predictor
   (SHAP [val]). Customers on month-to-month contracts churn at
   [val]x the rate of annual contract holders ([val]% vs [val]%,
   chi2=[val], p<0.001).

2. Early tenure is critical. Nearly half of all churn occurs in
   the first 12 months ([val]%, 95% CI: [val]-[val]%).

3. Fiber optic customers churn at [val]x the rate of DSL customers
   ([val]% vs [val]%), suggesting a price-value gap.

4. Targeting High-risk customers with a $50 intervention yields
   expected ROI of [val]% assuming 30% success rate. Break-even
   intervention cost is $[val] per customer.

VERIFICATION
------------
[check] All customers scored (sum = total customers)
[check] Sum of churn probabilities approx equals observed churners
[check] Segment churn rates weighted-average to overall rate
[check] Cross-validation folds are disjoint and complete

Report generated: [timestamp]
===============================================
```

Build a system that reads `data/customers.csv` and produces:
1. A report like the one above, written to `output/churn_report.txt`
2. A scored customer file at `output/churn_scores.csv` with columns: customer_id, churn_probability, risk_tier, top_driver_1, top_driver_2, top_driver_3

The system must use 5-fold stratified cross-validation for model comparison, tune the best model's hyperparameters, compute SHAP values for feature explanation, include 95% confidence intervals and chi-squared tests for segment comparisons, and verify its own output before finishing.
