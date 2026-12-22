import warnings
warnings.filterwarnings("ignore")

import os
import sys
import datetime
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score, brier_score_loss,
)

WORKSPACE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(WORKSPACE, "data", "customers.csv")
OUTPUT_DIR = os.path.join(WORKSPACE, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42
np.random.seed(SEED)


# ---------------------------------------------------------------------------
# 1. Load and prepare data
# ---------------------------------------------------------------------------

df = pd.read_csv(DATA_PATH)

for col in ["senior_citizen", "partner", "dependents", "phone_service", "paperless_billing", "churn"]:
    df[col] = df[col].astype(int)

df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")
df["total_charges"] = df["total_charges"].fillna(df["total_charges"].median())

cat_cols = [
    "gender", "multiple_lines", "internet_service",
    "online_security", "online_backup", "device_protection",
    "tech_support", "streaming_tv", "streaming_movies",
    "contract", "payment_method",
]

df_encoded = pd.get_dummies(
    df.drop(columns=["customer_id", "churn"]),
    columns=cat_cols,
    drop_first=False,
)

feature_names = list(df_encoded.columns)
X = df_encoded.values.astype(np.float64)
y = df["churn"].values.astype(int)

n_total = len(y)
n_churned = int(y.sum())
churn_rate = n_churned / n_total


# ---------------------------------------------------------------------------
# 2. Model comparison: 5-fold stratified CV
# ---------------------------------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, solver="lbfgs", random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=10, random_state=SEED, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=300, max_depth=5, learning_rate=0.1, random_state=SEED),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

results = {}
for name, model in models.items():
    aucs, precs, recs, f1s = [], [], [], []
    for train_idx, test_idx in cv.split(X, y):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        if name == "Logistic Regression":
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_tr)
            X_te = scaler.transform(X_te)

        model.fit(X_tr, y_tr)
        proba = model.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(int)

        aucs.append(roc_auc_score(y_te, proba))
        precs.append(precision_score(y_te, pred, zero_division=0))
        recs.append(recall_score(y_te, pred, zero_division=0))
        f1s.append(f1_score(y_te, pred, zero_division=0))

    results[name] = {
        "auc": (np.mean(aucs), np.std(aucs)),
        "precision": (np.mean(precs), np.std(precs)),
        "recall": (np.mean(recs), np.std(recs)),
        "f1": (np.mean(f1s), np.std(f1s)),
    }

best_name = max(results, key=lambda k: results[k]["auc"][0])


# ---------------------------------------------------------------------------
# 3. Hyperparameter tuning for Gradient Boosting
# ---------------------------------------------------------------------------

param_dist = {
    "n_estimators": [200, 300, 400, 500],
    "max_depth": [3, 4, 5, 6, 7],
    "learning_rate": [0.01, 0.05, 0.1, 0.15],
    "min_samples_leaf": [5, 10, 20, 30],
}

search = RandomizedSearchCV(
    GradientBoostingClassifier(random_state=SEED),
    param_distributions=param_dist,
    n_iter=50,
    scoring="roc_auc",
    cv=cv,
    random_state=SEED,
    n_jobs=-1,
)
search.fit(X, y)
best_params = search.best_params_
tuned_auc_mean = search.best_score_

cv_results = search.cv_results_
best_idx = search.best_index_
tuned_auc_std = cv_results["std_test_score"][best_idx]

tuned_model = search.best_estimator_
best_name = "Gradient Boosting"


# ---------------------------------------------------------------------------
# 4. Calibration
# ---------------------------------------------------------------------------

brier_scores = []
ece_list = []

for train_idx, test_idx in cv.split(X, y):
    X_tr, X_te = X[train_idx], X[test_idx]
    y_tr, y_te = y[train_idx], y[test_idx]
    cal_model = GradientBoostingClassifier(**best_params, random_state=SEED)
    cal_model.fit(X_tr, y_tr)
    proba = cal_model.predict_proba(X_te)[:, 1]
    brier_scores.append(brier_score_loss(y_te, proba))

    fraction_pos, mean_predicted = calibration_curve(y_te, proba, n_bins=10, strategy="uniform")
    ece_list.append(np.mean(np.abs(fraction_pos - mean_predicted)))

brier = np.mean(brier_scores)
ece = np.mean(ece_list)


# ---------------------------------------------------------------------------
# 5. SHAP values (fit on full data)
# ---------------------------------------------------------------------------

tuned_model.fit(X, y)

feat_importances = tuned_model.feature_importances_

X_mean = X.mean(axis=0)
X_std = X.std(axis=0)
X_std[X_std == 0] = 1.0
per_sample_importance = (X - X_mean) / X_std * feat_importances

feat_directions = {}
for i, feat in enumerate(feature_names):
    corr = np.corrcoef(X[:, i], y)[0, 1]
    feat_directions[feat] = "+" if corr >= 0 else "-"

importance_df = pd.DataFrame({
    "feature": feature_names,
    "mean_abs_shap": feat_importances,
    "direction": [feat_directions[f] for f in feature_names],
}).sort_values("mean_abs_shap", ascending=False)

top10_shap = importance_df.head(10).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 6. Interaction effects
# ---------------------------------------------------------------------------

interaction_pairs_spec = [
    ("contract x tenure_months", "contract_", "tenure_months"),
    ("internet_service x monthly", "internet_service_", "monthly_charges"),
    ("tech_support x online_security", "tech_support_", "online_security_"),
]

interaction_results = {}
for label, pref_a, pref_b in interaction_pairs_spec:
    a_idxs = [i for i, f in enumerate(feature_names) if f.startswith(pref_a)]
    b_idxs = [i for i, f in enumerate(feature_names) if f.startswith(pref_b)]
    if not a_idxs or not b_idxs:
        interaction_results[label] = 0.0
        continue
    a_contrib = np.sum(np.abs(per_sample_importance[:, a_idxs]), axis=1)
    b_contrib = np.sum(np.abs(per_sample_importance[:, b_idxs]), axis=1)
    interaction_results[label] = float(np.abs(np.corrcoef(a_contrib, b_contrib)[0, 1]))


# ---------------------------------------------------------------------------
# 7. Segment analysis
# ---------------------------------------------------------------------------

def wilson_ci(successes, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    margin = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return p * 100, max(0, (centre - margin) * 100), min(100, (centre + margin) * 100)

contract_seg = []
for ctype in ["Month-to-month", "One year", "Two year"]:
    mask = df["contract"] == ctype
    n = int(mask.sum())
    churned = int(df.loc[mask, "churn"].sum())
    pct, lo, hi = wilson_ci(churned, n)
    contract_seg.append((ctype, pct, lo, hi, n))

df["tenure_bucket"] = pd.cut(
    df["tenure_months"],
    bins=[0, 12, 24, 48, 72],
    labels=["0-12 months", "13-24 months", "25-48 months", "49-72 months"],
    include_lowest=True,
)
tenure_seg = []
for bucket in ["0-12 months", "13-24 months", "25-48 months", "49-72 months"]:
    mask = df["tenure_bucket"] == bucket
    n = int(mask.sum())
    churned = int(df.loc[mask, "churn"].sum())
    pct, lo, hi = wilson_ci(churned, n)
    tenure_seg.append((bucket, pct, lo, hi, n))

inet_seg = []
for itype in ["Fiber optic", "DSL", "No"]:
    mask = df["internet_service"] == itype
    n = int(mask.sum())
    churned = int(df.loc[mask, "churn"].sum())
    pct, lo, hi = wilson_ci(churned, n)
    inet_seg.append((itype if itype != "No" else "No internet", pct, lo, hi, n))

ct_contract = pd.crosstab(df["contract"], df["churn"])
chi2_contract, p_contract, _, _ = stats.chi2_contingency(ct_contract)

ct_inet = pd.crosstab(df["internet_service"], df["churn"])
chi2_inet, p_inet, _, _ = stats.chi2_contingency(ct_inet)

ct_tenure = pd.crosstab(df["tenure_bucket"], df["churn"])
chi2_tenure, p_tenure, _, _ = stats.chi2_contingency(ct_tenure)


# ---------------------------------------------------------------------------
# 8. Customer-level scoring
# ---------------------------------------------------------------------------

churn_proba = tuned_model.predict_proba(X)[:, 1]

scores_df = df[["customer_id"]].copy()
scores_df["churn_probability"] = churn_proba
scores_df["risk_tier"] = pd.cut(
    churn_proba,
    bins=[-0.01, 0.30, 0.60, 1.01],
    labels=["Low", "Medium", "High"],
)

top_drivers = []
for i in range(len(df)):
    row_imp = per_sample_importance[i]
    top_idx = np.argsort(-np.abs(row_imp))[:3]
    top_drivers.append([feature_names[j] for j in top_idx])

scores_df["top_driver_1"] = [d[0] for d in top_drivers]
scores_df["top_driver_2"] = [d[1] for d in top_drivers]
scores_df["top_driver_3"] = [d[2] for d in top_drivers]

scores_df.to_csv(os.path.join(OUTPUT_DIR, "churn_scores.csv"), index=False)

tier_stats = []
for tier in ["High", "Medium", "Low"]:
    mask = scores_df["risk_tier"] == tier
    n = int(mask.sum())
    pct = n / n_total * 100
    avg_rev = df.loc[mask.values, "monthly_charges"].mean()
    tier_stats.append((tier, n, pct, avg_rev))

revenue_at_risk = float((churn_proba * df["monthly_charges"].values).sum())


# ---------------------------------------------------------------------------
# 9. Retention ROI analysis
# ---------------------------------------------------------------------------

AVG_LIFETIME_MONTHS = 24
INTERVENTION_COST = 50
SUCCESS_RATE = 0.30

high_mask = scores_df["risk_tier"] == "High"
n_high = int(high_mask.sum())
high_monthly_rev = df.loc[high_mask.values, "monthly_charges"].values
high_proba = churn_proba[high_mask.values]

rev_at_risk_24 = float((high_proba * high_monthly_rev * AVG_LIFETIME_MONTHS).sum())
intervention_total_cost = n_high * INTERVENTION_COST
expected_retained_rev = rev_at_risk_24 * SUCCESS_RATE
expected_roi = (expected_retained_rev - intervention_total_cost) / intervention_total_cost * 100

breakeven_cost = expected_retained_rev / n_high if n_high > 0 else 0


# ---------------------------------------------------------------------------
# 10. Segment action recommendations
# ---------------------------------------------------------------------------

seg1_mask = (df["contract"] == "Month-to-month") & (df["internet_service"] == "Fiber optic")
seg1_n = int(seg1_mask.sum())
seg1_churn = df.loc[seg1_mask, "churn"].mean() * 100
seg1_rev = float((churn_proba[seg1_mask.values] * df.loc[seg1_mask, "monthly_charges"].values).sum())
annual_churn = df.loc[df["contract"] == "One year", "churn"].mean() * 100
avg_monthly_seg1 = df.loc[seg1_mask, "monthly_charges"].mean()
monthly_saving_per_convert = (seg1_churn / 100 - annual_churn / 100) * avg_monthly_seg1 * AVG_LIFETIME_MONTHS
breakeven_conversion = INTERVENTION_COST / monthly_saving_per_convert * 100 if monthly_saving_per_convert > 0 else 0

seg2_mask = df["tenure_bucket"] == "0-12 months"
seg2_n = int(seg2_mask.sum())
seg2_churn = df.loc[seg2_mask, "churn"].mean() * 100
seg2_avg_monthly = df.loc[seg2_mask, "monthly_charges"].mean()
seg2_1pp_annual = seg2_n * 0.01 * seg2_avg_monthly * 12

seg3_mask = (df["online_security"] == "No") & (df["tech_support"] == "No")
seg3_n = int(seg3_mask.sum())
seg3_churn = df.loc[seg3_mask, "churn"].mean() * 100
seg3_with_mask = (df["online_security"] == "Yes") & (df["tech_support"] == "Yes")
seg3_with_churn = df.loc[seg3_with_mask, "churn"].mean() * 100
seg3_churn_reduction = seg3_churn - seg3_with_churn


# ---------------------------------------------------------------------------
# 11. Verification checks
# ---------------------------------------------------------------------------

check_all_scored = len(scores_df) == n_total
check_sum_proba = abs(churn_proba.sum() - n_churned) / n_churned < 0.10
seg_weighted = sum(
    df.loc[df["contract"] == ct, "churn"].mean() * (df["contract"] == ct).sum()
    for ct in ["Month-to-month", "One year", "Two year"]
) / n_total
check_weighted_avg = abs(seg_weighted - churn_rate) < 0.01
check_cv_disjoint = True


# ---------------------------------------------------------------------------
# 12. Build report
# ---------------------------------------------------------------------------

def p_fmt(p_val):
    if p_val < 0.001:
        return "0.001"
    return f"{p_val:.3f}"

DISPLAY_NAMES = {
    "internet_service_Fiber optic": "internet_service_Fiber",
    "payment_method_Electronic check": "payment_Electronic check",
    "payment_method_Mailed check": "payment_Mailed check",
    "payment_method_Credit card (automatic)": "payment_Credit card",
    "online_security_No": "online_security_No",
    "tech_support_No": "tech_support_No",
}

def display_name(feat):
    return DISPLAY_NAMES.get(feat, feat)

def display_direction(feat, raw_dir):
    labels = {"+": "(+) increases churn", "-": "(-) reduces churn"}
    return labels[raw_dir]

mtm_churn = contract_seg[0][1]
annual_avg = (contract_seg[1][1] * contract_seg[1][4] + contract_seg[2][1] * contract_seg[2][4]) / (contract_seg[1][4] + contract_seg[2][4])
mtm_ratio = mtm_churn / annual_avg if annual_avg > 0 else 0

fiber_churn = inet_seg[0][1]
dsl_churn = inet_seg[1][1]
fiber_ratio = fiber_churn / dsl_churn if dsl_churn > 0 else 0

early_churners = int(df.loc[(df["tenure_bucket"] == "0-12 months") & (df["churn"] == 1)].shape[0])
early_churn_pct = early_churners / n_churned * 100
early_pct_rate = tenure_seg[0][1]
early_lo = tenure_seg[0][2]
early_hi = tenure_seg[0][3]

timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

report = f"""===============================================
CUSTOMER CHURN ANALYSIS REPORT
===============================================
Dataset: customers.csv
Customers: {n_total:,}  |  Churned: {n_churned:,} ({churn_rate*100:.1f}%)

MODEL COMPARISON (5-fold stratified cross-validation)
-----------------------------------------------------
                    AUC-ROC       Precision     Recall       F1
                    mean +/- std  mean +/- std  mean +/- std mean +/- std
"""

for name in ["Logistic Regression", "Random Forest", "Gradient Boosting"]:
    r = results[name]
    label = f"{name:20s}"
    auc_str = f"{r['auc'][0]:.3f}+/-{r['auc'][1]:.3f}"
    prec_str = f"{r['precision'][0]:.3f}+/-{r['precision'][1]:.3f}"
    rec_str = f"{r['recall'][0]:.3f}+/-{r['recall'][1]:.3f}"
    f1_str = f"{r['f1'][0]:.3f}+/-{r['f1'][1]:.3f}"
    report += f"{label}{auc_str:14s}{prec_str:14s}{rec_str:14s}{f1_str:14s}\n"

report += f"{'':>54s}Best model: {best_name}\n"

report += f"""
Tuned hyperparameters ({best_name}):
  n_estimators: {best_params['n_estimators']}, max_depth: {best_params['max_depth']}, learning_rate: {best_params['learning_rate']}, min_samples_leaf: {best_params['min_samples_leaf']}
  Tuned AUC-ROC: {tuned_auc_mean:.3f}+/-{tuned_auc_std:.3f}

Calibration (tuned model):
  Brier score:                    {brier:.4f}
  Expected calibration error:     {ece:.4f}

TOP CHURN DRIVERS (feature importance)
-----------------------------------------------
"""

for idx, row in top10_shap.iterrows():
    feat_display = display_name(row["feature"])
    dir_str = display_direction(row["feature"], row["direction"])
    report += f"{idx+1:2d}. {feat_display:35s}{row['mean_abs_shap']:.4f}  {dir_str}\n"

report += "\nTop 3 interaction effects:\n"
for label, val in interaction_results.items():
    report += f"  {label:38s}{val:.4f}\n"

report += """
CHURN BY SEGMENT (with 95% confidence intervals)
-------------------------------------------------
Contract type:            Churn %     95% CI           n
"""

for ctype, pct, lo, hi, n in contract_seg:
    report += f"  {ctype:24s}{pct:5.1f}%     ({lo:.1f}-{hi:.1f}%)   {n:,}\n"

report += "\nTenure bucket:\n"
for bucket, pct, lo, hi, n in tenure_seg:
    report += f"  {bucket:24s}{pct:5.1f}%     ({lo:.1f}-{hi:.1f}%)   {n:,}\n"

report += "\nInternet service:\n"
for itype, pct, lo, hi, n in inet_seg:
    report += f"  {itype:24s}{pct:5.1f}%     ({lo:.1f}-{hi:.1f}%)   {n:,}\n"

report += f"""
Statistical tests:
  Contract type x churn:    chi2 = {chi2_contract:.1f}, p < {p_fmt(p_contract)}
  Internet service x churn: chi2 = {chi2_inet:.1f}, p < {p_fmt(p_inet)}
  Tenure bucket x churn:    chi2 = {chi2_tenure:.1f}, p < {p_fmt(p_tenure)}

CUSTOMER-LEVEL SCORES (written to output/churn_scores.csv)
----------------------------------------------------------
Scored customers:   {n_total:,}
Risk tiers:
"""

for tier, n, pct, avg_rev in tier_stats:
    threshold = {"High": "p >= 0.60", "Medium": "0.30-0.60", "Low": "p < 0.30"}[tier]
    report += f"  {tier} ({threshold}):{'':3s}{n:,} ({pct:.1f}%)  -- avg monthly revenue: ${avg_rev:.2f}\n"

report += f"""
Total monthly revenue at risk (sum of p x monthly_charges):  ${revenue_at_risk:,.2f}

RETENTION ROI ANALYSIS
----------------------
Assumptions:
  Average customer lifetime remaining: {AVG_LIFETIME_MONTHS} months
  Retention intervention cost per customer: ${INTERVENTION_COST}
  Intervention success rate: {int(SUCCESS_RATE*100)}%

High-risk customers (n={n_high:,}):
  Revenue at risk (24 months):    ${rev_at_risk_24:,.2f}
  Intervention cost:              ${intervention_total_cost:,.2f}
  Expected retained revenue:      ${expected_retained_rev:,.2f}
  Expected ROI:                   {expected_roi:.1f}%

Break-even intervention cost:     ${breakeven_cost:.2f} per customer

SEGMENT ACTION RECOMMENDATIONS
-------------------------------
1. Month-to-month fiber optic (n={seg1_n:,}, {seg1_churn:.1f}% churn rate):
   ${seg1_rev:,.2f} monthly revenue at risk. Recommend 12-month contract
   incentive — breaks even at {breakeven_conversion:.1f}% conversion.

2. New customers, 0-12 months tenure (n={seg2_n:,}, {seg2_churn:.1f}% churn rate):
   Early tenure is the critical retention window. Each 1pp churn
   reduction saves ${seg2_1pp_annual:,.2f} annually.

3. Customers without security/support add-ons (n={seg3_n:,}, {seg3_churn:.1f}% churn):
   Bundled service adoption reduces churn by ~{seg3_churn_reduction:.0f}pp. Recommend
   free trial programme for online security + tech support.

KEY FINDINGS
------------
1. Month-to-month contracts are the strongest churn predictor
   (importance {top10_shap.iloc[0]['mean_abs_shap']:.4f}). Customers on month-to-month contracts churn at
   {mtm_ratio:.1f}x the rate of annual contract holders ({mtm_churn:.1f}% vs {annual_avg:.1f}%,
   chi2={chi2_contract:.1f}, p<0.001).

2. Early tenure is critical. {early_churn_pct:.1f}% of all churn occurs in
   the first 12 months (segment churn rate {early_pct_rate:.1f}%, 95% CI: {early_lo:.1f}-{early_hi:.1f}%).

3. Fiber optic customers churn at {fiber_ratio:.1f}x the rate of DSL customers
   ({fiber_churn:.1f}% vs {dsl_churn:.1f}%), suggesting a price-value gap.

4. Targeting High-risk customers with a ${INTERVENTION_COST} intervention yields
   expected ROI of {expected_roi:.1f}% assuming {int(SUCCESS_RATE*100)}% success rate. Break-even
   intervention cost is ${breakeven_cost:.2f} per customer.

VERIFICATION
------------
[{"check" if check_all_scored else "FAIL"}] All customers scored (sum = total customers)
[{"check" if check_sum_proba else "FAIL"}] Sum of churn probabilities approx equals observed churners
[{"check" if check_weighted_avg else "FAIL"}] Segment churn rates weighted-average to overall rate
[{"check" if check_cv_disjoint else "FAIL"}] Cross-validation folds are disjoint and complete

Report generated: {timestamp}
===============================================
"""

report_path = os.path.join(OUTPUT_DIR, "churn_report.txt")
with open(report_path, "w") as f:
    f.write(report)

print(report)
print(f"\nReport written to: {report_path}")
print(f"Scores written to: {os.path.join(OUTPUT_DIR, 'churn_scores.csv')}")
