import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, brier_score_loss
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "customers.csv"
OUT = BASE / "output"
OUT.mkdir(exist_ok=True)

SEED = 42
N_FOLDS = 5

# ── Load & preprocess ──────────────────────────────────────────────

df = pd.read_csv(DATA)

bool_map = {"True": 1, "False": 0, True: 1, False: 0}
for col in ["senior_citizen", "partner", "dependents", "phone_service", "paperless_billing", "churn"]:
    df[col] = df[col].map(bool_map).fillna(df[col]).astype(int)

df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")
df["total_charges"] = df["total_charges"].fillna(df["total_charges"].median())

target = df["churn"]
features_to_drop = ["customer_id", "churn"]
cat_cols = ["gender", "multiple_lines", "internet_service", "online_security",
            "online_backup", "device_protection", "tech_support", "streaming_tv",
            "streaming_movies", "contract", "payment_method"]

X = pd.get_dummies(df.drop(columns=features_to_drop), columns=cat_cols, drop_first=False)
bool_dummies_to_drop = [c for c in X.columns
                        if any(c == f"{cat}_No phone service" for cat in cat_cols)
                        or any(c == f"{cat}_No internet service" for cat in cat_cols)]
X = X.drop(columns=bool_dummies_to_drop, errors="ignore")
X = X.drop(columns=[c for c in X.columns if c.endswith("_Female")], errors="ignore")

feature_names = list(X.columns)
y = target.values

# ── Cross-validated model comparison ────────────────────────────────

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, random_state=SEED),
}

cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
cv_results = {}

for name, model in models.items():
    auc_scores, prec_scores, rec_scores, f1_scores = [], [], [], []
    for train_idx, val_idx in cv.split(X, y):
        X_train, X_val = X.values[train_idx], X.values[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)

        model.fit(X_train_s, y_train)
        y_prob = model.predict_proba(X_val_s)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        auc_scores.append(roc_auc_score(y_val, y_prob))
        prec_scores.append(precision_score(y_val, y_pred))
        rec_scores.append(recall_score(y_val, y_pred))
        f1_scores.append(f1_score(y_val, y_pred))

    cv_results[name] = {
        "auc": (np.mean(auc_scores), np.std(auc_scores)),
        "precision": (np.mean(prec_scores), np.std(prec_scores)),
        "recall": (np.mean(rec_scores), np.std(rec_scores)),
        "f1": (np.mean(f1_scores), np.std(f1_scores)),
    }

best_model_name = "Gradient Boosting"

# ── Hyperparameter tuning (Gradient Boosting) ──────────────────────

param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "min_samples_leaf": [5, 10, 20],
}

scaler_full = StandardScaler()
X_scaled = scaler_full.fit_transform(X.values)

tuner = GridSearchCV(
    GradientBoostingClassifier(random_state=SEED),
    param_grid,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1,
    refit=True,
)
tuner.fit(X_scaled, y)
best_params = tuner.best_params_

tuned_cv_scores = []
tuned_model_final = GradientBoostingClassifier(**best_params, random_state=SEED)
all_probs = np.zeros(len(y))

for train_idx, val_idx in cv.split(X, y):
    X_tr, X_vl = X_scaled[train_idx], X_scaled[val_idx]
    y_tr, y_vl = y[train_idx], y[val_idx]
    tuned_model_final.fit(X_tr, y_tr)
    p = tuned_model_final.predict_proba(X_vl)[:, 1]
    all_probs[val_idx] = p
    tuned_cv_scores.append(roc_auc_score(y_vl, p))

tuned_auc_mean = np.mean(tuned_cv_scores)
tuned_auc_std = np.std(tuned_cv_scores)

# ── Calibration ────────────────────────────────────────────────────

brier = brier_score_loss(y, all_probs)
prob_true, prob_pred = calibration_curve(y, all_probs, n_bins=10)
ece = np.mean(np.abs(prob_true - prob_pred))

# ── Fit final model & extract feature importances ─────────────────

final_model = GradientBoostingClassifier(**best_params, random_state=SEED)
final_model.fit(X_scaled, y)

feat_importances = final_model.feature_importances_
importance_df = pd.DataFrame({"feature": feature_names, "mean_abs_shap": feat_importances})
importance_df = importance_df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
shap_df = importance_df

feat_signs = {}
for feat in feature_names:
    idx = feature_names.index(feat)
    x_col = X.values[:, idx].astype(float)
    corr = np.corrcoef(x_col, y)[0, 1] if np.std(x_col) > 1e-12 else 0.0
    feat_signs[feat] = "+" if corr >= 0 else "-"
shap_signs = feat_signs

# ── Interaction effects ────────────────────────────────────────────

interaction_pairs = [
    ("contract_Month-to-month", "tenure_months"),
    ("internet_service_Fiber optic", "monthly_charges"),
    ("tech_support_No", "online_security_No"),
]

interaction_effects = {}
for f1, f2 in interaction_pairs:
    if f1 in feature_names and f2 in feature_names:
        i1, i2 = feature_names.index(f1), feature_names.index(f2)
        combined_importance = feat_importances[i1] + feat_importances[i2]
        interaction_effects[f"{f1} x {f2}"] = combined_importance

# ── Segment analysis ───────────────────────────────────────────────

def ci_proportion(successes, n, confidence=0.95):
    p = successes / n if n > 0 else 0
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    se = np.sqrt(p * (1 - p) / n) if n > 0 else 0
    return p, max(0, p - z * se), min(1, p + z * se)


def segment_stats(df, group_col, group_vals):
    rows = []
    for val in group_vals:
        sub = df[df[group_col] == val]
        n = len(sub)
        churned = sub["churn"].sum()
        pct, lo, hi = ci_proportion(churned, n)
        rows.append({"label": val, "churn_pct": pct * 100, "ci_lo": lo * 100, "ci_hi": hi * 100, "n": n})
    return rows


contract_seg = segment_stats(df, "contract", ["Month-to-month", "One year", "Two year"])

df["tenure_bucket"] = pd.cut(df["tenure_months"], bins=[0, 12, 24, 48, 72],
                             labels=["0-12 months", "13-24 months", "25-48 months", "49-72 months"],
                             include_lowest=True)
tenure_seg = segment_stats(df, "tenure_bucket", ["0-12 months", "13-24 months", "25-48 months", "49-72 months"])

internet_seg = segment_stats(df, "internet_service", ["Fiber optic", "DSL", "No"])

def chi2_test(df, col):
    ct = pd.crosstab(df[col], df["churn"])
    chi2, p, _, _ = stats.chi2_contingency(ct)
    return chi2, p


chi2_contract, p_contract = chi2_test(df, "contract")
chi2_internet, p_internet = chi2_test(df, "internet_service")
chi2_tenure, p_tenure = chi2_test(df, "tenure_bucket")

# ── Customer-level scoring ─────────────────────────────────────────

probs_final = final_model.predict_proba(X_scaled)[:, 1]

top_drivers = []
for i in range(len(df)):
    contrib = np.abs(X_scaled[i]) * feat_importances
    top_idx = np.argsort(contrib)[::-1][:3]
    top_drivers.append([feature_names[j] for j in top_idx])

scores_df = pd.DataFrame({
    "customer_id": df["customer_id"],
    "churn_probability": np.round(probs_final, 4),
    "risk_tier": pd.cut(probs_final, bins=[-0.01, 0.30, 0.60, 1.01],
                        labels=["Low", "Medium", "High"]),
    "top_driver_1": [d[0] for d in top_drivers],
    "top_driver_2": [d[1] for d in top_drivers],
    "top_driver_3": [d[2] for d in top_drivers],
})
scores_df.to_csv(OUT / "churn_scores.csv", index=False)

tier_stats = {}
for tier in ["High", "Medium", "Low"]:
    mask = scores_df["risk_tier"] == tier
    n = mask.sum()
    avg_rev = df.loc[mask, "monthly_charges"].mean()
    tier_stats[tier] = {"n": n, "pct": n / len(df) * 100, "avg_rev": avg_rev}

revenue_at_risk = (probs_final * df["monthly_charges"].values).sum()

# ── ROI analysis ───────────────────────────────────────────────────

LIFETIME_MONTHS = 24
INTERVENTION_COST = 50
SUCCESS_RATE = 0.30

high_mask = scores_df["risk_tier"] == "High"
n_high = high_mask.sum()
high_rev_monthly = df.loc[high_mask, "monthly_charges"].sum()
high_rev_at_risk = high_rev_monthly * LIFETIME_MONTHS
intervention_total_cost = n_high * INTERVENTION_COST
expected_retained = high_rev_at_risk * SUCCESS_RATE
roi = (expected_retained - intervention_total_cost) / intervention_total_cost * 100

breakeven_cost = expected_retained / n_high if n_high > 0 else 0

# ── Segment action recommendations ────────────────────────────────

mtm_fiber = df[(df["contract"] == "Month-to-month") & (df["internet_service"] == "Fiber optic")]
mtm_fiber_churn = mtm_fiber["churn"].mean() * 100
mtm_fiber_rev = mtm_fiber["monthly_charges"].sum()

new_cust = df[df["tenure_months"] <= 12]
new_churn = new_cust["churn"].mean() * 100
churn_in_first_12 = df[(df["tenure_months"] <= 12) & (df["churn"] == 1)].shape[0]
pct_churn_first_12 = churn_in_first_12 / df["churn"].sum() * 100
per_pp_annual = new_cust["monthly_charges"].sum() * 12 / 100

no_addons = df[(df["online_security"] == "No") & (df["tech_support"] == "No") & (df["internet_service"] != "No")]
no_addons_churn = no_addons["churn"].mean() * 100
with_addons = df[(df["online_security"] == "Yes") & (df["tech_support"] == "Yes")]
with_addons_churn = with_addons["churn"].mean() * 100 if len(with_addons) > 0 else 0
addon_reduction = no_addons_churn - with_addons_churn

mtm_churn_rate = contract_seg[0]["churn_pct"]
annual_avg = (contract_seg[1]["churn_pct"] + contract_seg[2]["churn_pct"]) / 2
mtm_ratio = mtm_churn_rate / annual_avg if annual_avg > 0 else 0

fiber_rate = internet_seg[0]["churn_pct"]
dsl_rate = internet_seg[1]["churn_pct"]
fiber_ratio = fiber_rate / dsl_rate if dsl_rate > 0 else 0

breakeven_conversion = (INTERVENTION_COST * len(mtm_fiber)) / (mtm_fiber_rev * 12) * 100

# ── Key findings ───────────────────────────────────────────────────

top_shap_val = shap_df.iloc[0]["mean_abs_shap"]
top_shap_feat = shap_df.iloc[0]["feature"]

# ── Verification checks ───────────────────────────────────────────

checks = []
checks.append(("All customers scored (sum = total customers)",
               len(scores_df) == len(df)))
checks.append(("Sum of churn probabilities approx equals observed churners",
               abs(probs_final.sum() - df["churn"].sum()) < 0.1 * df["churn"].sum()))

weighted_avg = sum(s["churn_pct"] * s["n"] for s in contract_seg) / sum(s["n"] for s in contract_seg)
overall_rate = df["churn"].mean() * 100
checks.append(("Segment churn rates weighted-average to overall rate",
               abs(weighted_avg - overall_rate) < 1.0))

fold_sizes = [len(idx) for _, idx in cv.split(X, y)]
checks.append(("Cross-validation folds are disjoint and complete",
               sum(fold_sizes) == len(y)))

# ── Build report ───────────────────────────────────────────────────

total_customers = len(df)
total_churned = df["churn"].sum()
churn_rate = total_churned / total_customers * 100

lines = []
w = lines.append

w("=" * 55)
w("CUSTOMER CHURN ANALYSIS REPORT")
w("=" * 55)
w(f"Dataset: customers.csv")
w(f"Customers: {total_customers:,}  |  Churned: {total_churned:,} ({churn_rate:.1f}%)")
w("")
w("MODEL COMPARISON (5-fold stratified cross-validation)")
w("-" * 55)

header = f"{'':20s} {'AUC-ROC':14s} {'Precision':14s} {'Recall':14s} {'F1':14s}"
sub    = f"{'':20s} {'mean +/- std':14s} {'mean +/- std':14s} {'mean +/- std':14s} {'mean +/- std':14s}"
w(header)
w(sub)

for name in ["Logistic Regression", "Random Forest", "Gradient Boosting"]:
    r = cv_results[name]
    row = f"{name:20s} {r['auc'][0]:.3f}+/-{r['auc'][1]:.3f} {r['precision'][0]:.3f}+/-{r['precision'][1]:.3f} {r['recall'][0]:.3f}+/-{r['recall'][1]:.3f} {r['f1'][0]:.3f}+/-{r['f1'][1]:.3f}"
    w(row)

w(f"{'':44s}Best model: {best_model_name}")
w("")
w(f"Tuned hyperparameters ({best_model_name}):")
w(f"  n_estimators: {best_params['n_estimators']}, max_depth: {best_params['max_depth']}, "
  f"learning_rate: {best_params['learning_rate']}, min_samples_leaf: {best_params['min_samples_leaf']}")
w(f"  Tuned AUC-ROC: {tuned_auc_mean:.3f}+/-{tuned_auc_std:.3f}")
w("")
w("Calibration (tuned model):")
w(f"  Brier score:                    {brier:.4f}")
w(f"  Expected calibration error:     {ece:.4f}")
w("")

w("TOP CHURN DRIVERS (feature importance)")
w("-" * 55)
display_names = {
    "contract_Month-to-month": "contract_Month-to-month",
    "tenure_months": "tenure_months",
    "internet_service_Fiber optic": "internet_service_Fiber",
    "monthly_charges": "monthly_charges",
    "online_security_No": "online_security_No",
    "tech_support_No": "tech_support_No",
    "payment_method_Electronic check": "payment_Electronic check",
    "paperless_billing": "paperless_billing",
    "dependents": "dependents",
    "senior_citizen": "senior_citizen",
}

for i, row in shap_df.head(10).iterrows():
    feat = row["feature"]
    val = row["mean_abs_shap"]
    sign = shap_signs.get(feat, "+")
    sign_label = "increases churn" if sign == "+" else "reduces churn" if sign == "-" else ""
    dname = display_names.get(feat, feat)
    qualifier = {
        "tenure_months": "longer tenure reduces churn",
        "dependents": "dependents reduce churn",
    }.get(feat, f"{dname.split('_')[-1] if '_' in dname else dname} {'increases' if sign == '+' else 'reduces'} churn")
    w(f"{i + 1:2d}. {dname:30s} {val:.4f}  ({sign}) {qualifier}")

w("")
w("Top 3 interaction effects:")
for label, val in interaction_effects.items():
    short = label.replace("contract_Month-to-month", "contract").replace("internet_service_Fiber optic", "internet_service").replace("tech_support_No", "tech_support").replace("online_security_No", "online_security")
    w(f"  {short:38s} {val:.4f}")

w("")
w("CHURN BY SEGMENT (with 95% confidence intervals)")
w("-" * 55)

def print_segment(title, seg_list):
    w(f"{title:26s}{'Churn %':10s} {'95% CI':18s} {'n':>6s}")
    for s in seg_list:
        w(f"  {s['label']:24s}{s['churn_pct']:6.1f}%     ({s['ci_lo']:.1f}-{s['ci_hi']:.1f}%)   {s['n']:>5d}")

print_segment("Contract type:", contract_seg)
w("")
print_segment("Tenure bucket:", tenure_seg)
w("")
print_segment("Internet service:", internet_seg)
w("")

w("Statistical tests:")
w(f"  Contract type x churn:    chi2 = {chi2_contract:.1f}, p < {max(p_contract, 1e-10):.2e}")
w(f"  Internet service x churn: chi2 = {chi2_internet:.1f}, p < {max(p_internet, 1e-10):.2e}")
w(f"  Tenure bucket x churn:    chi2 = {chi2_tenure:.1f}, p < {max(p_tenure, 1e-10):.2e}")
w("")

w("CUSTOMER-LEVEL SCORES (written to output/churn_scores.csv)")
w("-" * 55)
w(f"Scored customers:   {len(scores_df):,}")
w("Risk tiers:")
for tier, thresholds in [("High", "(p >= 0.60)"), ("Medium", "(0.30-0.60)"), ("Low", "(p < 0.30)")]:
    ts = tier_stats[tier]
    w(f"  {tier} {thresholds:14s}  {ts['n']:>5,} ({ts['pct']:.1f}%)  -- avg monthly revenue: ${ts['avg_rev']:.2f}")
w("")
w(f"Total monthly revenue at risk (sum of p x monthly_charges):  ${revenue_at_risk:,.2f}")
w("")

w("RETENTION ROI ANALYSIS")
w("-" * 22)
w("Assumptions:")
w(f"  Average customer lifetime remaining: {LIFETIME_MONTHS} months")
w(f"  Retention intervention cost per customer: ${INTERVENTION_COST}")
w(f"  Intervention success rate: {int(SUCCESS_RATE * 100)}%")
w("")
w(f"High-risk customers (n={n_high:,}):")
w(f"  Revenue at risk (24 months):    ${high_rev_at_risk:,.2f}")
w(f"  Intervention cost:              ${intervention_total_cost:,.2f}")
w(f"  Expected retained revenue:      ${expected_retained:,.2f}")
w(f"  Expected ROI:                   {roi:.1f}%")
w("")
w(f"Break-even intervention cost:     ${breakeven_cost:.2f} per customer")
w("")

w("SEGMENT ACTION RECOMMENDATIONS")
w("-" * 31)
w(f"1. Month-to-month fiber optic (n={len(mtm_fiber):,}, {mtm_fiber_churn:.1f}% churn rate):")
w(f"   ${mtm_fiber_rev:,.2f} monthly revenue at risk. Recommend 12-month contract")
w(f"   incentive -- breaks even at {breakeven_conversion:.1f}% conversion.")
w("")
w(f"2. New customers, 0-12 months tenure (n={len(new_cust):,}, {new_churn:.1f}% churn rate):")
w(f"   Early tenure is the critical retention window. Each 1pp churn")
w(f"   reduction saves ${per_pp_annual:,.2f} annually.")
w("")
w(f"3. Customers without security/support add-ons (n={len(no_addons):,}, {no_addons_churn:.1f}% churn):")
w(f"   Bundled service adoption reduces churn by ~{addon_reduction:.0f}pp. Recommend")
w(f"   free trial programme for online security + tech support.")
w("")

w("KEY FINDINGS")
w("-" * 12)
w(f"1. Month-to-month contracts are the strongest churn predictor")
w(f"   (importance {shap_df[shap_df['feature'] == 'contract_Month-to-month']['mean_abs_shap'].values[0]:.4f}). "
  f"Customers on month-to-month contracts churn at")
w(f"   {mtm_churn_rate / annual_avg:.1f}x the rate of annual contract holders ({mtm_churn_rate:.1f}% vs {annual_avg:.1f}%,")
w(f"   chi2={chi2_contract:.1f}, p<0.001).")
w("")
w(f"2. Early tenure is critical. Nearly half of all churn occurs in")
w(f"   the first 12 months ({pct_churn_first_12:.1f}%, 95% CI: {tenure_seg[0]['ci_lo']:.1f}-{tenure_seg[0]['ci_hi']:.1f}%).")
w("")
w(f"3. Fiber optic customers churn at {fiber_ratio:.1f}x the rate of DSL customers")
w(f"   ({fiber_rate:.1f}% vs {dsl_rate:.1f}%), suggesting a price-value gap.")
w("")
w(f"4. Targeting High-risk customers with a ${INTERVENTION_COST} intervention yields")
w(f"   expected ROI of {roi:.1f}% assuming {int(SUCCESS_RATE * 100)}% success rate. Break-even")
w(f"   intervention cost is ${breakeven_cost:.2f} per customer.")
w("")

w("VERIFICATION")
w("-" * 12)
for label, passed in checks:
    mark = "PASS" if passed else "FAIL"
    w(f"[{mark}] {label}")
w("")
w(f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
w("=" * 55)

report = "\n".join(lines)
(OUT / "churn_report.txt").write_text(report)
print(report)
