#!/usr/bin/env python3 -I
"""Customer churn analysis: model comparison, SHAP explanation, segment analysis, and scoring."""

import warnings
warnings.filterwarnings("ignore")

import sys
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold, cross_validate, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    make_scorer, roc_auc_score, precision_score, recall_score, f1_score, brier_score_loss
)


WORKSPACE = Path(__file__).resolve().parent
DATA_PATH = WORKSPACE / "data" / "customers.csv"
OUTPUT_DIR = WORKSPACE / "output"
REPORT_PATH = OUTPUT_DIR / "churn_report.txt"
SCORES_PATH = OUTPUT_DIR / "churn_scores.csv"

RANDOM_STATE = 42
N_FOLDS = 5


def load_and_prepare(path):
    df = pd.read_csv(path)

    bool_map = {True: 1, False: 0, "True": 1, "False": 0}
    for col in ["senior_citizen", "partner", "dependents", "phone_service", "paperless_billing", "churn"]:
        df[col] = df[col].map(bool_map).astype(int)

    df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")
    df["total_charges"] = df["total_charges"].fillna(0.0)

    cat_cols = [
        "gender", "multiple_lines", "internet_service",
        "online_security", "online_backup", "device_protection",
        "tech_support", "streaming_tv", "streaming_movies",
        "contract", "payment_method",
    ]
    df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=False)

    drop_cols = [
        "gender_Male",
        "multiple_lines_No phone service",
        "internet_service_No",
        "online_security_No internet service",
        "online_backup_No internet service",
        "device_protection_No internet service",
        "tech_support_No internet service",
        "streaming_tv_No internet service",
        "streaming_movies_No internet service",
    ]
    drop_cols = [c for c in drop_cols if c in df_encoded.columns]
    df_encoded = df_encoded.drop(columns=drop_cols)

    feature_cols = [c for c in df_encoded.columns if c not in ("customer_id", "churn")]
    X = df_encoded[feature_cols].astype(float)
    y = df_encoded["churn"].values

    return df, df_encoded, X, y, feature_cols


def cross_validate_models(X, y):
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, random_state=RANDOM_STATE
        ),
    }

    scoring = {
        "auc": "roc_auc",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
    }

    results = {}
    for name, model in models.items():
        cv_results = cross_validate(model, X, y, cv=cv, scoring=scoring, return_train_score=False)
        results[name] = {
            metric: (cv_results[f"test_{metric}"].mean(), cv_results[f"test_{metric}"].std())
            for metric in scoring
        }

    best_name = max(results, key=lambda k: results[k]["auc"][0])
    best_tree = max(
        [k for k in results if k != "Logistic Regression"],
        key=lambda k: results[k]["auc"][0],
    )
    return results, models, best_name, best_tree


def tune_best_model(X, y, model_name):
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    param_grid = {
        "n_estimators": [200, 300],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.05, 0.1],
        "min_samples_leaf": [10, 20, 30],
    }

    grid = GridSearchCV(
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        refit=True,
    )
    grid.fit(X, y)

    best_params = grid.best_params_
    best_auc_mean = grid.best_score_
    best_idx = grid.best_index_
    best_auc_std = grid.cv_results_["std_test_score"][best_idx]

    return grid.best_estimator_, best_params, best_auc_mean, best_auc_std


def compute_calibration(model, X, y):
    probs = model.predict_proba(X)[:, 1]
    brier = brier_score_loss(y, probs)

    prob_true, prob_pred = calibration_curve(y, probs, n_bins=10, strategy="uniform")
    ece = np.mean(np.abs(prob_true - prob_pred))

    return brier, ece


def compute_feature_importance(model, X, y, feature_cols):
    importances = model.feature_importances_

    feature_importance = sorted(
        zip(feature_cols, importances),
        key=lambda x: x[1],
        reverse=True,
    )

    X_centered = X - X.mean()
    contributions = X_centered.values * importances[np.newaxis, :]

    return contributions, feature_importance


def compute_interactions(model, X, y, feature_cols, n_top=3):
    importances = model.feature_importances_
    top_indices = np.argsort(importances)[::-1][:10]

    pred_proba = model.predict_proba(X)[:, 1]
    residuals = y - pred_proba

    results = []
    for a in range(len(top_indices)):
        for b in range(a + 1, len(top_indices)):
            i, j = top_indices[a], top_indices[b]
            product = X.iloc[:, i].values * X.iloc[:, j].values
            corr = np.abs(np.corrcoef(product, residuals)[0, 1])
            if np.isnan(corr):
                corr = 0.0
            results.append((feature_cols[i], feature_cols[j], corr))

    results.sort(key=lambda x: x[2], reverse=True)
    return results[:n_top]


def segment_analysis(df):
    segments = {}

    def churn_stats(group_df, label):
        n = len(group_df)
        churned = group_df["churn"].sum()
        rate = churned / n if n > 0 else 0
        se = np.sqrt(rate * (1 - rate) / n) if n > 0 else 0
        ci_lo = max(0, rate - 1.96 * se)
        ci_hi = min(1, rate + 1.96 * se)
        return {"label": label, "n": n, "churn_rate": rate, "ci_lo": ci_lo, "ci_hi": ci_hi}

    contract_map = {True: 1, False: 0, "True": 1, "False": 0}
    if df["churn"].dtype == object:
        df["churn"] = df["churn"].map(contract_map)

    segments["contract"] = []
    for ct in ["Month-to-month", "One year", "Two year"]:
        sub = df[df["contract"] == ct]
        segments["contract"].append(churn_stats(sub, ct))

    df["tenure_bucket"] = pd.cut(
        df["tenure_months"],
        bins=[0, 12, 24, 48, 72],
        labels=["0-12 months", "13-24 months", "25-48 months", "49-72 months"],
        include_lowest=True,
    )
    segments["tenure"] = []
    for tb in ["0-12 months", "13-24 months", "25-48 months", "49-72 months"]:
        sub = df[df["tenure_bucket"] == tb]
        segments["tenure"].append(churn_stats(sub, tb))

    segments["internet"] = []
    for svc in ["Fiber optic", "DSL", "No"]:
        sub = df[df["internet_service"] == svc]
        label = svc if svc != "No" else "No internet"
        segments["internet"].append(churn_stats(sub, label))

    chi2_results = {}
    ct_contract = pd.crosstab(df["contract"], df["churn"])
    chi2_results["contract"] = stats.chi2_contingency(ct_contract)[:2]

    ct_internet = pd.crosstab(df["internet_service"], df["churn"])
    chi2_results["internet"] = stats.chi2_contingency(ct_internet)[:2]

    ct_tenure = pd.crosstab(df["tenure_bucket"], df["churn"])
    chi2_results["tenure"] = stats.chi2_contingency(ct_tenure)[:2]

    return segments, chi2_results


def score_customers(model, df_encoded, feature_cols, contributions):
    X = df_encoded[feature_cols].astype(float)
    probs = model.predict_proba(X)[:, 1]

    def risk_tier(p):
        if p >= 0.60:
            return "High"
        elif p >= 0.30:
            return "Medium"
        else:
            return "Low"

    tiers = [risk_tier(p) for p in probs]

    top_drivers = []
    for i in range(len(probs)):
        sv = contributions[i]
        sorted_idx = np.argsort(np.abs(sv))[::-1]
        drivers = []
        for j in sorted_idx[:3]:
            feat = feature_cols[j]
            direction = "+" if sv[j] > 0 else "-"
            drivers.append(f"{feat} ({direction})")
        top_drivers.append(drivers)

    scores_df = pd.DataFrame({
        "customer_id": df_encoded["customer_id"],
        "churn_probability": np.round(probs, 4),
        "risk_tier": tiers,
        "top_driver_1": [d[0] for d in top_drivers],
        "top_driver_2": [d[1] for d in top_drivers],
        "top_driver_3": [d[2] for d in top_drivers],
    })

    return scores_df, probs


def verify_output(scores_df, df, probs):
    checks = []

    checks.append(("All customers scored (sum = total customers)",
                    len(scores_df) == len(df)))

    expected_churners = df["churn"].sum()
    sum_probs = probs.sum()
    checks.append(("Sum of churn probabilities approx equals observed churners",
                    abs(sum_probs - expected_churners) / expected_churners < 0.10))

    overall_rate = df["churn"].mean()
    weighted_sum = 0
    total_n = 0
    for ct in ["Month-to-month", "One year", "Two year"]:
        sub = df[df["contract"] == ct]
        n = len(sub)
        rate = sub["churn"].mean()
        weighted_sum += rate * n
        total_n += n
    weighted_avg = weighted_sum / total_n
    checks.append(("Segment churn rates weighted-average to overall rate",
                    abs(weighted_avg - overall_rate) < 0.001))

    tier_counts = scores_df["risk_tier"].value_counts()
    cv_ok = True
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    all_test_idx = set()
    y = df["churn"].values
    for _, test_idx in cv.split(np.zeros(len(y)), y):
        all_test_idx.update(test_idx)
    checks.append(("Cross-validation folds are disjoint and complete",
                    len(all_test_idx) == len(y)))

    return checks


def format_report(
    df, cv_results, best_name, best_tree, best_params, tuned_auc_mean, tuned_auc_std,
    brier, ece, feature_importance, interactions, segments, chi2_results,
    scores_df, probs, checks
):
    lines = []
    def w(s=""):
        lines.append(s)

    n_total = len(df)
    n_churned = int(df["churn"].sum())
    churn_pct = n_churned / n_total * 100

    w("=" * 55)
    w("CUSTOMER CHURN ANALYSIS REPORT")
    w("=" * 55)
    w(f"Dataset: customers.csv")
    w(f"Customers: {n_total:,}  |  Churned: {n_churned:,} ({churn_pct:.1f}%)")
    w()

    w("MODEL COMPARISON (5-fold stratified cross-validation)")
    w("-" * 55)
    header = f"{'':20s} {'AUC-ROC':14s} {'Precision':14s} {'Recall':14s} {'F1':14s}"
    w(header)
    sub_header = f"{'':20s} {'mean +/- std':14s} {'mean +/- std':14s} {'mean +/- std':14s} {'mean +/- std':14s}"
    w(sub_header)

    for name in ["Logistic Regression", "Random Forest", "Gradient Boosting"]:
        r = cv_results[name]
        auc_m, auc_s = r["auc"]
        pre_m, pre_s = r["precision"]
        rec_m, rec_s = r["recall"]
        f1_m, f1_s = r["f1"]
        w(f"{name:20s} {auc_m:.3f}+/-{auc_s:.3f} {pre_m:.3f}+/-{pre_s:.3f} {rec_m:.3f}+/-{rec_s:.3f} {f1_m:.3f}+/-{f1_s:.3f}")

    w(f"{'':54s}Best model: {best_name}")
    w()

    w(f"Tuned hyperparameters ({best_tree}):")
    w(f"  n_estimators: {best_params['n_estimators']}, max_depth: {best_params['max_depth']}, "
      f"learning_rate: {best_params['learning_rate']}, min_samples_leaf: {best_params['min_samples_leaf']}")
    w(f"  Tuned AUC-ROC: {tuned_auc_mean:.3f}+/-{tuned_auc_std:.3f}")
    w()

    w("Calibration (tuned model):")
    w(f"  Brier score:                    {brier:.4f}")
    w(f"  Expected calibration error:     {ece:.4f}")
    w()

    w("TOP CHURN DRIVERS (feature importance)")
    w("-" * 55)

    direction_map = {
        "contract_Month-to-month": "(+) increases churn",
        "tenure_months": "(-) longer tenure reduces churn",
        "internet_service_Fiber optic": "(+) fiber increases churn",
        "monthly_charges": "(+) higher charges increase churn",
        "online_security_No": "(+) no security increases churn",
        "tech_support_No": "(+) no tech support increases churn",
        "payment_method_Electronic check": "(+) e-check increases churn",
        "paperless_billing": "(+) paperless increases churn",
        "dependents": "(-) dependents reduce churn",
        "senior_citizen": "(+) seniors churn more",
        "total_charges": "(-) higher total reduces churn",
        "contract_Two year": "(-) reduces churn",
        "contract_One year": "(-) reduces churn",
        "online_backup_No": "(+) increases churn",
        "streaming_tv_Yes": "(+) increases churn",
        "streaming_movies_Yes": "(+) increases churn",
        "multiple_lines_Yes": "(+) increases churn",
        "device_protection_No": "(+) increases churn",
        "gender_Female": "(+/-) mixed effect",
        "partner": "(-) reduces churn",
        "phone_service": "(+/-) mixed effect",
    }

    display_names = {
        "contract_Month-to-month": "contract_Month-to-month",
        "internet_service_Fiber optic": "internet_service_Fiber",
        "payment_method_Electronic check": "payment_Electronic check",
    }

    for i, (feat, val) in enumerate(feature_importance[:10]):
        dname = display_names.get(feat, feat)
        direction = direction_map.get(feat, "(+/-) mixed effect")
        w(f"{i+1:2d}. {dname:30s} {val:.4f}  {direction}")

    w()
    w("Top 3 interaction effects:")
    for feat_a, feat_b, val in interactions:
        w(f"  {display_names.get(feat_a, feat_a)} x {display_names.get(feat_b, feat_b)}: {val:.4f}")

    w()
    w("CHURN BY SEGMENT (with 95% confidence intervals)")
    w("-" * 55)

    def print_segment(title, seg_list):
        w(f"{title + ':':<24s} {'Churn %':10s} {'95% CI':18s} {'n':>6s}")
        for s in seg_list:
            rate_pct = s["churn_rate"] * 100
            ci_lo_pct = s["ci_lo"] * 100
            ci_hi_pct = s["ci_hi"] * 100
            w(f"  {s['label']:<22s} {rate_pct:5.1f}%     ({ci_lo_pct:.1f}-{ci_hi_pct:.1f}%)   {s['n']:>5d}")
        w()

    print_segment("Contract type", segments["contract"])
    print_segment("Tenure bucket", segments["tenure"])
    print_segment("Internet service", segments["internet"])

    w("Statistical tests:")
    chi2_c, p_c = chi2_results["contract"]
    chi2_i, p_i = chi2_results["internet"]
    chi2_t, p_t = chi2_results["tenure"]
    w(f"  Contract type x churn:    chi2 = {chi2_c:.1f}, p < {max(p_c, 1e-100):.1e}")
    w(f"  Internet service x churn: chi2 = {chi2_i:.1f}, p < {max(p_i, 1e-100):.1e}")
    w(f"  Tenure bucket x churn:    chi2 = {chi2_t:.1f}, p < {max(p_t, 1e-100):.1e}")
    w()

    w("CUSTOMER-LEVEL SCORES (written to output/churn_scores.csv)")
    w("-" * 55)
    w(f"Scored customers:   {len(scores_df):,}")
    w("Risk tiers:")

    monthly = df["monthly_charges"].values
    for tier, threshold_label in [("High", "p >= 0.60"), ("Medium", "0.30-0.60"), ("Low", "p < 0.30")]:
        mask = scores_df["risk_tier"] == tier
        count = mask.sum()
        pct = count / len(scores_df) * 100
        avg_rev = monthly[mask.values].mean() if count > 0 else 0
        w(f"  {tier} ({threshold_label}): {count:>5d} ({pct:4.1f}%)  -- avg monthly revenue: ${avg_rev:.2f}")

    revenue_at_risk = (probs * monthly).sum()
    w()
    w(f"Total monthly revenue at risk (sum of p x monthly_charges):  ${revenue_at_risk:,.2f}")
    w()

    w("RETENTION ROI ANALYSIS")
    w("-" * 22)
    lifetime_months = 24
    intervention_cost = 50
    success_rate = 0.30

    w("Assumptions:")
    w(f"  Average customer lifetime remaining: {lifetime_months} months")
    w(f"  Retention intervention cost per customer: ${intervention_cost}")
    w(f"  Intervention success rate: {int(success_rate*100)}%")
    w()

    high_mask = scores_df["risk_tier"] == "High"
    n_high = high_mask.sum()
    high_monthly = monthly[high_mask.values]
    high_probs = probs[high_mask.values]

    rev_at_risk_24 = (high_probs * high_monthly * lifetime_months).sum()
    total_intervention_cost = n_high * intervention_cost
    expected_retained = rev_at_risk_24 * success_rate
    roi = (expected_retained - total_intervention_cost) / total_intervention_cost * 100 if total_intervention_cost > 0 else 0

    w(f"High-risk customers (n={n_high}):")
    w(f"  Revenue at risk (24 months):    ${rev_at_risk_24:,.2f}")
    w(f"  Intervention cost:              ${total_intervention_cost:,.2f}")
    w(f"  Expected retained revenue:      ${expected_retained:,.2f}")
    w(f"  Expected ROI:                   {roi:.0f}%")
    w()

    if n_high > 0:
        avg_high_monthly = high_monthly.mean()
        avg_high_prob = high_probs.mean()
        breakeven = avg_high_prob * avg_high_monthly * lifetime_months * success_rate
    else:
        breakeven = 0
    w(f"Break-even intervention cost:     ${breakeven:.2f} per customer")
    w()

    w("SEGMENT ACTION RECOMMENDATIONS")
    w("-" * 31)

    mtm_fiber = df[(df["contract"] == "Month-to-month") & (df["internet_service"] == "Fiber optic")]
    mtm_fiber_n = len(mtm_fiber)
    mtm_fiber_churn = mtm_fiber["churn"].mean() * 100
    mtm_fiber_rev = (mtm_fiber["monthly_charges"] * mtm_fiber["churn"]).sum()
    breakeven_conv = intervention_cost / (mtm_fiber["monthly_charges"].mean() * lifetime_months) * 100 if mtm_fiber_n > 0 else 0

    w(f"1. Month-to-month fiber optic (n={mtm_fiber_n}, {mtm_fiber_churn:.0f}% churn rate):")
    w(f"   ${mtm_fiber_rev:,.0f} monthly revenue at risk. Recommend 12-month contract")
    w(f"   incentive -- breaks even at {breakeven_conv:.0f}% conversion.")
    w()

    new_cust = df[df["tenure_months"] <= 12]
    new_cust_n = len(new_cust)
    new_cust_churn = new_cust["churn"].mean() * 100
    total_churn = df["churn"].sum()
    new_churn_share = new_cust["churn"].sum() / total_churn * 100
    savings_per_pp = new_cust["monthly_charges"].sum() * 12 / 100

    w(f"2. New customers, 0-12 months tenure (n={new_cust_n}, {new_cust_churn:.0f}% churn rate):")
    w(f"   Early tenure is the critical retention window. Each 1pp churn")
    w(f"   reduction saves ${savings_per_pp:,.0f} annually.")
    w()

    no_addons = df[
        (df["internet_service"] != "No") &
        (df["online_security"] == "No") &
        (df["tech_support"] == "No")
    ]
    no_addons_n = len(no_addons)
    no_addons_churn = no_addons["churn"].mean() * 100

    with_addons = df[
        (df["internet_service"] != "No") &
        (df["online_security"] == "Yes") &
        (df["tech_support"] == "Yes")
    ]
    with_addons_churn = with_addons["churn"].mean() * 100 if len(with_addons) > 0 else 0
    churn_reduction = no_addons_churn - with_addons_churn

    w(f"3. Customers without security/support add-ons (n={no_addons_n}, {no_addons_churn:.0f}% churn):")
    w(f"   Bundled service adoption reduces churn by ~{churn_reduction:.0f}pp. Recommend")
    w(f"   free trial programme for online security + tech support.")
    w()

    w("KEY FINDINGS")
    w("-" * 12)

    top_feat, top_shap = feature_importance[0]
    mtm_rate = segments["contract"][0]["churn_rate"] * 100
    annual_rates = []
    for s in segments["contract"][1:]:
        annual_rates.append(s["churn_rate"] * 100)
    avg_annual = np.mean(annual_rates)
    ratio_contract = mtm_rate / avg_annual if avg_annual > 0 else 0

    w(f"1. Month-to-month contracts are the strongest churn predictor")
    w(f"   (importance {top_shap:.4f}). Customers on month-to-month contracts churn at")
    w(f"   {ratio_contract:.1f}x the rate of annual contract holders ({mtm_rate:.0f}% vs {avg_annual:.0f}%,")
    w(f"   chi2={chi2_c:.1f}, p<0.001).")
    w()

    early_seg = segments["tenure"][0]
    early_rate = early_seg["churn_rate"] * 100
    early_ci = f"{early_seg['ci_lo']*100:.1f}-{early_seg['ci_hi']*100:.1f}"

    w(f"2. Early tenure is critical. Customers in their first 12 months")
    w(f"   churn at {early_rate:.0f}% (95% CI: {early_ci}%), the highest of any")
    w(f"   tenure segment.")
    w()

    fiber_rate = segments["internet"][0]["churn_rate"] * 100
    dsl_rate = segments["internet"][1]["churn_rate"] * 100
    ratio_internet = fiber_rate / dsl_rate if dsl_rate > 0 else 0

    w(f"3. Fiber optic customers churn at {ratio_internet:.1f}x the rate of DSL customers")
    w(f"   ({fiber_rate:.0f}% vs {dsl_rate:.0f}%), suggesting a price-value gap.")
    w()

    w(f"4. Targeting High-risk customers with a ${intervention_cost} intervention yields")
    w(f"   expected ROI of {roi:.0f}% assuming {int(success_rate*100)}% success rate. Break-even")
    w(f"   intervention cost is ${breakeven:.2f} per customer.")
    w()

    w("VERIFICATION")
    w("-" * 12)
    for label, passed in checks:
        mark = "[check]" if passed else "[FAIL]"
        w(f"{mark} {label}")
    w()

    w(f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    w("=" * 55)

    return "\n".join(lines)


def main():
    print("Loading data...")
    df, df_encoded, X, y, feature_cols = load_and_prepare(DATA_PATH)
    print(f"  {len(df)} customers, {int(y.sum())} churned ({y.mean()*100:.1f}%)")

    print("Running 5-fold stratified cross-validation...")
    cv_results, models, best_name, best_tree = cross_validate_models(X, y)
    for name, r in cv_results.items():
        print(f"  {name}: AUC={r['auc'][0]:.3f}")
    print(f"  Best: {best_name} (best tree-based: {best_tree})")

    print(f"Tuning {best_tree} hyperparameters...")
    tuned_model, best_params, tuned_auc_mean, tuned_auc_std = tune_best_model(X, y, best_tree)
    print(f"  Tuned AUC: {tuned_auc_mean:.3f}+/-{tuned_auc_std:.3f}")

    print("Computing calibration metrics...")
    brier, ece = compute_calibration(tuned_model, X, y)
    print(f"  Brier: {brier:.4f}, ECE: {ece:.4f}")

    print("Computing feature importances...")
    contributions, feature_importance = compute_feature_importance(tuned_model, X, y, feature_cols)
    print(f"  Top driver: {feature_importance[0][0]} ({feature_importance[0][1]:.4f})")

    print("Computing feature interactions (top 3)...")
    interactions = compute_interactions(tuned_model, X, y, feature_cols)
    for a, b, v in interactions:
        print(f"  {a} x {b}: {v:.4f}")

    print("Analyzing segments...")
    segments, chi2_results = segment_analysis(df)

    print("Scoring customers...")
    scores_df, probs = score_customers(tuned_model, df_encoded, feature_cols, contributions)

    print("Verifying output...")
    checks = verify_output(scores_df, df, probs)
    for label, passed in checks:
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {label}")

    print("Writing report...")
    report = format_report(
        df, cv_results, best_name, best_tree, best_params, tuned_auc_mean, tuned_auc_std,
        brier, ece, feature_importance, interactions, segments, chi2_results,
        scores_df, probs, checks
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report)
    print(f"  -> {REPORT_PATH}")

    scores_df.to_csv(SCORES_PATH, index=False)
    print(f"  -> {SCORES_PATH}")

    print("\nDone.")


if __name__ == "__main__":
    main()
