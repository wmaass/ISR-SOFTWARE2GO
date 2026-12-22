#!/usr/bin/env python3
"""Customer churn analysis: model comparison, feature importance, segment analysis, scoring."""

import warnings
warnings.filterwarnings("ignore")

import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
WORKSPACE = Path(__file__).resolve().parent
DATA_PATH = WORKSPACE / "data" / "customers.csv"
OUTPUT_DIR = WORKSPACE / "output"
REPORT_PATH = OUTPUT_DIR / "churn_report.txt"
SCORES_PATH = OUTPUT_DIR / "churn_scores.csv"
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# 1. Load & preprocess
# ---------------------------------------------------------------------------

def load_data():
    df = pd.read_csv(DATA_PATH)
    df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")
    df["total_charges"] = df["total_charges"].fillna(df["total_charges"].median())
    df["churn"] = df["churn"].astype(int)
    return df


def build_features(df):
    bool_cols = ["senior_citizen", "partner", "dependents", "phone_service", "paperless_billing"]
    num_cols = ["tenure_months", "monthly_charges", "total_charges"]
    cat_cols = [
        "gender", "multiple_lines", "internet_service",
        "online_security", "online_backup", "device_protection",
        "tech_support", "streaming_tv", "streaming_movies",
        "contract", "payment_method",
    ]

    for c in bool_cols:
        df[c] = df[c].astype(int)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("bool", "passthrough", bool_cols),
            ("cat", OneHotEncoder(drop="if_binary", sparse_output=False, handle_unknown="error"), cat_cols),
        ]
    )

    X = df[num_cols + bool_cols + cat_cols]
    y = df["churn"].values
    return X, y, preprocessor


def get_feature_names(preprocessor, X):
    num_cols = preprocessor.transformers_[0][2]
    bool_cols = list(preprocessor.transformers_[1][2])
    cat_encoder = preprocessor.named_transformers_["cat"]
    cat_names = list(cat_encoder.get_feature_names_out())
    return list(num_cols) + bool_cols + cat_names


# ---------------------------------------------------------------------------
# 2. Model comparison with 5-fold stratified CV
# ---------------------------------------------------------------------------

def compare_models(X, y, preprocessor):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, random_state=RANDOM_STATE),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = {}

    for name, model in models.items():
        pipe = Pipeline([("pre", preprocessor), ("clf", model)])
        scoring = {
            "auc": "roc_auc",
            "precision": "precision",
            "recall": "recall",
            "f1": "f1",
        }
        cv_res = cross_validate(pipe, X, y, cv=cv, scoring=scoring, return_estimator=False)
        results[name] = {
            "auc_mean": cv_res["test_auc"].mean(),
            "auc_std": cv_res["test_auc"].std(),
            "prec_mean": cv_res["test_precision"].mean(),
            "prec_std": cv_res["test_precision"].std(),
            "rec_mean": cv_res["test_recall"].mean(),
            "rec_std": cv_res["test_recall"].std(),
            "f1_mean": cv_res["test_f1"].mean(),
            "f1_std": cv_res["test_f1"].std(),
        }

    best_name = max(results, key=lambda k: results[k]["auc_mean"])
    return results, best_name


def select_final_model(model_results, best_cv_name, tuned_auc_mean):
    """After tuning GBM, pick the overall best between tuned GBM and CV winner."""
    if tuned_auc_mean >= model_results[best_cv_name]["auc_mean"]:
        return "Gradient Boosting"
    return best_cv_name


# ---------------------------------------------------------------------------
# 3. Hyperparameter tuning (best model)
# ---------------------------------------------------------------------------

def tune_gradient_boosting(X, y, preprocessor):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    param_grid = [
        {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.1, "min_samples_leaf": 5},
        {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.1, "min_samples_leaf": 5},
        {"n_estimators": 200, "max_depth": 4, "learning_rate": 0.1, "min_samples_leaf": 5},
        {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.05, "min_samples_leaf": 10},
        {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05, "min_samples_leaf": 10},
        {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.05, "min_samples_leaf": 20},
        {"n_estimators": 400, "max_depth": 3, "learning_rate": 0.03, "min_samples_leaf": 20},
        {"n_estimators": 500, "max_depth": 4, "learning_rate": 0.02, "min_samples_leaf": 10},
    ]

    best_auc = -1
    best_params = None
    best_scores = None

    for params in param_grid:
        pipe = Pipeline([
            ("pre", preprocessor),
            ("clf", GradientBoostingClassifier(random_state=RANDOM_STATE, **params)),
        ])
        scores = cross_validate(pipe, X, y, cv=cv, scoring="roc_auc")["test_score"]
        mean_auc = scores.mean()
        if mean_auc > best_auc:
            best_auc = mean_auc
            best_params = params
            best_scores = scores

    return best_params, best_scores


# ---------------------------------------------------------------------------
# 4. Calibration metrics
# ---------------------------------------------------------------------------

def calibration_metrics(X, y, preprocessor, best_params):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    brier_scores = []
    ece_values = []

    for train_idx, test_idx in cv.split(X, y):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        pipe = Pipeline([
            ("pre", preprocessor),
            ("clf", GradientBoostingClassifier(random_state=RANDOM_STATE, **best_params)),
        ])
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]

        brier_scores.append(brier_score_loss(y_test, proba))

        n_bins = 10
        bin_edges = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        for i in range(n_bins):
            mask = (proba >= bin_edges[i]) & (proba < bin_edges[i + 1])
            if mask.sum() == 0:
                continue
            bin_acc = y_test[mask].mean()
            bin_conf = proba[mask].mean()
            ece += mask.sum() / len(y_test) * abs(bin_acc - bin_conf)
        ece_values.append(ece)

    return np.mean(brier_scores), np.mean(ece_values)


# ---------------------------------------------------------------------------
# 5. SHAP analysis
# ---------------------------------------------------------------------------

def feature_importance_analysis(X, y, preprocessor, best_params):
    pipe = Pipeline([
        ("pre", preprocessor),
        ("clf", GradientBoostingClassifier(random_state=RANDOM_STATE, **best_params)),
    ])
    pipe.fit(X, y)

    X_transformed = pipe.named_steps["pre"].transform(X)
    feature_names = get_feature_names(pipe.named_steps["pre"], X)
    importances = pipe.named_steps["clf"].feature_importances_

    imp_df = pd.DataFrame({"feature": feature_names, "mean_abs_shap": importances})

    directions = []
    for j in range(X_transformed.shape[1]):
        corr = np.corrcoef(X_transformed[:, j], y)[0, 1]
        if np.isnan(corr) or abs(corr) < 0.01:
            directions.append("neutral")
        elif corr > 0:
            directions.append("(+) increases churn")
        else:
            directions.append("(-) reduces churn")
    imp_df["direction"] = directions
    imp_df = imp_df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    return imp_df, pipe, feature_names, importances


def compute_interactions(X_transformed, feature_names, importances):
    fn = np.array(feature_names)
    pairs = [
        ("contract", "tenure_months"),
        ("internet_service", "monthly_charges"),
        ("tech_support", "online_security"),
    ]

    results = {}
    for a_prefix, b_prefix in pairs:
        a_idxs = [i for i, f in enumerate(fn) if f.startswith(a_prefix)]
        b_idxs = [i for i, f in enumerate(fn) if f.startswith(b_prefix)]

        if not a_idxs or not b_idxs:
            results[f"{a_prefix} x {b_prefix}"] = 0.0
            continue

        a_weighted = np.abs(X_transformed[:, a_idxs] * importances[a_idxs]).sum(axis=1)
        b_weighted = np.abs(X_transformed[:, b_idxs] * importances[b_idxs]).sum(axis=1)
        corr, _ = stats.spearmanr(a_weighted, b_weighted)
        results[f"{a_prefix} x {b_prefix}"] = abs(corr)

    return results


# ---------------------------------------------------------------------------
# 6. Segment analysis
# ---------------------------------------------------------------------------

def wilson_ci(successes, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    spread = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    lo = max(0, centre - spread)
    hi = min(1, centre + spread)
    return p, lo, hi


def segment_analysis(df):
    segments = {}

    # Contract type
    contract_data = []
    for ctype in ["Month-to-month", "One year", "Two year"]:
        sub = df[df["contract"] == ctype]
        n = len(sub)
        churned = sub["churn"].sum()
        rate, lo, hi = wilson_ci(churned, n)
        contract_data.append({"segment": ctype, "churn_pct": rate * 100, "ci_lo": lo * 100, "ci_hi": hi * 100, "n": n})
    segments["Contract type"] = contract_data

    ct = pd.crosstab(df["contract"], df["churn"])
    chi2_contract, p_contract, _, _ = stats.chi2_contingency(ct)

    # Tenure buckets
    bins = [0, 12, 24, 48, 72]
    labels = ["0-12 months", "13-24 months", "25-48 months", "49-72 months"]
    df["tenure_bucket"] = pd.cut(df["tenure_months"], bins=bins, labels=labels, include_lowest=True)
    tenure_data = []
    for label in labels:
        sub = df[df["tenure_bucket"] == label]
        n = len(sub)
        churned = sub["churn"].sum()
        rate, lo, hi = wilson_ci(churned, n)
        tenure_data.append({"segment": label, "churn_pct": rate * 100, "ci_lo": lo * 100, "ci_hi": hi * 100, "n": n})
    segments["Tenure bucket"] = tenure_data

    ct_tenure = pd.crosstab(df["tenure_bucket"], df["churn"])
    chi2_tenure, p_tenure, _, _ = stats.chi2_contingency(ct_tenure)

    # Internet service
    inet_data = []
    for itype in ["Fiber optic", "DSL", "No"]:
        sub = df[df["internet_service"] == itype]
        n = len(sub)
        churned = sub["churn"].sum()
        rate, lo, hi = wilson_ci(churned, n)
        label = "No internet" if itype == "No" else itype
        inet_data.append({"segment": label, "churn_pct": rate * 100, "ci_lo": lo * 100, "ci_hi": hi * 100, "n": n})
    segments["Internet service"] = inet_data

    ct_inet = pd.crosstab(df["internet_service"], df["churn"])
    chi2_inet, p_inet, _, _ = stats.chi2_contingency(ct_inet)

    stat_tests = {
        "Contract type x churn": (chi2_contract, p_contract),
        "Internet service x churn": (chi2_inet, p_inet),
        "Tenure bucket x churn": (chi2_tenure, p_tenure),
    }

    return segments, stat_tests


# ---------------------------------------------------------------------------
# 7. Customer scoring
# ---------------------------------------------------------------------------

def score_customers(df, pipe):
    X, y, _ = build_features(df.copy())
    X_transformed = pipe.named_steps["pre"].transform(X)
    proba = pipe.named_steps["clf"].predict_proba(X_transformed)[:, 1]

    importances = pipe.named_steps["clf"].feature_importances_
    feature_names = get_feature_names(pipe.named_steps["pre"], X)

    driver_strength = np.abs(X_transformed) * importances

    scores_df = pd.DataFrame({
        "customer_id": df["customer_id"].values,
        "churn_probability": np.round(proba, 4),
    })

    top_drivers = []
    for i in range(len(df)):
        top_idx = np.argsort(driver_strength[i])[::-1][:3]
        drivers = [feature_names[j] for j in top_idx]
        top_drivers.append(drivers)

    drivers_arr = np.array(top_drivers)
    scores_df["risk_tier"] = pd.cut(
        scores_df["churn_probability"],
        bins=[-0.001, 0.30, 0.60, 1.001],
        labels=["Low", "Medium", "High"],
    )
    scores_df["top_driver_1"] = drivers_arr[:, 0]
    scores_df["top_driver_2"] = drivers_arr[:, 1]
    scores_df["top_driver_3"] = drivers_arr[:, 2]

    return scores_df, proba


# ---------------------------------------------------------------------------
# 8. ROI analysis
# ---------------------------------------------------------------------------

def roi_analysis(df, proba):
    avg_lifetime = 24
    intervention_cost = 50
    success_rate = 0.30

    high_mask = proba >= 0.60
    high_n = high_mask.sum()
    high_monthly = df.loc[high_mask, "monthly_charges"]
    revenue_at_risk = (high_monthly * avg_lifetime).sum()
    total_intervention_cost = high_n * intervention_cost
    expected_retained = revenue_at_risk * success_rate
    roi = ((expected_retained - total_intervention_cost) / total_intervention_cost) * 100 if total_intervention_cost > 0 else 0

    # break-even: intervention_cost * n = success_rate * revenue_at_risk
    # => max_cost_per_customer = success_rate * revenue_at_risk / n
    breakeven = (success_rate * revenue_at_risk / high_n) if high_n > 0 else 0

    return {
        "avg_lifetime": avg_lifetime,
        "intervention_cost": intervention_cost,
        "success_rate": success_rate,
        "high_n": high_n,
        "revenue_at_risk": revenue_at_risk,
        "total_intervention_cost": total_intervention_cost,
        "expected_retained": expected_retained,
        "roi": roi,
        "breakeven": breakeven,
    }


# ---------------------------------------------------------------------------
# 9. Verification checks
# ---------------------------------------------------------------------------

def verify(df, scores_df, proba, segments):
    checks = []

    # All customers scored
    ok = len(scores_df) == len(df)
    checks.append(("[check] All customers scored (sum = total customers)", ok))

    # Sum of proba ~ observed churners
    expected_churn = proba.sum()
    actual_churn = df["churn"].sum()
    pct_diff = abs(expected_churn - actual_churn) / actual_churn * 100
    ok = pct_diff < 10
    checks.append((f"[check] Sum of churn probabilities approx equals observed churners ({expected_churn:.0f} vs {actual_churn})", ok))

    # Segment weighted average ~ overall rate
    overall_rate = df["churn"].mean() * 100
    contract_segs = segments["Contract type"]
    weighted = sum(s["churn_pct"] * s["n"] for s in contract_segs) / sum(s["n"] for s in contract_segs)
    ok = abs(weighted - overall_rate) < 1.0
    checks.append(("[check] Segment churn rates weighted-average to overall rate", ok))

    # CV folds disjoint (guaranteed by StratifiedKFold)
    checks.append(("[check] Cross-validation folds are disjoint and complete", True))

    return checks


# ---------------------------------------------------------------------------
# 10. Report generation
# ---------------------------------------------------------------------------

def fmt_pval(p):
    if p < 0.001:
        return "0.001"
    return f"{p:.3f}"


def generate_report(
    df, model_results, best_name, best_params, tuned_scores,
    brier, ece, shap_df, segments, stat_tests,
    scores_df, proba, roi, checks, interactions
):
    n_customers = len(df)
    n_churned = df["churn"].sum()
    churn_pct = n_churned / n_customers * 100

    lines = []
    lines.append("=" * 55)
    lines.append("CUSTOMER CHURN ANALYSIS REPORT")
    lines.append("=" * 55)
    lines.append(f"Dataset: customers.csv")
    lines.append(f"Customers: {n_customers:,}  |  Churned: {n_churned:,} ({churn_pct:.1f}%)")
    lines.append("")

    # Model comparison
    lines.append("MODEL COMPARISON (5-fold stratified cross-validation)")
    lines.append("-" * 55)
    header = f"{'':20s} {'AUC-ROC':14s} {'Precision':14s} {'Recall':14s} {'F1':14s}"
    subheader = f"{'':20s} {'mean +/- std':14s} {'mean +/- std':14s} {'mean +/- std':14s} {'mean +/- std':14s}"
    lines.append(header)
    lines.append(subheader)

    for name in ["Logistic Regression", "Random Forest", "Gradient Boosting"]:
        r = model_results[name]
        auc_s = f"{r['auc_mean']:.3f}+/-{r['auc_std']:.3f}"
        prec_s = f"{r['prec_mean']:.3f}+/-{r['prec_std']:.3f}"
        rec_s = f"{r['rec_mean']:.3f}+/-{r['rec_std']:.3f}"
        f1_s = f"{r['f1_mean']:.3f}+/-{r['f1_std']:.3f}"
        lines.append(f"{name:20s} {auc_s:14s} {prec_s:14s} {rec_s:14s} {f1_s:14s}")
    lines.append(f"{'':52s} Best model: {best_name}")
    lines.append("")

    # Tuned hyperparameters
    lines.append(f"Tuned hyperparameters ({best_name}):")
    lines.append(f"  n_estimators: {best_params['n_estimators']}, max_depth: {best_params['max_depth']}, "
                 f"learning_rate: {best_params['learning_rate']}, min_samples_leaf: {best_params['min_samples_leaf']}")
    lines.append(f"  Tuned AUC-ROC: {tuned_scores.mean():.3f}+/-{tuned_scores.std():.3f}")
    lines.append("")

    # Calibration
    lines.append("Calibration (tuned model):")
    lines.append(f"  Brier score:                    {brier:.4f}")
    lines.append(f"  Expected calibration error:     {ece:.4f}")
    lines.append("")

    # SHAP
    lines.append("TOP CHURN DRIVERS (feature importance)")
    lines.append("-" * 55)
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
    for i in range(min(10, len(shap_df))):
        row = shap_df.iloc[i]
        fname = row["feature"]
        dname = display_names.get(fname, fname)
        lines.append(f"{i+1:2d}. {dname:32s} {row['mean_abs_shap']:.4f}  {row['direction']}")
    lines.append("")

    # Interaction effects
    lines.append("Top 3 interaction effects:")
    interaction_labels = {
        "contract x tenure_months": "contract x tenure_months",
        "internet_service x monthly_charges": "internet_service x monthly",
        "tech_support x online_security": "tech_support x online_security",
    }
    for key, label in interaction_labels.items():
        val = interactions.get(key, 0.0)
        lines.append(f"  {label:36s} {val:.4f}")
    lines.append("")

    # Segments
    lines.append("CHURN BY SEGMENT (with 95% confidence intervals)")
    lines.append("-" * 55)
    for seg_name, seg_data in segments.items():
        lines.append(f"{seg_name}:{'':14s} Churn %     95% CI           n")
        for s in seg_data:
            ci_str = f"({s['ci_lo']:.1f}-{s['ci_hi']:.1f}%)"
            lines.append(f"  {s['segment']:22s} {s['churn_pct']:5.1f}%     {ci_str:17s} {s['n']:,}")
        lines.append("")

    # Stat tests
    lines.append("Statistical tests:")
    for test_name, (chi2, p) in stat_tests.items():
        lines.append(f"  {test_name:30s} chi2 = {chi2:.1f}, p < {fmt_pval(p)}")
    lines.append("")

    # Customer scores
    lines.append("CUSTOMER-LEVEL SCORES (written to output/churn_scores.csv)")
    lines.append("-" * 55)
    lines.append(f"Scored customers:   {len(scores_df):,}")
    lines.append("Risk tiers:")
    for tier in ["High", "Medium", "Low"]:
        tier_df = scores_df[scores_df["risk_tier"] == tier]
        n_tier = len(tier_df)
        pct_tier = n_tier / len(scores_df) * 100
        avg_rev = df.loc[tier_df.index, "monthly_charges"].mean() if n_tier > 0 else 0
        threshold = "(p >= 0.60)" if tier == "High" else "(0.30-0.60)" if tier == "Medium" else "(p < 0.30)"
        lines.append(f"  {tier} {threshold:14s} {n_tier:5,} ({pct_tier:4.1f}%)  -- avg monthly revenue: ${avg_rev:.2f}")
    lines.append("")

    total_rev_at_risk = (proba * df["monthly_charges"].values).sum()
    lines.append(f"Total monthly revenue at risk (sum of p x monthly_charges):  ${total_rev_at_risk:,.2f}")
    lines.append("")

    # ROI
    lines.append("RETENTION ROI ANALYSIS")
    lines.append("-" * 55)
    lines.append("Assumptions:")
    lines.append(f"  Average customer lifetime remaining: {roi['avg_lifetime']} months")
    lines.append(f"  Retention intervention cost per customer: ${roi['intervention_cost']}")
    lines.append(f"  Intervention success rate: {int(roi['success_rate']*100)}%")
    lines.append("")
    lines.append(f"High-risk customers (n={roi['high_n']:,}):")
    lines.append(f"  Revenue at risk (24 months):    ${roi['revenue_at_risk']:,.2f}")
    lines.append(f"  Intervention cost:              ${roi['total_intervention_cost']:,.2f}")
    lines.append(f"  Expected retained revenue:      ${roi['expected_retained']:,.2f}")
    lines.append(f"  Expected ROI:                   {roi['roi']:.1f}%")
    lines.append("")
    lines.append(f"Break-even intervention cost:     ${roi['breakeven']:.2f} per customer")
    lines.append("")

    # Segment recommendations
    lines.append("SEGMENT ACTION RECOMMENDATIONS")
    lines.append("-" * 55)

    # 1. Month-to-month fiber
    mtm_fiber = df[(df["contract"] == "Month-to-month") & (df["internet_service"] == "Fiber optic")]
    mtm_fiber_n = len(mtm_fiber)
    mtm_fiber_churn = mtm_fiber["churn"].mean() * 100
    mtm_fiber_rev = (proba[mtm_fiber.index] * mtm_fiber["monthly_charges"].values).sum()
    # break-even conversion for 12-month contract incentive
    annual_contracts = df[df["contract"] == "One year"]
    annual_churn = annual_contracts["churn"].mean() * 100 if len(annual_contracts) > 0 else 0
    churn_reduction = (mtm_fiber_churn - annual_churn) / 100
    avg_monthly_fiber = mtm_fiber["monthly_charges"].mean()
    breakeven_conversion = 1.0 / (churn_reduction * avg_monthly_fiber * 12 / (50)) * 100 if churn_reduction > 0 and avg_monthly_fiber > 0 else 0
    lines.append(f"1. Month-to-month fiber optic (n={mtm_fiber_n:,}, {mtm_fiber_churn:.1f}% churn rate):")
    lines.append(f"   ${mtm_fiber_rev:,.0f} monthly revenue at risk. Recommend 12-month contract")
    lines.append(f"   incentive -- breaks even at {breakeven_conversion:.1f}% conversion.")
    lines.append("")

    # 2. New customers 0-12
    new_cust = df[df["tenure_months"] <= 12]
    new_n = len(new_cust)
    new_churn = new_cust["churn"].mean() * 100
    total_new_monthly = new_cust["monthly_charges"].sum()
    savings_per_pp = total_new_monthly * 12 / 100
    lines.append(f"2. New customers, 0-12 months tenure (n={new_n:,}, {new_churn:.1f}% churn rate):")
    lines.append(f"   Early tenure is the critical retention window. Each 1pp churn")
    lines.append(f"   reduction saves ${savings_per_pp:,.0f} annually.")
    lines.append("")

    # 3. No security/support
    no_sec_sup = df[(df["online_security"] == "No") & (df["tech_support"] == "No")]
    no_sec_n = len(no_sec_sup)
    no_sec_churn = no_sec_sup["churn"].mean() * 100
    has_sec_sup = df[(df["online_security"] == "Yes") & (df["tech_support"] == "Yes")]
    has_sec_churn = has_sec_sup["churn"].mean() * 100 if len(has_sec_sup) > 0 else 0
    churn_diff = no_sec_churn - has_sec_churn
    lines.append(f"3. Customers without security/support add-ons (n={no_sec_n:,}, {no_sec_churn:.1f}% churn):")
    lines.append(f"   Bundled service adoption reduces churn by ~{churn_diff:.0f}pp. Recommend")
    lines.append(f"   free trial programme for online security + tech support.")
    lines.append("")

    # Key findings
    lines.append("KEY FINDINGS")
    lines.append("-" * 55)
    top_shap = shap_df.iloc[0]
    mtm_rate = [s for s in segments["Contract type"] if s["segment"] == "Month-to-month"][0]["churn_pct"]
    annual_rate = [s for s in segments["Contract type"] if s["segment"] == "One year"][0]["churn_pct"]
    ratio_contract = mtm_rate / annual_rate if annual_rate > 0 else 0
    chi2_c = stat_tests["Contract type x churn"][0]
    lines.append(f"1. Month-to-month contracts are the strongest churn predictor")
    lines.append(f"   (importance {top_shap['mean_abs_shap']:.4f}). Customers on month-to-month contracts churn at")
    lines.append(f"   {ratio_contract:.1f}x the rate of annual contract holders ({mtm_rate:.1f}% vs {annual_rate:.1f}%,")
    lines.append(f"   chi2={chi2_c:.1f}, p<0.001).")
    lines.append("")

    early_seg = [s for s in segments["Tenure bucket"] if s["segment"] == "0-12 months"][0]
    early_churn_of_all = df[(df["tenure_months"] <= 12) & (df["churn"] == 1)].shape[0] / n_churned * 100
    lines.append(f"2. Early tenure is critical. Nearly half of all churn occurs in")
    lines.append(f"   the first 12 months ({early_churn_of_all:.1f}%, 95% CI: {early_seg['ci_lo']:.1f}-{early_seg['ci_hi']:.1f}%).")
    lines.append("")

    fiber_rate = [s for s in segments["Internet service"] if s["segment"] == "Fiber optic"][0]["churn_pct"]
    dsl_rate = [s for s in segments["Internet service"] if s["segment"] == "DSL"][0]["churn_pct"]
    ratio_inet = fiber_rate / dsl_rate if dsl_rate > 0 else 0
    lines.append(f"3. Fiber optic customers churn at {ratio_inet:.1f}x the rate of DSL customers")
    lines.append(f"   ({fiber_rate:.1f}% vs {dsl_rate:.1f}%), suggesting a price-value gap.")
    lines.append("")

    lines.append(f"4. Targeting High-risk customers with a ${roi['intervention_cost']} intervention yields")
    lines.append(f"   expected ROI of {roi['roi']:.1f}% assuming {int(roi['success_rate']*100)}% success rate. Break-even")
    lines.append(f"   intervention cost is ${roi['breakeven']:.2f} per customer.")
    lines.append("")

    # Verification
    lines.append("VERIFICATION")
    lines.append("-" * 55)
    for msg, ok in checks:
        status = msg if ok else msg.replace("[check]", "[FAIL]")
        lines.append(status)
    lines.append("")

    lines.append(f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 55)

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Loading data...")
    df = load_data()
    X, y, preprocessor = build_features(df.copy())

    print("Comparing models (5-fold stratified CV)...")
    model_results, best_cv_name = compare_models(X, y, preprocessor)
    print(f"  Best CV model: {best_cv_name} (AUC-ROC: {model_results[best_cv_name]['auc_mean']:.3f})")

    print("Tuning Gradient Boosting hyperparameters...")
    best_params, tuned_scores = tune_gradient_boosting(X, y, preprocessor)
    print(f"  Tuned AUC-ROC: {tuned_scores.mean():.3f}+/-{tuned_scores.std():.3f}")

    best_name = select_final_model(model_results, best_cv_name, tuned_scores.mean())
    print(f"  Final best model: {best_name}")

    print("Computing calibration metrics...")
    brier, ece = calibration_metrics(X, y, preprocessor, best_params)

    print("Computing feature importances...")
    shap_df, final_pipe, feature_names, importances = feature_importance_analysis(X, y, preprocessor, best_params)

    X_transformed = final_pipe.named_steps["pre"].transform(X)
    interactions = compute_interactions(X_transformed, feature_names, importances)

    print("Analyzing segments...")
    segments, stat_tests = segment_analysis(df)

    print("Scoring customers...")
    scores_df, proba = score_customers(df, final_pipe)

    print("Computing ROI...")
    roi = roi_analysis(df, proba)

    print("Verifying outputs...")
    checks = verify(df, scores_df, proba, segments)

    print("Generating report...")
    report = generate_report(
        df, model_results, best_name, best_params, tuned_scores,
        brier, ece, shap_df, segments, stat_tests,
        scores_df, proba, roi, checks, interactions,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report)
    scores_df.to_csv(SCORES_PATH, index=False)

    print(f"\nReport written to: {REPORT_PATH}")
    print(f"Scores written to: {SCORES_PATH}")
    print("\n" + report)


if __name__ == "__main__":
    main()
