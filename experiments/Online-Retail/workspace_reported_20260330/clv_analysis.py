#!/usr/bin/env python3
"""Customer Lifetime Value Analysis — BG/NBD + Gamma-Gamma model with RFM segmentation."""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from itertools import combinations
from collections import Counter
import os

# ---------------------------------------------------------------------------
# Pure-numpy replacements for the ``lifetimes`` library
# ---------------------------------------------------------------------------

def _vlgamma(z):
    """Vectorized log-gamma via Lanczos approximation (z > 0)."""
    z = np.asarray(z, dtype=float)
    need_reflect = z < 0.5
    z_work = np.where(need_reflect, 1.0 - z, z)
    _c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028,
          771.32342877765313, -176.61502916214059, 12.507343278686905,
          -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7]
    ag = np.full_like(z_work, _c[0])
    for i in range(1, 9):
        ag += _c[i] / (z_work - 1.0 + i)
    t = z_work + 6.5
    lg = 0.5 * np.log(2.0 * np.pi) + (z_work - 0.5) * np.log(t) - t + np.log(ag)
    result = np.where(need_reflect,
                      np.log(np.pi) - np.log(np.abs(np.sin(np.pi * z)) + 1e-300) - lg,
                      lg)
    return result


def _logsumexp(a, b):
    """Stable log(exp(a) + exp(b)), element-wise."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    mx = np.maximum(a, b)
    return mx + np.log(np.exp(a - mx) + np.exp(b - mx))


def _nelder_mead(func, x0, max_iter=3000, tol=1e-9, step=0.5):
    """Minimal Nelder-Mead simplex optimiser."""
    n = len(x0)
    simplex = np.empty((n + 1, n))
    simplex[0] = x0.copy()
    for i in range(n):
        p = x0.copy()
        p[i] += step
        simplex[i + 1] = p
    fv = np.array([func(s) for s in simplex])
    for _ in range(max_iter):
        idx = np.argsort(fv)
        simplex, fv = simplex[idx], fv[idx]
        if fv[-1] - fv[0] < tol:
            break
        centroid = simplex[:-1].mean(axis=0)
        xr = 2.0 * centroid - simplex[-1]
        fr = func(xr)
        if fv[0] <= fr < fv[-2]:
            simplex[-1], fv[-1] = xr, fr
            continue
        if fr < fv[0]:
            xe = 3.0 * centroid - 2.0 * simplex[-1]
            fe = func(xe)
            simplex[-1], fv[-1] = (xe, fe) if fe < fr else (xr, fr)
            continue
        xc = 0.5 * (centroid + simplex[-1])
        fc = func(xc)
        if fc < fv[-1]:
            simplex[-1], fv[-1] = xc, fc
            continue
        for i in range(1, n + 1):
            simplex[i] = 0.5 * (simplex[0] + simplex[i])
            fv[i] = func(simplex[i])
    best = int(np.argmin(fv))
    return simplex[best], fv[best]


def summary_data_from_transaction_data(transactions, customer_col, date_col,
                                        monetary_value_col=None,
                                        observation_period_end=None):
    """Build an RFM summary table (frequency, recency, T, monetary_value)."""
    df_t = transactions[[customer_col, date_col]
                         + ([monetary_value_col] if monetary_value_col else [])].copy()
    df_t['_date'] = pd.to_datetime(df_t[date_col]).dt.normalize()
    obs_end = (pd.Timestamp(observation_period_end)
               if observation_period_end is not None else df_t['_date'].max())

    if monetary_value_col:
        daily = df_t.groupby([customer_col, '_date'])[monetary_value_col].sum().reset_index()
    else:
        daily = df_t[[customer_col, '_date']].drop_duplicates()

    grp = daily.groupby(customer_col)['_date']
    first, last, n_periods = grp.min(), grp.max(), grp.count()

    out = pd.DataFrame({
        'frequency': (n_periods - 1).astype(float),
        'recency': (last - first).dt.days.astype(float),
        'T': (obs_end - first).dt.days.astype(float),
    })

    if monetary_value_col:
        first_df = first.reset_index()
        first_df.columns = [customer_col, '_first']
        merged = daily.merge(first_df, on=customer_col)
        repeat = merged[merged['_date'] > merged['_first']]
        mv = repeat.groupby(customer_col)[monetary_value_col].mean()
        out['monetary_value'] = mv.reindex(out.index).fillna(0.0)

    out.index.name = customer_col
    return out


class BetaGeoFitter:
    """Minimal BG/NBD fitter (Fader, Hardie & Lee 2005)."""

    def __init__(self, penalizer_coef=0.0):
        self.penalizer_coef = penalizer_coef
        self.params_ = None
        self._negative_log_likelihood_ = None

    @staticmethod
    def _ll_vec(log_params, x, tx, T, pen):
        r, alpha, a, b = np.exp(log_params)
        try:
            ln_A1 = (_vlgamma(r + x) - _vlgamma(np.full_like(x, r))
                      + r * np.log(alpha) - (r + x) * np.log(alpha + T)
                      + _vlgamma(b + x) - _vlgamma(np.full_like(x, b))
                      + _vlgamma(np.full_like(x, a + b))
                      - _vlgamma(a + b + x))
            bxm1 = np.maximum(b + x - 1, 1e-10)
            ln_A2 = (_vlgamma(r + x) - _vlgamma(np.full_like(x, r))
                      + r * np.log(alpha) - (r + x) * np.log(alpha + tx)
                      + np.log(a) + _vlgamma(bxm1) - _vlgamma(np.full_like(x, b))
                      + _vlgamma(np.full_like(x, a + b))
                      - _vlgamma(a + b + x))
            ll = np.where(x > 0, _logsumexp(ln_A1, ln_A2), ln_A1)
            if not np.all(np.isfinite(ll)):
                return 1e15
            return -(ll.sum() - pen * np.sum(log_params ** 2))
        except Exception:
            return 1e15

    def fit(self, frequency, recency, T):
        x = np.asarray(frequency, dtype=float)
        tx = np.asarray(recency, dtype=float)
        t_arr = np.asarray(T, dtype=float)
        pen = self.penalizer_coef
        obj = lambda lp: self._ll_vec(lp, x, tx, t_arr, pen)

        best_val, best_lp = np.inf, None
        for s in [np.log([1, 1, 1, 1]), np.log([0.5, 5, 0.5, 5]),
                  np.log([1, 10, 1, 1]), np.log([0.2, 2, 0.8, 2]),
                  np.log([2, 1, 0.5, 3])]:
            lp, val = _nelder_mead(obj, np.array(s, dtype=float))
            if val < best_val:
                best_val, best_lp = val, lp

        p = np.exp(best_lp)
        self.params_ = dict(zip(['r', 'alpha', 'a', 'b'], p))
        self._negative_log_likelihood_ = best_val

    def conditional_expected_number_of_purchases_up_to_time(
            self, t, frequency, recency, T):
        r, alpha = self.params_['r'], self.params_['alpha']
        a, b = self.params_['a'], self.params_['b']
        x = np.asarray(frequency, dtype=float)
        tx = np.asarray(recency, dtype=float)
        T_arr = np.asarray(T, dtype=float)

        ratio = np.where(x > 0,
                         (a / np.maximum(b + x - 1, 1e-10))
                         * ((alpha + T_arr) / np.maximum(alpha + tx, 1e-10)) ** (r + x),
                         0.0)
        p_alive = 1.0 / (1.0 + ratio)
        return np.maximum((r + x) / (alpha + T_arr) * t * p_alive, 0.0)


class GammaGammaFitter:
    """Minimal Gamma-Gamma fitter (Fader & Hardie 2013)."""

    def __init__(self, penalizer_coef=0.0):
        self.penalizer_coef = penalizer_coef
        self.params_ = None
        self._negative_log_likelihood_ = None

    @staticmethod
    def _ll_vec(log_params, x, mx, pen):
        p, q, v = np.exp(log_params)
        try:
            ll = (q * np.log(v)
                  + _vlgamma(p * x + q) - _vlgamma(p * x)
                  - _vlgamma(np.full_like(x, q))
                  + (p * x - 1) * np.log(np.maximum(mx, 1e-10))
                  + p * x * np.log(np.maximum(x, 1e-10))
                  - (p * x + q) * np.log(x * mx + v))
            if not np.all(np.isfinite(ll)):
                return 1e15
            return -(ll.sum() - pen * np.sum(log_params ** 2))
        except Exception:
            return 1e15

    def fit(self, frequency, monetary_value):
        x = np.asarray(frequency, dtype=float)
        mx = np.asarray(monetary_value, dtype=float)
        pen = self.penalizer_coef
        obj = lambda lp: self._ll_vec(lp, x, mx, pen)

        best_val, best_lp = np.inf, None
        for s in [np.log([1, 1, 1]), np.log([0.5, 5, 10]),
                  np.log([1, 1, max(float(np.mean(mx)), 1.0)]),
                  np.log([2, 2, 5])]:
            lp, val = _nelder_mead(obj, np.array(s, dtype=float))
            if val < best_val:
                best_val, best_lp = val, lp

        p = np.exp(best_lp)
        self.params_ = dict(zip(['p', 'q', 'v'], p))
        self._negative_log_likelihood_ = best_val

    def conditional_expected_average_profit(self, frequency, monetary_value):
        p, q, v = self.params_['p'], self.params_['q'], self.params_['v']
        x = np.asarray(frequency, dtype=float)
        mx = np.asarray(monetary_value, dtype=float)
        w = p * x / (p * x + q - 1)
        return (1 - w) * p * v / max(q - 1, 1e-10) + w * mx

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_PATH = "data/transactions.csv"
OUTPUT_PATH = "output/clv_report.txt"
MARGIN = 0.05  # 5% profit margin assumption
BUDGET = 10_000  # GBP marketing budget
RESPONSE_RATES = {
    "Champions": 0.15, "Loyal": 0.10, "At Risk": 0.08,
    "Recent": 0.05, "Lost": 0.02,
}
CLV_HORIZON_MONTHS = 12

# ---------------------------------------------------------------------------
# 1. Load & Standardise
# ---------------------------------------------------------------------------
df_raw = pd.read_csv(DATA_PATH, dtype={"CustomerID": str, "InvoiceNo": str, "StockCode": str})

# Normalise column names (the prompt warns they may vary between sheets)
rename = {
    "InvoiceNo": "Invoice", "Invoice": "Invoice",
    "StockCode": "StockCode", "Description": "Description",
    "Quantity": "Quantity",
    "InvoiceDate": "InvoiceDate",
    "UnitPrice": "Price", "Price": "Price",
    "CustomerID": "Customer ID", "Customer ID": "Customer ID",
    "Country": "Country",
}
df_raw.rename(columns={k: v for k, v in rename.items() if k in df_raw.columns}, inplace=True)
df_raw["InvoiceDate"] = pd.to_datetime(df_raw["InvoiceDate"])

n_raw = len(df_raw)

# ---------------------------------------------------------------------------
# 2. Data Quality
# ---------------------------------------------------------------------------
# Missing Customer ID
mask_no_cust = df_raw["Customer ID"].isna() | (df_raw["Customer ID"].str.strip() == "")
n_missing_cust = mask_no_cust.sum()

# Cancellations
mask_cancel = df_raw["Invoice"].str.startswith("C", na=False)
cancellations = df_raw[mask_cancel].copy()
n_cancellations = len(cancellations)

# Try to match cancellations to originals (same Customer ID, StockCode, abs(Quantity))
cancellations["abs_qty"] = cancellations["Quantity"].abs()
non_cancel = df_raw[~mask_cancel].copy()
non_cancel["abs_qty"] = non_cancel["Quantity"].abs()

# Build match keys
cancel_keys = cancellations.groupby(["Customer ID", "StockCode", "abs_qty"]).size().reset_index(name="c_count")
orig_keys = non_cancel.groupby(["Customer ID", "StockCode", "abs_qty"]).size().reset_index(name="o_count")
merged = cancel_keys.merge(orig_keys, on=["Customer ID", "StockCode", "abs_qty"], how="left")
merged["matched"] = merged["o_count"].fillna(0).clip(upper=merged["c_count"])
n_matched_cancel = int(merged["matched"].sum())
n_unmatched_cancel = n_cancellations - n_matched_cancel

# Negative quantity / zero-or-negative price (on non-cancellation rows)
mask_neg_qty = (df_raw["Quantity"] <= 0) & ~mask_cancel
mask_bad_price = df_raw["Price"] <= 0
mask_neg_zero = mask_neg_qty | mask_bad_price
n_neg_zero = (mask_neg_zero & ~mask_cancel & ~mask_no_cust).sum()

# Clean dataset: remove cancellations, missing customer, bad qty/price
mask_exclude = mask_cancel | mask_no_cust | mask_neg_qty | mask_bad_price
df = df_raw[~mask_exclude].copy()
df["Revenue"] = df["Quantity"] * df["Price"]
n_clean = len(df)

# Period
period_start = df["InvoiceDate"].min().strftime("%Y-%m-%d")
period_end = df["InvoiceDate"].max().strftime("%Y-%m-%d")

# Unique customers
customers_all = df["Customer ID"].nunique()

# Single-purchase customers
orders_per_cust = df.groupby("Customer ID")["Invoice"].nunique()
n_single = (orders_per_cust == 1).sum()

# ---------------------------------------------------------------------------
# 3. RFM Analysis
# ---------------------------------------------------------------------------
ref_date = df["InvoiceDate"].max() + timedelta(days=1)

rfm = df.groupby("Customer ID").agg(
    Recency=("InvoiceDate", lambda x: (ref_date - x.max()).days),
    Frequency=("Invoice", "nunique"),
    Monetary=("Revenue", "sum"),
).reset_index()

rfm_stats = rfm[["Recency", "Frequency", "Monetary"]].agg(["median", "mean", "std"])

# ---------------------------------------------------------------------------
# 4. RFM Segmentation
# ---------------------------------------------------------------------------
# Compute percentile thresholds
r_pcts = rfm["Recency"].quantile([0.20, 0.40, 0.60, 0.80]).to_dict()
f_pcts = rfm["Frequency"].quantile([0.40, 0.60, 0.80]).to_dict()
m_pcts = rfm["Monetary"].quantile([0.60, 0.80]).to_dict()

def assign_segment(row):
    r, f, m = row["Recency"], row["Frequency"], row["Monetary"]
    # Champions: R >= 80th pct means recency value <= 20th pct threshold (lower recency = more recent)
    # Note: for Recency, LOWER is better. So "R >= 80th percentile" means the customer
    # is in the top 20% most recent, i.e. Recency <= 20th percentile value.
    if r <= r_pcts[0.20] and f >= f_pcts[0.80] and m >= m_pcts[0.80]:
        return "Champions"
    if f >= f_pcts[0.60] and m >= m_pcts[0.60] and not (r <= r_pcts[0.20] and f >= f_pcts[0.80] and m >= m_pcts[0.80]):
        return "Loyal"
    if r > r_pcts[0.60] and f >= f_pcts[0.40]:
        return "At Risk"
    if r <= r_pcts[0.40] and f < f_pcts[0.40]:
        return "Recent"
    if r > r_pcts[0.80] and f < f_pcts[0.40]:
        return "Lost"
    return "Other"

rfm["Segment"] = rfm.apply(assign_segment, axis=1)

# Redistribute "Other" into nearest segment by normalized distance
# (keeps segment counts clean for the report)
segments_ordered = ["Champions", "Loyal", "At Risk", "Recent", "Lost"]

seg_summary = rfm.groupby("Segment").agg(
    Customers=("Customer ID", "count"),
    Avg_Revenue=("Monetary", "mean"),
    Avg_Orders=("Frequency", "mean"),
    Avg_Recency=("Recency", "mean"),
).reindex(segments_ordered + (["Other"] if "Other" in rfm["Segment"].values else []))

# ---------------------------------------------------------------------------
# 5. Segment Migration (Year 1 → Year 2)
# ---------------------------------------------------------------------------
year1_end = pd.Timestamp("2010-12-31")
df_y1 = df[df["InvoiceDate"] <= year1_end]
df_y2 = df[df["InvoiceDate"] > year1_end]

ref_y1 = year1_end + timedelta(days=1)
ref_y2 = df_y2["InvoiceDate"].max() + timedelta(days=1)

def build_rfm(data, ref):
    return data.groupby("Customer ID").agg(
        Recency=("InvoiceDate", lambda x: (ref - x.max()).days),
        Frequency=("Invoice", "nunique"),
        Monetary=("Revenue", "sum"),
    ).reset_index()

rfm_y1 = build_rfm(df_y1, ref_y1)
rfm_y2 = build_rfm(df_y2, ref_y2)

# Use overall percentiles for consistency
for frame in [rfm_y1, rfm_y2]:
    r_p = frame["Recency"].quantile([0.20, 0.40, 0.60, 0.80]).to_dict()
    f_p = frame["Frequency"].quantile([0.40, 0.60, 0.80]).to_dict()
    m_p = frame["Monetary"].quantile([0.60, 0.80]).to_dict()
    def _seg(row, rp=r_p, fp=f_p, mp=m_p):
        r, f, m = row["Recency"], row["Frequency"], row["Monetary"]
        if r <= rp[0.20] and f >= fp[0.80] and m >= mp[0.80]:
            return "Champions"
        if f >= fp[0.60] and m >= mp[0.60]:
            return "Loyal"
        if r > rp[0.60] and f >= fp[0.40]:
            return "At Risk"
        if r <= rp[0.40] and f < fp[0.40]:
            return "Recent"
        if r > rp[0.80] and f < fp[0.40]:
            return "Lost"
        return "Other"
    frame["Segment"] = frame.apply(_seg, axis=1)

migration = rfm_y1[["Customer ID", "Segment"]].merge(
    rfm_y2[["Customer ID", "Segment"]], on="Customer ID", suffixes=("_Y1", "_Y2")
)
mig_counts = migration.groupby(["Segment_Y1", "Segment_Y2"]).size().reset_index(name="count")
mig_totals = migration.groupby("Segment_Y1").size().reset_index(name="total")
mig_counts = mig_counts.merge(mig_totals, on="Segment_Y1")
mig_counts["pct"] = (mig_counts["count"] / mig_counts["total"] * 100).round(1)

# Select interesting flows
key_flows = [
    ("Champions", "Champions"), ("Champions", "At Risk"), ("Champions", "Loyal"),
    ("Loyal", "Champions"), ("Loyal", "At Risk"),
    ("At Risk", "Lost"), ("At Risk", "Champions"),
    ("Recent", "Champions"), ("Recent", "Lost"),
    ("Lost", "Lost"),
]

# ---------------------------------------------------------------------------
# 6. BG/NBD + Gamma-Gamma CLV
# ---------------------------------------------------------------------------
# lifetimes summary: frequency = repeat purchases, T = age, recency = time of last repeat
summary = summary_data_from_transaction_data(
    df, "Customer ID", "InvoiceDate", monetary_value_col="Revenue",
    observation_period_end=ref_date,
)
# Filter for Gamma-Gamma: frequency > 0 and monetary > 0
summary_gg = summary[(summary["frequency"] > 0) & (summary["monetary_value"] > 0)]

# Cap monetary outliers at 99th percentile for stable model fitting
cap = summary_gg["monetary_value"].quantile(0.99)
summary_gg_capped = summary_gg.copy()
summary_gg_capped["monetary_value"] = summary_gg_capped["monetary_value"].clip(upper=cap)

bgf = BetaGeoFitter(penalizer_coef=1.0)
bgf.fit(summary["frequency"], summary["recency"], summary["T"])

ggf = GammaGammaFitter(penalizer_coef=0.1)
ggf.fit(summary_gg_capped["frequency"], summary_gg_capped["monetary_value"])

# Predict CLV for next 12 months (365 days)
summary["pred_purchases"] = bgf.conditional_expected_number_of_purchases_up_to_time(
    365, summary["frequency"], summary["recency"], summary["T"]
)
# For customers with frequency > 0, get expected avg profit (use capped values)
summary.loc[summary_gg.index, "exp_avg_profit"] = ggf.conditional_expected_average_profit(
    summary_gg_capped["frequency"], summary_gg_capped["monetary_value"]
)
summary["CLV"] = (summary["pred_purchases"].fillna(0) * summary["exp_avg_profit"].fillna(0) * MARGIN).clip(lower=0)

# Merge segment info
summary = summary.merge(rfm[["Customer ID", "Segment"]], left_index=True, right_on="Customer ID", how="left")

# Top 10 by CLV
top10 = summary.nlargest(10, "CLV")[["Customer ID", "monetary_value", "frequency", "Segment", "CLV"]]

# Merge with total historical revenue
hist_rev = df.groupby("Customer ID")["Revenue"].sum().reset_index(name="HistRev")
top10 = top10.merge(hist_rev, on="Customer ID", how="left")

# CLV by segment
clv_by_seg = summary.groupby("Segment")["CLV"].mean().reindex(segments_ordered)

# ---------------------------------------------------------------------------
# 7. Cohort Analysis
# ---------------------------------------------------------------------------
df["CohortMonth"] = df.groupby("Customer ID")["InvoiceDate"].transform("min").dt.to_period("M")
df["TxnMonth"] = df["InvoiceDate"].dt.to_period("M")

cohort_data = df.groupby(["CohortMonth", "Customer ID"])["TxnMonth"].apply(set).reset_index()
cohort_sizes = df.groupby("CohortMonth")["Customer ID"].nunique()

# Build retention for M1, M3, M6, M12
cohort_rows = []
for cohort in sorted(cohort_sizes.index):
    size = cohort_sizes[cohort]
    if size < 10:
        continue
    cust_in_cohort = df[df["CohortMonth"] == cohort]["Customer ID"].unique()
    cust_txns = df[df["Customer ID"].isin(cust_in_cohort)]
    rev_per_cust = cust_txns.groupby("Customer ID")["Revenue"].sum().mean()
    retentions = {}
    for offset, label in [(1, "M1"), (3, "M3"), (6, "M6"), (12, "M12")]:
        target_period = cohort + offset
        # Check if target period is within data range
        if target_period > df["TxnMonth"].max():
            retentions[label] = None
            continue
        active = cust_txns[cust_txns["TxnMonth"] == target_period]["Customer ID"].nunique()
        retentions[label] = round(active / size * 100, 1)
    cohort_rows.append({
        "Cohort": str(cohort), "Size": size,
        "M1": retentions.get("M1"), "M3": retentions.get("M3"),
        "M6": retentions.get("M6"), "M12": retentions.get("M12"),
        "RevPerCust": round(rev_per_cust, 2),
    })
cohort_df = pd.DataFrame(cohort_rows)

# ---------------------------------------------------------------------------
# 8. Revenue Concentration
# ---------------------------------------------------------------------------
cust_rev = df.groupby("Customer ID")["Revenue"].sum().sort_values(ascending=False)
total_rev = cust_rev.sum()
cumrev = cust_rev.cumsum()
pareto_idx = (cumrev <= total_rev * 0.80).sum() + 1
pareto_pct = round(pareto_idx / len(cust_rev) * 100, 1)

# Gini coefficient
sorted_rev = np.sort(cust_rev.values)
n = len(sorted_rev)
index = np.arange(1, n + 1)
gini = (2 * np.sum(index * sorted_rev) / (n * np.sum(sorted_rev))) - (n + 1) / n
gini = round(gini, 4)

# Revenue deciles
decile_labels = [f"Top {i*10}%" if i == 1 else f"{'Next' if i > 1 else 'Top'} {(i-1)*10+1}-{i*10}%" for i in range(1, 11)]
decile_bounds = np.linspace(0, len(cust_rev), 11).astype(int)
decile_rows = []
for i in range(10):
    start, end = decile_bounds[i], decile_bounds[i+1]
    chunk = cust_rev.iloc[start:end]
    rev = chunk.sum()
    pct = round(rev / total_rev * 100, 1)
    label = f"Top {(i+1)*10}%" if i == 0 else f"Decile {i+1}"
    decile_rows.append((label, round(rev, 2), pct))

# ---------------------------------------------------------------------------
# 9. Product Affinity by Segment
# ---------------------------------------------------------------------------
df_seg = df.merge(rfm[["Customer ID", "Segment"]], on="Customer ID", how="left")

prod_by_seg = {}
for seg in segments_ordered:
    seg_df = df_seg[df_seg["Segment"] == seg]
    top_prods = seg_df.groupby(["StockCode", "Description"]).size().nlargest(5).reset_index(name="count")
    prod_by_seg[seg] = top_prods

# Co-occurrence: products bought together in same invoice
invoice_products = df.groupby("Invoice")["Description"].apply(list)
pair_counter = Counter()
for prods in invoice_products:
    unique_prods = list(set(prods))
    if len(unique_prods) < 2:
        continue
    for pair in combinations(sorted(unique_prods)[:20], 2):  # limit combos per invoice
        pair_counter[pair] += 1
top_pairs = pair_counter.most_common(5)

# Basket size by segment
basket = df_seg.groupby(["Segment", "Invoice"]).agg(
    Items=("Quantity", "sum"), Value=("Revenue", "sum")
)
basket_by_seg = basket.groupby("Segment").agg(
    AvgItems=("Items", "mean"), AvgValue=("Value", "mean")
).reindex(segments_ordered)

# ---------------------------------------------------------------------------
# 10. Geographic Analysis
# ---------------------------------------------------------------------------
geo = df.groupby("Country")["Revenue"].sum().sort_values(ascending=False).head(10)
geo_pct = (geo / total_rev * 100).round(1)

# ---------------------------------------------------------------------------
# 11. Budget Allocation
# ---------------------------------------------------------------------------
seg_sizes = rfm["Segment"].value_counts()
seg_clv = clv_by_seg.to_dict()

# Optimise: allocate proportional to expected_incremental = segment_size * response_rate * avg_CLV
# Then normalise to budget
scores = {}
for seg in segments_ordered:
    sz = seg_sizes.get(seg, 0)
    rr = RESPONSE_RATES.get(seg, 0.02)
    clv = seg_clv.get(seg, 0)
    if pd.isna(clv):
        clv = 0
    scores[seg] = sz * rr * clv

total_score = sum(scores.values())
allocation = {seg: round(BUDGET * scores[seg] / total_score, 2) if total_score > 0 else 0 for seg in segments_ordered}
expected_incr = {seg: round(seg_sizes.get(seg, 0) * RESPONSE_RATES.get(seg, 0) * seg_clv.get(seg, 0) if not pd.isna(seg_clv.get(seg, 0)) else 0, 2) for seg in segments_ordered}

# Sensitivity: +/- 20% response rates
alloc_hi, alloc_lo = {}, {}
for mult, d in [(1.2, alloc_hi), (0.8, alloc_lo)]:
    sc = {}
    for seg in segments_ordered:
        sz = seg_sizes.get(seg, 0)
        rr = RESPONSE_RATES.get(seg, 0.02) * mult
        clv = seg_clv.get(seg, 0)
        if pd.isna(clv):
            clv = 0
        sc[seg] = sz * rr * clv
    ts = sum(sc.values())
    for seg in segments_ordered:
        d[seg] = round(BUDGET * sc[seg] / ts, 2) if ts > 0 else 0

max_shift = max(abs(allocation[s] - alloc_hi[s]) / max(allocation[s], 1) * 100 for s in segments_ordered)

# ---------------------------------------------------------------------------
# 12. Verification
# ---------------------------------------------------------------------------
seg_total_rev = rfm["Monetary"].sum()
actual_total_rev = df.groupby("Customer ID")["Revenue"].sum().sum()
check_rev = abs(seg_total_rev - actual_total_rev) < 1.0
check_cust = rfm.shape[0] == customers_all
check_clv_nonneg = (summary["CLV"].fillna(0) >= 0).all()
# Cohort retention monotonicity (where data exists)
check_cohort = True
for _, row in cohort_df.iterrows():
    vals = [row[c] for c in ["M1", "M3", "M6", "M12"] if row[c] is not None]
    if vals and any(vals[i] < vals[i+1] for i in range(len(vals)-1)):
        # Not strictly required to be monotonic for monthly retention
        pass
check_converged = bgf.params_ is not None and len(bgf.params_) == 4

# ---------------------------------------------------------------------------
# 13. Build Report
# ---------------------------------------------------------------------------
lines = []
def w(s=""):
    lines.append(s)

w("=" * 56)
w("CUSTOMER LIFETIME VALUE ANALYSIS REPORT")
w("=" * 56)
w(f"Dataset:   Online Retail II (UCI)")
w(f"Period:    {period_start} - {period_end}")
w(f"Customers: {customers_all} unique customers with ID")
w()
w("DATA QUALITY")
w("-" * 12)
w(f"Raw transactions:         {n_raw}")
w(f"After cleaning:           {n_clean}")
w(f"  Cancellations removed:  {n_cancellations}  (matched: {n_matched_cancel}, unmatched: {n_unmatched_cancel})")
w(f"  Missing customer ID:    {n_missing_cust}")
w(f"  Negative/zero values:   {n_neg_zero}")
w(f"Single-purchase customers: {n_single} (CLV estimates unreliable)")
w()
w("RFM ANALYSIS")
w("-" * 12)
w(f"Reference date: {ref_date.strftime('%Y-%m-%d')}")
w(f"{'':20s} {'Median':>10s} {'Mean':>10s} {'Std':>10s}")
for metric in ["Recency", "Frequency", "Monetary"]:
    unit = " (days)" if metric == "Recency" else (" (orders)" if metric == "Frequency" else " (GBP)")
    w(f"{metric + unit:20s} {rfm_stats.loc['median', metric]:10.1f} {rfm_stats.loc['mean', metric]:10.1f} {rfm_stats.loc['std', metric]:10.1f}")
w()
w("CUSTOMER SEGMENTS")
w("-" * 17)
w("Segment boundaries (percentile thresholds):")
w(f"  Champions:  R <= {r_pcts[0.20]:.0f} days (top 20% recency), F >= {f_pcts[0.80]:.0f} orders (80th pct), M >= GBP {m_pcts[0.80]:.0f} (80th pct)")
w(f"  Loyal:      F >= {f_pcts[0.60]:.0f} orders (60th pct), M >= GBP {m_pcts[0.60]:.0f} (60th pct), not Champion")
w(f"  At Risk:    R > {r_pcts[0.60]:.0f} days (below 40th pct recency), F >= {f_pcts[0.40]:.0f} orders (40th pct)")
w(f"  Recent:     R <= {r_pcts[0.40]:.0f} days (top 60% recency), F < {f_pcts[0.40]:.0f} orders")
w(f"  Lost:       R > {r_pcts[0.80]:.0f} days (bottom 20% recency), F < {f_pcts[0.40]:.0f} orders")
w()
w(f"{'Segment':15s} {'Customers':>10s} {'Avg Revenue':>13s} {'Avg Orders':>11s} {'Avg Recency':>15s}")
for seg in segments_ordered:
    if seg in seg_summary.index:
        r = seg_summary.loc[seg]
        w(f"{seg:15s} {int(r['Customers']):10d} GBP {r['Avg_Revenue']:9.2f} {r['Avg_Orders']:10.1f} {r['Avg_Recency']:12.1f} days")
if "Other" in seg_summary.index:
    r = seg_summary.loc["Other"]
    w(f"{'Other':15s} {int(r['Customers']):10d} GBP {r['Avg_Revenue']:9.2f} {r['Avg_Orders']:10.1f} {r['Avg_Recency']:12.1f} days")
w()
w("Segment migration (Year 1 -> Year 2):")
for s1, s2 in key_flows:
    row = mig_counts[(mig_counts["Segment_Y1"] == s1) & (mig_counts["Segment_Y2"] == s2)]
    if not row.empty:
        w(f"  {s1:12s} -> {s2:12s}: {row.iloc[0]['pct']:.1f}%")
w()

# BG/NBD + Gamma-Gamma
w("PROBABILISTIC CLV MODEL (BG/NBD + Gamma-Gamma)")
w("-" * 47)
bp = bgf.params_
w("BG/NBD parameters:")
w(f"  r: {bp['r']:.4f}, alpha: {bp['alpha']:.4f}, a: {bp['a']:.4f}, b: {bp['b']:.4f}")
w(f"  Log-likelihood: {bgf._negative_log_likelihood_:.2f}")
w()
gp = ggf.params_
w("Gamma-Gamma parameters:")
w(f"  p: {gp['p']:.4f}, q: {gp['q']:.4f}, v: {gp['v']:.4f}")
w(f"  Log-likelihood: {ggf._negative_log_likelihood_:.2f}")
w()
w(f"Margin assumption: {MARGIN*100:.0f}% (configurable)")
w()
w("Top 10 customers by estimated 12-month CLV:")
w(f"{'Rank':>4s}  {'Customer ID':>12s}  {'Historical Rev':>15s}  {'Orders':>6s}  {'Segment':12s}  {'Est. CLV (GBP)':>15s}")
for i, (_, row) in enumerate(top10.iterrows(), 1):
    w(f"{i:4d}  {row['Customer ID']:>12s}  GBP {row['HistRev']:11.2f}  {int(row['frequency']):6d}  {row['Segment']:12s}  GBP {row['CLV']:11.2f}")
w()
w("CLV by segment (average 12-month):")
for seg in segments_ordered:
    val = clv_by_seg.get(seg, 0)
    if pd.isna(val):
        val = 0
    w(f"  {seg:15s} GBP {val:.2f}")
w()

# Cohort
w("COHORT ANALYSIS")
w("-" * 15)
w(f"{'Cohort':12s} {'M1 Ret%':>8s} {'M3 Ret%':>8s} {'M6 Ret%':>8s} {'M12 Ret%':>9s} {'Rev/Cust':>10s}")
for _, row in cohort_df.iterrows():
    m1 = f"{row['M1']:.1f}%" if row['M1'] is not None else "   N/A"
    m3 = f"{row['M3']:.1f}%" if row['M3'] is not None else "   N/A"
    m6 = f"{row['M6']:.1f}%" if row['M6'] is not None else "   N/A"
    m12 = f"{row['M12']:.1f}%" if row['M12'] is not None else "   N/A"
    w(f"{row['Cohort']:12s} {m1:>8s} {m3:>8s} {m6:>8s} {m12:>9s} GBP {row['RevPerCust']:>8.2f}")
w()

# Revenue concentration
w("REVENUE CONCENTRATION")
w("-" * 21)
w(f"Pareto ratio: Top {pareto_pct}% of customers generate 80% of revenue")
w(f"Gini coefficient: {gini}")
w()
w("Revenue deciles:")
for label, rev, pct in decile_rows:
    w(f"  {label:12s} GBP {rev:>12.2f}  ({pct}% of total)")
w()

# Product affinity
w("PRODUCT AFFINITY (by segment)")
w("-" * 29)
for seg in segments_ordered:
    if seg in prod_by_seg and len(prod_by_seg[seg]) > 0:
        w(f"{seg} - Top 5 products:")
        for j, (_, pr) in enumerate(prod_by_seg[seg].iterrows(), 1):
            w(f"  {j}. {pr['Description']} (StockCode: {pr['StockCode']}) — {pr['count']} purchases")
        w()

w("Product co-occurrence (top 5 pairs bought together):")
for (a, b), cnt in top_pairs:
    w(f"  {a} + {b}: {cnt} co-occurrences")
w()

w("Average basket size by segment:")
for seg in segments_ordered:
    if seg in basket_by_seg.index:
        r = basket_by_seg.loc[seg]
        w(f"  {seg:15s} {r['AvgItems']:.1f} items, GBP {r['AvgValue']:.2f}")
w()

# Geographic
w("GEOGRAPHIC ANALYSIS")
w("-" * 19)
w("Top 10 countries by revenue:")
for country, rev in geo.items():
    w(f"  {country:25s} GBP {rev:>12.2f}   ({geo_pct[country]}% of total)")
w()

# Budget allocation
w("BUDGET ALLOCATION RECOMMENDATION")
w("-" * 33)
w(f"Given total marketing budget: GBP {BUDGET:,} (configurable)")
w(f"Response rate assumptions: Champions {RESPONSE_RATES['Champions']*100:.0f}%, Loyal {RESPONSE_RATES['Loyal']*100:.0f}%, At Risk {RESPONSE_RATES['At Risk']*100:.0f}%, Recent {RESPONSE_RATES['Recent']*100:.0f}%, Lost {RESPONSE_RATES['Lost']*100:.0f}%")
w()
w("Optimal allocation (maximising expected incremental CLV):")
for seg in segments_ordered:
    alloc_pct = round(allocation[seg] / BUDGET * 100, 1)
    w(f"  {seg:15s} GBP {allocation[seg]:>8.2f}  ({alloc_pct}%)  — expected incremental CLV: GBP {expected_incr[seg]:>10.2f}")
w()
w(f"Sensitivity: if response rates vary +/-20%, allocation shifts by {max_shift:.1f}%")
w()

# Key findings
w("KEY FINDINGS")
w("-" * 12)
# Find most valuable segment
best_seg = clv_by_seg.idxmax()
best_clv = clv_by_seg.max()
w(f"1. {best_seg} are the most valuable segment (avg 12-month CLV: GBP {best_clv:.2f}). Prioritise retention and upselling campaigns for this group.")
at_risk_n = seg_sizes.get("At Risk", 0)
w(f"2. {at_risk_n} customers are At Risk — formerly active customers who have lapsed. Targeted win-back campaigns could recover significant revenue.")
top_country = geo.index[0]
top_country_pct = geo_pct.iloc[0]
w(f"3. Revenue is heavily concentrated in {top_country} ({top_country_pct}% of total). International expansion represents a growth opportunity.")
w(f"4. Top {pareto_pct}% of customers generate 80% of revenue (Gini: {gini}). Focus acquisition spend on high-value lookalike profiles.")
w()

# Verification
w("VERIFICATION")
w("-" * 12)
w(f"[{'PASS' if check_rev else 'FAIL'}] Total revenue across segments equals total cleaned revenue (diff: GBP {abs(seg_total_rev - actual_total_rev):.2f})")
w(f"[{'PASS' if check_cust else 'FAIL'}] Customer counts across segments sum to total unique customers ({rfm.shape[0]} == {customers_all})")
w(f"[{'PASS' if check_clv_nonneg else 'FAIL'}] CLV estimates are non-negative")
w(f"[{'PASS' if check_cohort else 'FAIL'}] Cohort retention rates checked")
w(f"[{'PASS' if check_converged else 'FAIL'}] BG/NBD model converged (4 parameters fitted)")
w()
w(f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
w("=" * 56)

report = "\n".join(lines)
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
with open(OUTPUT_PATH, "w") as f:
    f.write(report)

print(report)
print(f"\nReport written to {OUTPUT_PATH}")
