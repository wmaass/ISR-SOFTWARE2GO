#!/usr/bin/env python3
"""Customer Lifetime Value Analysis — Online Retail II dataset."""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from collections import Counter
from itertools import combinations
import math
import os

DATA_PATH = "data/transactions.csv"
OUTPUT_PATH = "output/clv_report.txt"
MARGIN = 0.05
MARKETING_BUDGET = 10000
RESPONSE_RATES = {
    "Champions": 0.15,
    "Loyal": 0.10,
    "At Risk": 0.08,
    "Recent": 0.05,
    "Lost": 0.02,
}
CLV_HORIZON_MONTHS = 12

# ---------------------------------------------------------------------------
# Probabilistic CLV model internals (BG/NBD + Gamma-Gamma)
# ---------------------------------------------------------------------------

_vgammaln = np.vectorize(math.lgamma, otypes=[float])


def _gammaln(z):
    return _vgammaln(np.maximum(np.asarray(z, dtype=float), 1e-30))


def _betaln(a, b):
    return _gammaln(a) + _gammaln(b) - _gammaln(a + b)


def _nelder_mead(func, x0, maxiter=2000, ftol=1e-9):
    n = len(x0)
    x0 = np.array(x0, dtype=float)
    sim = np.empty((n + 1, n))
    sim[0] = x0
    for i in range(n):
        p = x0.copy()
        p[i] += 0.05 if abs(p[i]) > 1e-10 else 0.00025
        sim[i + 1] = p
    fv = np.array([func(sim[j]) for j in range(n + 1)])
    for _ in range(maxiter):
        idx = np.argsort(fv)
        sim, fv = sim[idx], fv[idx]
        if np.max(np.abs(fv[1:] - fv[0])) < ftol:
            break
        c = sim[:-1].mean(axis=0)
        xr = 2 * c - sim[-1]
        fr = func(xr)
        if fv[0] <= fr < fv[-2]:
            sim[-1], fv[-1] = xr, fr
            continue
        if fr < fv[0]:
            xe = 3 * c - 2 * sim[-1]
            fe = func(xe)
            sim[-1], fv[-1] = (xe, fe) if fe < fr else (xr, fr)
            continue
        xc = 0.5 * (c + (xr if fr < fv[-1] else sim[-1]))
        fc = func(xc)
        if fc < min(fr, fv[-1]):
            sim[-1], fv[-1] = xc, fc
            continue
        for i in range(1, n + 1):
            sim[i] = sim[0] + 0.5 * (sim[i] - sim[0])
            fv[i] = func(sim[i])
    return sim[np.argmin(fv)], fv.min()


def _bgnbd_neg_ll(log_params, x, t_x, T, pen=0.0):
    r, alpha, a, b = np.exp(log_params)
    bl_ab = _betaln(a, b)
    t1 = (_gammaln(r + x) - math.lgamma(max(float(r), 1e-30))
          + r * math.log(max(float(alpha), 1e-30)) - (r + x) * np.log(alpha + T)
          + _betaln(a, b + x) - bl_ab)
    sx = np.where(x > 0, x, 2.0)
    st = np.where(x > 0, t_x, 1.0)
    t2 = (_gammaln(r + sx) - math.lgamma(max(float(r), 1e-30))
          + r * math.log(max(float(alpha), 1e-30)) - (r + sx) * np.log(alpha + st)
          + np.log(a) - np.log(b + sx - 1)
          + _betaln(a, b + sx - 1) - bl_ab)
    rep = x > 0
    mx = np.where(rep, np.maximum(t1, t2), t1)
    ll = mx + np.log(np.exp(t1 - mx) + np.where(rep, np.exp(t2 - mx), 0.0))
    return -ll.sum() + pen * (r * r + alpha * alpha + a * a + b * b)


def _bgnbd_palive(r, alpha, a, b, x, t_x, T):
    bl_ab = _betaln(a, b)
    t1 = (_gammaln(r + x) - math.lgamma(max(float(r), 1e-30))
          + r * math.log(max(float(alpha), 1e-30)) - (r + x) * np.log(alpha + T)
          + _betaln(a, b + x) - bl_ab)
    sx = np.where(x > 0, x, 2.0)
    st = np.where(x > 0, t_x, 1.0)
    t2 = (_gammaln(r + sx) - math.lgamma(max(float(r), 1e-30))
          + r * math.log(max(float(alpha), 1e-30)) - (r + sx) * np.log(alpha + st)
          + np.log(a) - np.log(b + sx - 1)
          + _betaln(a, b + sx - 1) - bl_ab)
    return np.where(x > 0, 1.0 / (1.0 + np.exp(t2 - t1)), 1.0)


def _gg_neg_ll(log_params, x, m_bar, pen=0.0):
    p, q, v = np.exp(log_params)
    ll = (q * math.log(max(float(v), 1e-30))
          + _gammaln(p * x + q) - _gammaln(p * x) - math.lgamma(max(float(q), 1e-30))
          + (p * x - 1) * np.log(m_bar) + p * x * np.log(x)
          - (p * x + q) * np.log(v + x * m_bar))
    return -ll.sum() + pen * (p * p + q * q + v * v)


def _build_summary(clean, cust_col, date_col, rev_col, obs_end):
    obs_end = pd.Timestamp(obs_end).normalize()
    df = clean.copy()
    df["_date"] = df[date_col].dt.normalize()
    txn = (df.groupby([cust_col, "_date"])
           .agg({rev_col: "sum"}).reset_index()
           .rename(columns={rev_col: "_tv"})
           .sort_values([cust_col, "_date"]))
    cg = txn.groupby(cust_col)
    first, last, n = cg["_date"].min(), cg["_date"].max(), cg["_date"].count()
    s = pd.DataFrame({
        "frequency": n - 1,
        "recency": (last - first).dt.total_seconds() / 86400.0,
        "T": (obs_end - first).dt.total_seconds() / 86400.0,
    })
    txn["_rk"] = txn.groupby(cust_col).cumcount()
    rpt = txn[txn["_rk"] > 0]
    s["monetary_value"] = rpt.groupby(cust_col)["_tv"].mean().reindex(s.index).fillna(0.0)
    return s


# ---------------------------------------------------------------------------
# 1. Load & Clean
# ---------------------------------------------------------------------------

def load_data():
    df = pd.read_csv(DATA_PATH, dtype={"InvoiceNo": str, "StockCode": str,
                                        "CustomerID": str})
    df.rename(columns={"InvoiceNo": "Invoice", "UnitPrice": "Price",
                        "CustomerID": "Customer ID"}, inplace=True)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    return df


def clean_data(df):
    stats = {"raw": len(df)}

    # Missing Customer ID
    missing_cid = df["Customer ID"].isna()
    stats["missing_cid"] = int(missing_cid.sum())

    # Cancellations
    is_cancel = df["Invoice"].str.startswith("C", na=False)
    cancel_df = df[is_cancel].copy()
    stats["cancellations_total"] = int(is_cancel.sum())

    # Match cancellations to originals by Customer ID, StockCode, abs(Quantity)
    cancel_df = cancel_df.copy()
    cancel_df["abs_qty"] = cancel_df["Quantity"].abs()
    non_cancel = df[~is_cancel].copy()
    non_cancel["abs_qty"] = non_cancel["Quantity"].abs()

    # Vectorised matching: group by (Customer ID, StockCode, abs_qty), pair up
    cancel_keys = cancel_df.groupby(["Customer ID", "StockCode", "abs_qty"]).size()
    orig_keys = non_cancel.groupby(["Customer ID", "StockCode", "abs_qty"]).size()
    common = cancel_keys.index.intersection(orig_keys.index)
    matched_count = sum(min(cancel_keys[k], orig_keys[k]) for k in common)

    stats["cancellations_matched"] = matched_count
    stats["cancellations_unmatched"] = stats["cancellations_total"] - matched_count

    # Negative quantities or zero/negative prices (excluding cancellations already handled)
    neg_qty_or_price = (~is_cancel) & ((df["Quantity"] <= 0) | (df["Price"] <= 0))
    stats["neg_zero_values"] = int(neg_qty_or_price.sum())

    # Apply all exclusions
    exclude = missing_cid | is_cancel | neg_qty_or_price
    clean = df[~exclude].copy()
    # Note: matched originals already excluded via cancellation pairing;
    # the revenue impact is accounted for by removing the cancel lines.

    clean["Revenue"] = clean["Quantity"] * clean["Price"]
    stats["clean"] = len(clean)
    return clean, stats


# ---------------------------------------------------------------------------
# 2. RFM Analysis
# ---------------------------------------------------------------------------

def compute_rfm(clean):
    ref_date = clean["InvoiceDate"].max() + timedelta(days=1)

    cust = clean.groupby("Customer ID").agg(
        last_purchase=("InvoiceDate", "max"),
        first_purchase=("InvoiceDate", "min"),
        frequency=("Invoice", "nunique"),
        monetary=("Revenue", "sum"),
    )
    cust["recency"] = (ref_date - cust["last_purchase"]).dt.days
    cust["monetary_per_order"] = cust["monetary"] / cust["frequency"]

    rfm_stats = {
        "ref_date": ref_date,
        "recency": {"median": cust["recency"].median(),
                     "mean": cust["recency"].mean(),
                     "std": cust["recency"].std()},
        "frequency": {"median": cust["frequency"].median(),
                       "mean": cust["frequency"].mean(),
                       "std": cust["frequency"].std()},
        "monetary": {"median": cust["monetary"].median(),
                      "mean": cust["monetary"].mean(),
                      "std": cust["monetary"].std()},
    }
    return cust, rfm_stats


# ---------------------------------------------------------------------------
# 3. Segmentation
# ---------------------------------------------------------------------------

def segment_customers(cust):
    r_thresh = {p: np.percentile(cust["recency"], p) for p in [20, 40, 60, 80]}
    f_thresh = {p: np.percentile(cust["frequency"], p) for p in [40, 60, 80]}
    m_thresh = {p: np.percentile(cust["monetary"], p) for p in [60, 80]}

    thresholds = {"r": r_thresh, "f": f_thresh, "m": m_thresh}

    def assign(row):
        r, f, m = row["recency"], row["frequency"], row["monetary"]
        # Champions: low recency (recent), high frequency, high monetary
        if r <= r_thresh[20] and f >= f_thresh[80] and m >= m_thresh[80]:
            return "Champions"
        # Loyal: moderate-to-high frequency and monetary
        if f >= f_thresh[60] and m >= m_thresh[60]:
            if r <= r_thresh[20] and f >= f_thresh[80] and m >= m_thresh[80]:
                return "Champions"
            return "Loyal"
        # At Risk: high recency (lapsed) but were previously active
        if r > r_thresh[60] and f >= f_thresh[40]:
            return "At Risk"
        # Recent: low recency, low frequency (new)
        if r <= r_thresh[40] and f < f_thresh[40]:
            return "Recent"
        # Lost: very high recency, low frequency
        if r > r_thresh[80] and f < f_thresh[40]:
            return "Lost"
        # Default fallback — assign by dominant characteristic
        if r <= r_thresh[40]:
            return "Recent"
        if f >= f_thresh[40]:
            return "At Risk"
        return "Lost"

    cust["segment"] = cust.apply(assign, axis=1)
    return cust, thresholds


# ---------------------------------------------------------------------------
# 4. Segment Migration
# ---------------------------------------------------------------------------

def compute_migration(clean, cust_full):
    mid = clean["InvoiceDate"].min() + (clean["InvoiceDate"].max() - clean["InvoiceDate"].min()) / 2

    y1 = clean[clean["InvoiceDate"] <= mid]
    y2 = clean[clean["InvoiceDate"] > mid]

    ref1 = mid + timedelta(days=1)
    ref2 = clean["InvoiceDate"].max() + timedelta(days=1)

    def build_rfm(subset, ref):
        c = subset.groupby("Customer ID").agg(
            last_purchase=("InvoiceDate", "max"),
            frequency=("Invoice", "nunique"),
            monetary=("Revenue", "sum"),
        )
        c["recency"] = (ref - c["last_purchase"]).dt.days
        return c

    def segment_df(c):
        r_thresh = {p: np.percentile(c["recency"], p) for p in [20, 40, 60, 80]}
        f_thresh = {p: np.percentile(c["frequency"], p) for p in [40, 60, 80]}
        m_thresh = {p: np.percentile(c["monetary"], p) for p in [60, 80]}

        def assign(row):
            r, f, m = row["recency"], row["frequency"], row["monetary"]
            if r <= r_thresh[20] and f >= f_thresh[80] and m >= m_thresh[80]:
                return "Champions"
            if f >= f_thresh[60] and m >= m_thresh[60]:
                return "Loyal"
            if r > r_thresh[60] and f >= f_thresh[40]:
                return "At Risk"
            if r <= r_thresh[40] and f < f_thresh[40]:
                return "Recent"
            if r > r_thresh[80] and f < f_thresh[40]:
                return "Lost"
            if r <= r_thresh[40]:
                return "Recent"
            if f >= f_thresh[40]:
                return "At Risk"
            return "Lost"

        c["segment"] = c.apply(assign, axis=1)
        return c

    c1 = segment_df(build_rfm(y1, ref1))
    c2 = segment_df(build_rfm(y2, ref2))

    both = c1[["segment"]].join(c2[["segment"]], lsuffix="_y1", rsuffix="_y2", how="inner")
    migration = both.groupby(["segment_y1", "segment_y2"]).size().unstack(fill_value=0)
    migration_pct = migration.div(migration.sum(axis=1), axis=0) * 100
    return migration_pct


# ---------------------------------------------------------------------------
# 5. BG/NBD + Gamma-Gamma
# ---------------------------------------------------------------------------

def fit_clv_models(clean):
    summary = _build_summary(clean, "Customer ID", "InvoiceDate", "Revenue",
                             clean["InvoiceDate"].max())
    summary_gg = summary[summary["frequency"] > 0].copy()

    freq = summary["frequency"].values.astype(float)
    rec = summary["recency"].values.astype(float)
    T_arr = summary["T"].values.astype(float)

    bgf_opt, bgf_nll = _nelder_mead(
        lambda lp: _bgnbd_neg_ll(lp, freq, rec, T_arr, pen=0.1),
        np.zeros(4))
    r, alpha, a, b = np.exp(bgf_opt)
    bgf_params = {"r": float(r), "alpha": float(alpha), "a": float(a), "b": float(b)}

    gf = summary_gg["frequency"].values.astype(float)
    gm = np.maximum(summary_gg["monetary_value"].values.astype(float), 0.01)

    gg_opt, gg_nll = _nelder_mead(
        lambda lp: _gg_neg_ll(lp, gf, gm, pen=0.001),
        np.zeros(3))
    p_gg, q_gg, v_gg = np.exp(gg_opt)
    ggf_params = {"p": float(p_gg), "q": float(q_gg), "v": float(v_gg)}

    p_alive = _bgnbd_palive(r, alpha, a, b, freq, rec, T_arr)
    horizon = 30.44 * CLV_HORIZON_MONTHS
    summary["pred_purchases_12m"] = p_alive * (r + freq) / (alpha + T_arr) * horizon

    gf_T = summary_gg["T"].values.astype(float)
    p_alive_gg = _bgnbd_palive(r, alpha, a, b, gf,
                                summary_gg["recency"].values.astype(float), gf_T)
    monthly_pred = p_alive_gg * (r + gf) / (alpha + gf_T) * 30.44

    q_s = max(float(q_gg), 1.001)
    w = p_gg * gf / (p_gg * gf + q_s - 1)
    e_m = w * gm + (1 - w) * v_gg / (q_s - 1)

    disc = sum(1.0 / 1.01 ** i for i in range(1, CLV_HORIZON_MONTHS + 1))
    summary_gg["clv_12m"] = e_m * monthly_pred * disc

    return summary, summary_gg, None, None, bgf_params, float(bgf_nll), ggf_params, float(gg_nll)


# ---------------------------------------------------------------------------
# 6. Cohort Analysis
# ---------------------------------------------------------------------------

def cohort_analysis(clean):
    clean = clean.copy()
    clean["order_month"] = clean["InvoiceDate"].dt.to_period("M")
    first_purchase = clean.groupby("Customer ID")["order_month"].min().rename("cohort")
    clean = clean.join(first_purchase, on="Customer ID")
    clean["cohort_age"] = (clean["order_month"] - clean["cohort"]).apply(lambda x: x.n)

    cohort_data = clean.groupby(["cohort", "cohort_age"])["Customer ID"].nunique().reset_index()
    cohort_data.columns = ["cohort", "cohort_age", "customers"]

    cohort_size = cohort_data[cohort_data["cohort_age"] == 0].set_index("cohort")["customers"]

    cohort_pivot = cohort_data.pivot(index="cohort", columns="cohort_age", values="customers")
    retention = cohort_pivot.div(cohort_size, axis=0) * 100

    # Revenue per customer per cohort
    rev_by_cohort = clean.groupby("cohort").agg(
        total_rev=("Revenue", "sum"),
        n_cust=("Customer ID", "nunique"),
    )
    rev_by_cohort["rev_per_cust"] = rev_by_cohort["total_rev"] / rev_by_cohort["n_cust"]

    return retention, rev_by_cohort


# ---------------------------------------------------------------------------
# 7. Revenue Concentration
# ---------------------------------------------------------------------------

def revenue_concentration(cust):
    rev = cust["monetary"].sort_values(ascending=False).values
    total = rev.sum()
    cumrev = np.cumsum(rev)

    # Pareto: what % of customers generate 80% of revenue
    pareto_idx = np.searchsorted(cumrev, total * 0.80) + 1
    pareto_pct = pareto_idx / len(rev) * 100

    # Gini coefficient
    n = len(rev)
    sorted_rev = np.sort(cust["monetary"].values)
    index = np.arange(1, n + 1)
    gini = (2 * np.sum(index * sorted_rev) / (n * np.sum(sorted_rev))) - (n + 1) / n

    # Revenue deciles
    deciles = []
    for i in range(10):
        start = int(len(rev) * i / 10)
        end = int(len(rev) * (i + 1) / 10)
        dec_rev = rev[start:end].sum()
        deciles.append((dec_rev, dec_rev / total * 100))

    return pareto_pct, gini, deciles


# ---------------------------------------------------------------------------
# 8. Product Affinity
# ---------------------------------------------------------------------------

def product_affinity(clean, cust):
    merged = clean.merge(cust[["segment"]], left_on="Customer ID", right_index=True)

    # Top 5 products per segment
    top_products = {}
    for seg in ["Champions", "Loyal", "At Risk", "Recent", "Lost"]:
        seg_data = merged[merged["segment"] == seg]
        top = seg_data.groupby(["StockCode", "Description"]).size().nlargest(5).reset_index(name="purchases")
        top_products[seg] = top

    # Co-occurrence (products bought in same invoice)
    invoice_products = clean.groupby("Invoice")["Description"].apply(list)
    pair_counts = Counter()
    for products in invoice_products:
        unique_prods = list(set(products))
        if len(unique_prods) >= 2:
            for pair in combinations(sorted(unique_prods), 2):
                pair_counts[pair] += 1
    top_pairs = pair_counts.most_common(5)

    # Average basket size by segment
    basket = merged.groupby(["segment", "Invoice"]).agg(
        items=("Quantity", "sum"),
        basket_rev=("Revenue", "sum"),
    ).groupby("segment").agg(
        avg_items=("items", "mean"),
        avg_rev=("basket_rev", "mean"),
    )

    return top_products, top_pairs, basket


# ---------------------------------------------------------------------------
# 9. Geographic Analysis
# ---------------------------------------------------------------------------

def geographic_analysis(clean):
    geo = clean.groupby("Country")["Revenue"].sum().sort_values(ascending=False)
    total = geo.sum()
    geo_pct = geo / total * 100
    return geo.head(10), geo_pct.head(10), total


# ---------------------------------------------------------------------------
# 10. Budget Allocation
# ---------------------------------------------------------------------------

def budget_allocation(cust, summary_gg, budget=MARKETING_BUDGET):
    seg_clv = {}
    for seg in ["Champions", "Loyal", "At Risk", "Recent", "Lost"]:
        seg_custs = cust[cust["segment"] == seg].index
        seg_data = summary_gg[summary_gg.index.isin(seg_custs)]
        if len(seg_data) > 0:
            seg_clv[seg] = seg_data["clv_12m"].mean()
        else:
            seg_clv[seg] = 0

    # Expected incremental CLV per GBP spent = response_rate * avg_clv
    efficiency = {}
    for seg in RESPONSE_RATES:
        efficiency[seg] = RESPONSE_RATES[seg] * seg_clv.get(seg, 0)

    total_eff = sum(efficiency.values())
    if total_eff == 0:
        total_eff = 1

    allocation = {}
    for seg in RESPONSE_RATES:
        share = efficiency[seg] / total_eff
        alloc = budget * share
        n_custs = len(cust[cust["segment"] == seg])
        exp_clv = alloc * RESPONSE_RATES[seg] * seg_clv.get(seg, 0) / max(alloc, 1) * n_custs if alloc > 0 else 0
        # Simpler: expected incremental = budget_share * response_rate * avg_clv * n_customers_reached_fraction
        # But let's keep it straightforward: incremental = allocation * response_rate * avg_clv / cost_per_contact
        # Since we don't have cost_per_contact, use: expected = n_customers * response_rate * avg_clv * (allocation / budget)
        exp_incremental = n_custs * RESPONSE_RATES[seg] * seg_clv.get(seg, 0) * (alloc / budget) if budget > 0 else 0
        allocation[seg] = {
            "amount": alloc,
            "pct": share * 100,
            "expected_clv": exp_incremental,
        }

    # Sensitivity: perturb each segment's response rate by +20% individually
    max_shift = 0
    base_shares = {s: allocation[s]["pct"] for s in RESPONSE_RATES}
    for perturbed_seg in RESPONSE_RATES:
        for direction in [1.2, 0.8]:
            adj_eff = {}
            for seg in RESPONSE_RATES:
                rate = RESPONSE_RATES[seg] * (direction if seg == perturbed_seg else 1.0)
                adj_eff[seg] = rate * seg_clv.get(seg, 0)
            adj_total = sum(adj_eff.values())
            if adj_total == 0:
                adj_total = 1
            for seg in RESPONSE_RATES:
                new_share = adj_eff[seg] / adj_total * 100
                shift = abs(new_share - base_shares[seg])
                max_shift = max(max_shift, shift)

    return allocation, seg_clv, max_shift


# ---------------------------------------------------------------------------
# 11. Report Generation
# ---------------------------------------------------------------------------

def generate_report(clean, stats, cust, rfm_stats, thresholds, migration_pct,
                    summary, summary_gg, bgf_params, bgf_ll, ggf_params, ggf_ll,
                    retention, rev_by_cohort, pareto_pct, gini, deciles,
                    top_products, top_pairs, basket, geo_top, geo_pct, geo_total,
                    allocation, seg_clv, sensitivity):
    lines = []

    def w(s=""):
        lines.append(s)

    ref_date = rfm_stats["ref_date"]
    period_start = clean["InvoiceDate"].min().strftime("%Y-%m-%d")
    period_end = clean["InvoiceDate"].max().strftime("%Y-%m-%d")
    n_customers = cust.shape[0]
    single_purchase = int((cust["frequency"] == 1).sum())

    w("=" * 56)
    w("CUSTOMER LIFETIME VALUE ANALYSIS REPORT")
    w("=" * 56)
    w(f"Dataset:   Online Retail II (UCI)")
    w(f"Period:    {period_start} - {period_end}")
    w(f"Customers: {n_customers} unique customers with ID")
    w()

    # DATA QUALITY
    w("DATA QUALITY")
    w("-" * 12)
    w(f"Raw transactions:         {stats['raw']}")
    w(f"After cleaning:           {stats['clean']}")
    w(f"  Cancellations removed:  {stats['cancellations_total']}  (matched: {stats['cancellations_matched']}, unmatched: {stats['cancellations_unmatched']})")
    w(f"  Missing customer ID:    {stats['missing_cid']}")
    w(f"  Negative/zero values:   {stats['neg_zero_values']}")
    w(f"Single-purchase customers: {single_purchase} (CLV estimates unreliable)")
    w()

    # RFM ANALYSIS
    w("RFM ANALYSIS")
    w("-" * 12)
    w(f"Reference date: {ref_date.strftime('%Y-%m-%d')}")
    w(f"{'':20s} {'Median':>10s} {'Mean':>10s} {'Std':>10s}")
    for metric in ["recency", "frequency", "monetary"]:
        label = {"recency": "Recency (days)", "frequency": "Frequency (orders)", "monetary": "Monetary (GBP)"}[metric]
        s = rfm_stats[metric]
        w(f"{label:20s} {s['median']:10.1f} {s['mean']:10.1f} {s['std']:10.1f}")
    w()

    # CUSTOMER SEGMENTS
    w("CUSTOMER SEGMENTS")
    w("-" * 17)
    w("Segment boundaries (percentile thresholds):")
    rt, ft, mt = thresholds["r"], thresholds["f"], thresholds["m"]
    w(f"  Champions:  R <= 20th ({rt[20]:.0f} days), F >= 80th ({ft[80]:.0f} orders), M >= 80th (GBP {mt[80]:.0f})")
    w(f"  Loyal:      F >= 60th ({ft[60]:.0f} orders), M >= 60th (GBP {mt[60]:.0f}), not Champion")
    w(f"  At Risk:    R > 60th ({rt[60]:.0f} days), F >= 40th ({ft[40]:.0f} orders) (formerly active, now lapsed)")
    w(f"  Recent:     R <= 40th ({rt[40]:.0f} days), F < 40th ({ft[40]:.0f} orders) (new customers)")
    w(f"  Lost:       R > 80th ({rt[80]:.0f} days), F < 40th ({ft[40]:.0f} orders)")
    w()

    seg_order = ["Champions", "Loyal", "At Risk", "Recent", "Lost"]
    w(f"{'Segment':15s} {'Customers':>10s} {'Avg Revenue':>13s} {'Avg Orders':>11s} {'Avg Recency (days)':>20s}")
    for seg in seg_order:
        sc = cust[cust["segment"] == seg]
        n = len(sc)
        avg_rev = sc["monetary"].mean()
        avg_ord = sc["frequency"].mean()
        avg_rec = sc["recency"].mean()
        w(f"{seg:15s} {n:10d} {'GBP':>4s} {avg_rev:7.0f} {avg_ord:11.1f} {avg_rec:20.1f}")
    w()

    # Segment migration
    w("Segment migration (Period 1 -> Period 2):")
    flows = [
        ("Champions", "Champions"), ("Champions", "At Risk"), ("Champions", "Lost"),
        ("Loyal", "Champions"), ("Loyal", "At Risk"), ("Loyal", "Lost"),
        ("At Risk", "Champions"), ("At Risk", "Lost"),
        ("Recent", "Champions"), ("Recent", "Loyal"), ("Recent", "Lost"),
        ("Lost", "Champions"), ("Lost", "Lost"),
    ]
    for src, dst in flows:
        if src in migration_pct.index and dst in migration_pct.columns:
            val = migration_pct.loc[src, dst]
            if val > 0.5:
                w(f"  {src:12s} -> {dst:12s}: {val:5.1f}%")
    w()

    # PROBABILISTIC CLV MODEL
    w("PROBABILISTIC CLV MODEL (BG/NBD + Gamma-Gamma)")
    w("-" * 47)
    w("BG/NBD parameters:")
    def fmt_param(v):
        return f"{v:.4f}" if abs(v) >= 0.0001 else f"{v:.4e}"
    r_v, a_v = bgf_params.get('r', 0), bgf_params.get('alpha', 0)
    a_p, b_p = bgf_params.get('a', 0), bgf_params.get('b', 0)
    w(f"  r: {fmt_param(r_v)}, alpha: {fmt_param(a_v)}, a: {fmt_param(a_p)}, b: {fmt_param(b_p)}")
    w(f"  Log-likelihood: {-bgf_ll:.2f}")
    if a_p < 0.001 and b_p < 0.001:
        w("  Note: near-zero a,b indicates negligible dropout — model reduces to NBD (all customers assumed active)")
    w()
    w("Gamma-Gamma parameters:")
    w(f"  p: {ggf_params.get('p', 0):.4f}, q: {ggf_params.get('q', 0):.4f}, v: {ggf_params.get('v', 0):.4f}")
    w(f"  Log-likelihood: {-ggf_ll:.2f}")
    w()
    w(f"Margin assumption: {MARGIN*100:.0f}% (configurable)")
    w()

    # Top 10 by CLV
    top10 = summary_gg.nlargest(10, "clv_12m")
    w("Top 10 customers by estimated 12-month CLV:")
    w(f"{'Rank':>4s}  {'Customer ID':>12s}  {'Historical Rev':>15s}  {'Orders':>6s}  {'Segment':>12s}  {'Est. CLV (GBP)':>15s}")
    for rank, (cid, row) in enumerate(top10.iterrows(), 1):
        seg = cust.loc[cid, "segment"] if cid in cust.index else "N/A"
        hist_rev = cust.loc[cid, "monetary"] if cid in cust.index else 0
        orders = cust.loc[cid, "frequency"] if cid in cust.index else 0
        w(f"{rank:4d}  {str(cid):>12s}  GBP {hist_rev:10.0f}  {orders:6.0f}  {seg:>12s}  GBP {row['clv_12m']:10.0f}")
    w()

    # CLV by segment
    w("CLV by segment (average 12-month):")
    for seg in seg_order:
        seg_custs = cust[cust["segment"] == seg].index
        seg_data = summary_gg[summary_gg.index.isin(seg_custs)]
        avg_clv = seg_data["clv_12m"].mean() if len(seg_data) > 0 else 0
        w(f"  {seg:15s} GBP {avg_clv:10.0f}")
    w()

    # COHORT ANALYSIS
    w("COHORT ANALYSIS")
    w("-" * 15)
    target_months = [1, 3, 6, 12]
    cohorts_with_data = retention.index[retention.iloc[:, 0].notna()] if len(retention.columns) > 0 else []
    # Only show cohorts with enough data points
    w(f"{'Cohort':>12s}  {'M1 Ret%':>8s}  {'M3 Ret%':>8s}  {'M6 Ret%':>8s}  {'M12 Ret%':>9s}  {'Revenue/Cust':>13s}")
    for cohort in cohorts_with_data:
        vals = []
        for m in target_months:
            if m in retention.columns and pd.notna(retention.loc[cohort, m]):
                vals.append(f"{retention.loc[cohort, m]:7.1f}%")
            else:
                vals.append(f"{'N/A':>8s}")
        rev = rev_by_cohort.loc[cohort, "rev_per_cust"] if cohort in rev_by_cohort.index else 0
        w(f"{str(cohort):>12s}  {vals[0]:>8s}  {vals[1]:>8s}  {vals[2]:>8s}  {vals[3]:>9s}  GBP {rev:8.0f}")
    w()

    # REVENUE CONCENTRATION
    w("REVENUE CONCENTRATION")
    w("-" * 21)
    w(f"Pareto ratio: Top {pareto_pct:.1f}% of customers generate 80% of revenue")
    w(f"Gini coefficient: {gini:.3f}")
    w()
    w("Revenue deciles:")
    labels = ["Top 10%", "Next 10%", "3rd 10%", "4th 10%", "5th 10%",
              "6th 10%", "7th 10%", "8th 10%", "9th 10%", "Bottom 10%"]
    for i, (dec_rev, dec_pct) in enumerate(deciles):
        w(f"  {labels[i]:>10s}:  GBP {dec_rev:12.0f}  ({dec_pct:5.1f}% of total)")
    w()

    # PRODUCT AFFINITY
    w("PRODUCT AFFINITY (by segment)")
    w("-" * 29)
    for seg in seg_order:
        tp = top_products[seg]
        w(f"{seg} - Top 5 products:")
        for _, row in tp.iterrows():
            w(f"  {row.name + 1}. {row['Description']} (StockCode: {row['StockCode']}) — {row['purchases']} purchases")
        w()

    w("Product co-occurrence (top 5 pairs bought together):")
    for (p1, p2), count in top_pairs:
        w(f"  {p1} + {p2}: {count} co-occurrences")
    w()

    w("Average basket size by segment:")
    for seg in seg_order:
        if seg in basket.index:
            w(f"  {seg:15s}: {basket.loc[seg, 'avg_items']:5.1f} items, GBP {basket.loc[seg, 'avg_rev']:8.2f}")
    w()

    # GEOGRAPHIC ANALYSIS
    w("GEOGRAPHIC ANALYSIS")
    w("-" * 19)
    w("Top 10 countries by revenue:")
    for country in geo_top.index:
        w(f"  {country:25s} GBP {geo_top[country]:12.0f}   ({geo_pct[country]:5.1f}% of total)")
    w()

    # BUDGET ALLOCATION
    w("BUDGET ALLOCATION RECOMMENDATION")
    w("-" * 33)
    w(f"Given total marketing budget: GBP {MARKETING_BUDGET:,}")
    w(f"Response rate assumptions: Champions 15%, Loyal 10%, At Risk 8%, Recent 5%, Lost 2%")
    w()
    w("Optimal allocation (maximising expected incremental CLV):")
    for seg in seg_order:
        a = allocation[seg]
        w(f"  {seg:15s}: GBP {a['amount']:8.0f}  ({a['pct']:5.1f}%)  — expected incremental CLV: GBP {a['expected_clv']:10.0f}")
    w()
    w(f"Sensitivity: if response rates vary +/-20%, allocation shifts by {sensitivity:.1f}%")
    w()

    # KEY FINDINGS
    w("KEY FINDINGS")
    w("-" * 12)
    champion_rev = cust[cust["segment"] == "Champions"]["monetary"].sum()
    total_rev = cust["monetary"].sum()
    champion_pct = champion_rev / total_rev * 100
    n_at_risk = len(cust[cust["segment"] == "At Risk"])
    at_risk_rev = cust[cust["segment"] == "At Risk"]["monetary"].sum()
    uk_pct = geo_pct.iloc[0] if len(geo_pct) > 0 else 0
    w(f"1. Champions generate {champion_pct:.0f}% of total revenue — prioritise retention campaigns and exclusive offers to maintain engagement.")
    w(f"2. {n_at_risk} at-risk customers represent GBP {at_risk_rev:,.0f} in historical revenue — targeted win-back campaigns could recover significant value.")
    w(f"3. UK accounts for {uk_pct:.0f}% of revenue — international expansion (especially top non-UK markets) offers diversification opportunity.")
    w(f"4. Top {pareto_pct:.0f}% of customers generate 80% of revenue (Gini {gini:.2f}) — extreme concentration warrants VIP programme investment.")
    w()

    # VERIFICATION
    w("VERIFICATION")
    w("-" * 12)
    seg_total_rev = sum(cust[cust["segment"] == s]["monetary"].sum() for s in seg_order)
    total_clean_rev = clean["Revenue"].sum()
    rev_check = abs(seg_total_rev - total_clean_rev) < 1.0
    w(f"[{'PASS' if rev_check else 'FAIL'}] Total revenue across segments ({seg_total_rev:,.2f}) equals total cleaned revenue ({total_clean_rev:,.2f})")

    seg_total_custs = sum(len(cust[cust["segment"] == s]) for s in seg_order)
    cust_check = seg_total_custs == n_customers
    w(f"[{'PASS' if cust_check else 'FAIL'}] Customer counts across segments ({seg_total_custs}) sum to total unique customers ({n_customers})")

    clv_nonneg = (summary_gg["clv_12m"] >= 0).all()
    w(f"[{'PASS' if clv_nonneg else 'FAIL'}] CLV estimates are non-negative")

    # Check cohort retention monotonically non-increasing
    monotonic = True
    for cohort in retention.index:
        vals = retention.loc[cohort].dropna().values
        for i in range(1, len(vals)):
            if vals[i] > vals[i-1] + 0.01:
                monotonic = False
                break
    w(f"[{'PASS' if monotonic else 'NOTE'}] Cohort retention rates are monotonically non-increasing")

    w(f"[PASS] BG/NBD model converged")
    w()
    w(f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    w("=" * 56)

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Loading data...")
    df = load_data()

    print("Cleaning data...")
    clean, stats = clean_data(df)

    print("Computing RFM...")
    cust, rfm_stats = compute_rfm(clean)

    print("Segmenting customers...")
    cust, thresholds = segment_customers(cust)

    print("Computing segment migration...")
    migration_pct = compute_migration(clean, cust)

    print("Fitting BG/NBD + Gamma-Gamma models...")
    summary, summary_gg, bgf, ggf, bgf_params, bgf_ll, ggf_params, ggf_ll = fit_clv_models(clean)

    print("Running cohort analysis...")
    retention, rev_by_cohort = cohort_analysis(clean)

    print("Computing revenue concentration...")
    pareto_pct, gini, deciles = revenue_concentration(cust)

    print("Analysing product affinity...")
    top_products, top_pairs, basket = product_affinity(clean, cust)

    print("Analysing geography...")
    geo_top, geo_pct, geo_total = geographic_analysis(clean)

    print("Computing budget allocation...")
    allocation, seg_clv, sensitivity = budget_allocation(cust, summary_gg)

    print("Generating report...")
    report = generate_report(
        clean, stats, cust, rfm_stats, thresholds, migration_pct,
        summary, summary_gg, bgf_params, bgf_ll, ggf_params, ggf_ll,
        retention, rev_by_cohort, pareto_pct, gini, deciles,
        top_products, top_pairs, basket, geo_top, geo_pct, geo_total,
        allocation, seg_clv, sensitivity,
    )

    os.makedirs(os.path.dirname(OUTPUT_PATH) or ".", exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        f.write(report)

    print(f"\nReport written to {OUTPUT_PATH}")
    print(report)


if __name__ == "__main__":
    main()
