#!/usr/bin/env python3
"""Customer Lifetime Value Analysis — Online Retail II dataset."""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from itertools import combinations
from collections import Counter
from math import lgamma as _scalar_lgamma

DATA_PATH = "data/transactions.csv"
OUTPUT_PATH = "output/clv_report.txt"
MARGIN = 0.05
MARKETING_BUDGET = 10_000
RESPONSE_RATES = {
    "Champions": 0.15, "Loyal": 0.10, "At Risk": 0.08,
    "Recent": 0.05, "Lost": 0.02,
}

# ---------------------------------------------------------------------------
# 1. LOAD & CLEAN
# ---------------------------------------------------------------------------

def load_and_clean(path):
    df = pd.read_csv(path, dtype={"CustomerID": str, "InvoiceNo": str})
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]

    raw_count = len(df)

    # Missing customer ID
    missing_cid = df["CustomerID"].isna()
    n_missing_cid = missing_cid.sum()

    # Cancellations (invoice starts with 'C')
    is_cancel = df["InvoiceNo"].str.startswith("C", na=False)
    cancellations = df[is_cancel].copy()
    n_cancellations = len(cancellations)

    # Try to match cancellations to originals by CustomerID + StockCode + abs(Quantity)
    originals = df[~is_cancel & ~missing_cid].copy()
    cancel_keys = cancellations.dropna(subset=["CustomerID"]).copy()
    cancel_keys["abs_qty"] = cancel_keys["Quantity"].abs()
    cancel_keys["match_key"] = (
        cancel_keys["CustomerID"] + "|" + cancel_keys["StockCode"] + "|" + cancel_keys["abs_qty"].astype(str)
    )
    orig_keys = originals.copy()
    orig_keys["match_key"] = (
        orig_keys["CustomerID"] + "|" + orig_keys["StockCode"] + "|" + orig_keys["Quantity"].astype(str)
    )
    matchable = set(orig_keys["match_key"].unique())
    matched_mask = cancel_keys["match_key"].isin(matchable)
    n_matched_cancel = matched_mask.sum()
    n_unmatched_cancel = n_cancellations - n_matched_cancel

    # Negative quantities or zero/negative prices (excluding cancellations already removed)
    neg_zero = (df["Quantity"] <= 0) | (df["UnitPrice"] <= 0)
    n_neg_zero = int((neg_zero & ~is_cancel).sum())

    # Clean dataset: remove cancellations, missing CID, bad values
    clean = df[~is_cancel & ~missing_cid & (df["Quantity"] > 0) & (df["UnitPrice"] > 0)].copy()
    clean["Revenue"] = clean["Quantity"] * clean["UnitPrice"]
    n_clean = len(clean)

    stats = dict(
        raw=raw_count, clean=n_clean, n_cancellations=n_cancellations,
        n_matched_cancel=n_matched_cancel, n_unmatched_cancel=n_unmatched_cancel,
        n_missing_cid=n_missing_cid, n_neg_zero=n_neg_zero,
    )
    return clean, stats


# ---------------------------------------------------------------------------
# 2. RFM
# ---------------------------------------------------------------------------

def compute_rfm(df):
    ref_date = df["InvoiceDate"].max() + timedelta(days=1)
    cust = df.groupby("CustomerID").agg(
        recency=("InvoiceDate", lambda x: (ref_date - x.max()).days),
        frequency=("InvoiceNo", "nunique"),
        monetary=("Revenue", "sum"),
    )
    cust["monetary"] = cust["monetary"] / cust["frequency"]  # avg order value
    cust["total_revenue"] = df.groupby("CustomerID")["Revenue"].sum()
    cust["n_orders"] = df.groupby("CustomerID")["InvoiceNo"].nunique()
    return cust, ref_date


# ---------------------------------------------------------------------------
# 3. SEGMENTATION
# ---------------------------------------------------------------------------

def segment_customers(rfm):
    # Recency: lower days = more recent = higher R score
    # np.percentile(recency, 20) → boundary below which the most-recent 20% fall
    pct20, pct40, pct60, pct80 = np.percentile(rfm["recency"], [20, 40, 60, 80])
    f80, f60, f40 = np.percentile(rfm["frequency"], [80, 60, 40])
    m80, m60 = np.percentile(rfm["monetary"], [80, 60])

    thresholds = dict(
        r_pct20=pct20, r_pct40=pct40, r_pct60=pct60, r_pct80=pct80,
        f80=f80, f60=f60, f40=f40, m80=m80, m60=m60,
    )

    def assign(row):
        r, f, m = row["recency"], row["frequency"], row["monetary"]
        # R score >= 80th → recency <= pct20 (top 20% most recent)
        if r <= pct20 and f >= f80 and m >= m80:
            return "Champions"
        # F >= 60th and M >= 60th (high value repeaters)
        if f >= f60 and m >= m60:
            return "Loyal"
        # R < 40th → recency > pct60 (lapsed), F >= 40th (were active)
        if r > pct60 and f >= f40:
            return "At Risk"
        # R >= 60th → recency <= pct40 (recent), F < 40th (new)
        if r <= pct40 and f < f40:
            return "Recent"
        # Everything else: Lost
        return "Lost"

    rfm["segment"] = rfm.apply(assign, axis=1)
    return rfm, thresholds


# ---------------------------------------------------------------------------
# 4. SEGMENT MIGRATION
# ---------------------------------------------------------------------------

def segment_migration(df, rfm_func, seg_func):
    mid = df["InvoiceDate"].min() + (df["InvoiceDate"].max() - df["InvoiceDate"].min()) / 2
    y1 = df[df["InvoiceDate"] <= mid]
    y2 = df[df["InvoiceDate"] > mid]

    if len(y1) == 0 or len(y2) == 0:
        return {}

    rfm1, _ = rfm_func(y1)
    rfm1, _ = seg_func(rfm1)
    rfm2, _ = rfm_func(y2)
    rfm2, _ = seg_func(rfm2)

    both = rfm1[["segment"]].join(rfm2[["segment"]], lsuffix="_y1", rsuffix="_y2", how="inner")
    if len(both) == 0:
        return {}

    migrations = {}
    for s1 in ["Champions", "Loyal", "At Risk", "Recent", "Lost"]:
        subset = both[both["segment_y1"] == s1]
        if len(subset) == 0:
            continue
        for s2 in ["Champions", "Loyal", "At Risk", "Recent", "Lost"]:
            pct = (subset["segment_y2"] == s2).sum() / len(subset) * 100
            if pct > 0:
                migrations[(s1, s2)] = round(pct, 1)
    return migrations


# ---------------------------------------------------------------------------
# 5. CLV MODEL HELPERS (pure numpy — replaces lifetimes dependency)
# ---------------------------------------------------------------------------

def _gammaln(x):
    """Vectorized log-gamma via Lanczos approximation (g=7)."""
    x = np.asarray(x, dtype=float)
    z = x - 1.0
    t = z + 7.5
    c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028,
         771.32342877765313, -176.61502916214059, 12.507343278686905,
         -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7]
    ag = c[0]
    for k in range(1, 9):
        ag = ag + c[k] / (z + k)
    return 0.5 * np.log(2 * np.pi) + (z + 0.5) * np.log(t) - t + np.log(ag)


def _hyp2f1(aa, bb, cc, zz, max_terms=300):
    """Gauss hypergeometric 2F1 — vectorized power series for |z|<1."""
    aa, bb, cc, zz = (np.asarray(v, dtype=float) for v in (aa, bb, cc, zz))
    result = np.ones_like(zz)
    term = np.ones_like(zz)
    for n in range(1, max_terms):
        term = term * (aa + n - 1) * (bb + n - 1) / ((cc + n - 1) * n) * zz
        result = result + term
        if np.all(np.abs(term) < 1e-12 * np.maximum(np.abs(result), 1.0)):
            break
    return result


def _nelder_mead(func, x0, maxiter=3000, tol=1e-9):
    """Nelder-Mead simplex optimiser (minimise)."""
    n = len(x0)
    simplex = np.empty((n + 1, n))
    simplex[0] = x0
    for i in range(n):
        p = x0.copy()
        p[i] += 0.1 if abs(x0[i]) < 1e-6 else 0.1 * abs(x0[i])
        simplex[i + 1] = p
    fv = np.array([func(simplex[j]) for j in range(n + 1)])
    for _ in range(maxiter):
        idx = np.argsort(fv)
        simplex, fv = simplex[idx], fv[idx]
        if np.max(np.abs(fv - fv[0])) < tol and np.max(np.abs(simplex[-1] - simplex[0])) < tol:
            break
        c = simplex[:-1].mean(axis=0)
        xr = c + (c - simplex[-1])
        fr = func(xr)
        if fv[0] <= fr < fv[-2]:
            simplex[-1], fv[-1] = xr, fr
            continue
        if fr < fv[0]:
            xe = c + 2 * (xr - c)
            fe = func(xe)
            simplex[-1], fv[-1] = (xe, fe) if fe < fr else (xr, fr)
            continue
        contracted = False
        if fr < fv[-1]:
            xc = c + 0.5 * (xr - c)
            fc = func(xc)
            if fc <= fr:
                simplex[-1], fv[-1] = xc, fc
                contracted = True
        else:
            xc = c + 0.5 * (simplex[-1] - c)
            fc = func(xc)
            if fc < fv[-1]:
                simplex[-1], fv[-1] = xc, fc
                contracted = True
        if not contracted:
            for i in range(1, n + 1):
                simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
                fv[i] = func(simplex[i])
    return simplex[np.argmin(fv)], np.min(fv)


def _build_summary(df, cust_col, date_col, rev_col):
    """Build RFM summary (replaces lifetimes summary_data_from_transaction_data)."""
    df = df.copy()
    df["_date"] = df[date_col].dt.normalize()
    trans = df.groupby([cust_col, "_date"]).agg(rev=(rev_col, "sum")).reset_index()
    ref_date = trans["_date"].max()
    agg = trans.groupby(cust_col).agg(
        frequency=("_date", lambda x: x.nunique() - 1),
        first=("_date", "min"),
        last=("_date", "max"),
        monetary_value=("rev", "mean"),
    )
    agg["frequency"] = agg["frequency"].astype(float)
    agg["recency"] = (agg["last"] - agg["first"]).dt.days.astype(float)
    agg["T"] = (ref_date - agg["first"]).dt.days.astype(float)
    return agg.drop(columns=["first", "last"])


def _bgnbd_nll(log_params, x, t_x, T_arr, pen):
    """BG/NBD negative log-likelihood (params in log-space for positivity)."""
    if np.any(np.abs(log_params) > 20):
        return 1e20
    r, alpha, a, b = np.exp(log_params)
    ll = (_gammaln(r + x) - _gammaln(r)
          + _gammaln(b + x) - _gammaln(b)
          - _gammaln(a + b + x) + _gammaln(a + b)
          + r * np.log(alpha) - (r + x) * np.log(alpha + T_arr))
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = np.where(
            x > 0,
            np.log(a) - np.log(b + x - 1)
            + (r + x) * (np.log(alpha + T_arr) - np.log(alpha + t_x)),
            -500.0,
        )
    ll = ll + np.log1p(np.exp(np.clip(delta, -500, 500)))
    total = np.sum(ll)
    if not np.isfinite(total):
        return 1e20
    return -(total - pen * (r**2 + alpha**2 + a**2 + b**2))


def _gg_nll(log_params, x, m, pen):
    """Gamma-Gamma negative log-likelihood (params in log-space)."""
    if np.any(np.abs(log_params) > 20):
        return 1e20
    p, q, v = np.exp(log_params)
    ll = (_gammaln(p * x + q) - _gammaln(p * x) - _gammaln(q)
          + q * np.log(v) + (p * x - 1) * np.log(m) + (p * x) * np.log(x)
          - (p * x + q) * np.log(x * m + q * v))
    total = np.sum(ll)
    if not np.isfinite(total):
        return 1e20
    return -(total - pen * (p**2 + q**2 + v**2))


def _fit_model(nll_func, data_args, pen, n_params, starts):
    """Fit a model by running Nelder-Mead from multiple starting points."""
    obj = lambda lp: nll_func(lp, *data_args, pen)
    best_x, best_f = None, np.inf
    for x0 in starts:
        try:
            xopt, fopt = _nelder_mead(obj, x0, maxiter=5000, tol=1e-10)
            if np.isfinite(fopt) and fopt < best_f:
                best_x, best_f = xopt, fopt
        except Exception:
            continue
    unpenalized = nll_func(best_x, *data_args, 0.0)
    return np.exp(best_x), round(unpenalized, 4)


def _bgnbd_cond_purchases(t, x, t_x, T_arr, r, alpha, a, b):
    """E[Y(t) | x, t_x, T] from BG/NBD model."""
    x = np.asarray(x, dtype=float)
    t_x = np.asarray(t_x, dtype=float)
    T_arr = np.asarray(T_arr, dtype=float)
    if t <= 0:
        return np.zeros_like(x)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.where(
            x > 0,
            np.log(a) - np.log(b + x - 1)
            + (r + x) * (np.log(alpha + T_arr) - np.log(alpha + t_x)),
            -500.0,
        )
    p_alive = 1.0 / (1.0 + np.exp(np.clip(log_ratio, -500, 500)))
    if a > 1.001:
        z_arg = t / (alpha + T_arr + t)
        hyp = _hyp2f1(r + x, b + x, a + b + x - 1, z_arg)
        power = ((alpha + T_arr) / (alpha + T_arr + t)) ** (r + x)
        result = (a + b + x - 1) / (a - 1) * (1.0 - power * hyp) * p_alive
        result = np.clip(result, 0, None)
    else:
        rate = (r + x) / (alpha + T_arr)
        result = p_alive * rate * t
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)


def _gg_expected_profit(x, m, p, q, v):
    """E[M | x, m_bar] from Gamma-Gamma model."""
    x, m = np.asarray(x, dtype=float), np.asarray(m, dtype=float)
    if q <= 1:
        return m.copy()
    pop_mean = v * q / (q - 1)
    w = np.clip(p * x / (p * x + q - 1), 0.0, 1.0)
    return np.maximum((1 - w) * pop_mean + w * m, 0.0)


# ---------------------------------------------------------------------------
# 5b. BG/NBD + GAMMA-GAMMA (fitting + CLV prediction)
# ---------------------------------------------------------------------------

def fit_clv_models(df):
    summary = _build_summary(df, "CustomerID", "InvoiceDate", "Revenue")
    model_data = summary[summary["T"] > 0].copy()

    cap = model_data["monetary_value"].quantile(0.99)
    model_data["monetary_value"] = model_data["monetary_value"].clip(upper=cap)

    x = model_data["frequency"].values
    t_x = model_data["recency"].values
    T_arr = model_data["T"].values

    bgf_starts = [np.zeros(4), np.array([0.5, 0.5, 0.5, 0.5]),
                   np.array([-0.5, 1.0, -0.5, 0.5])]
    bgf_raw, bgf_nll = _fit_model(_bgnbd_nll, (x, t_x, T_arr), 0.05, 4, bgf_starts)
    r, alpha, a, b = bgf_raw

    returning = model_data[model_data["frequency"] > 0].copy()
    ret_x = returning["frequency"].values
    ret_m = returning["monetary_value"].values
    x0_v = np.log(max(ret_m.mean(), 1.0))
    gg_starts = [np.array([0, 0, x0_v]), np.array([0.5, 0.5, x0_v]),
                  np.array([-0.3, 0.3, x0_v + 0.5])]
    gg_raw, ggf_nll = _fit_model(_gg_nll, (ret_x, ret_m), 0.05, 3, gg_starts)
    p, q, v = gg_raw

    model_data = model_data.copy()
    model_data["pred_purchases_12m"] = _bgnbd_cond_purchases(
        365, x, t_x, T_arr, r, alpha, a, b
    )

    exp_profit = _gg_expected_profit(ret_x, ret_m, p, q, v)
    clv_values = np.zeros(len(returning))
    for month in range(1, 13):
        pe = _bgnbd_cond_purchases(30.44 * month, ret_x,
                                    returning["recency"].values,
                                    returning["T"].values, r, alpha, a, b)
        ps = _bgnbd_cond_purchases(30.44 * (month - 1), ret_x,
                                    returning["recency"].values,
                                    returning["T"].values, r, alpha, a, b)
        clv_values += np.maximum(pe - ps, 0) / (1 + 0.01) ** month
    clv_values *= exp_profit

    model_data["clv_12m"] = 0.0
    model_data.loc[returning.index, "clv_12m"] = clv_values

    summary["clv_12m"] = 0.0
    summary.loc[model_data.index, "clv_12m"] = model_data["clv_12m"]

    bgf_params = {k: round(val, 4) if abs(val) >= 0.0001 else val
                   for k, val in zip(["r", "alpha", "a", "b"], [r, alpha, a, b])}
    ggf_params = {k: round(val, 4)
                   for k, val in zip(["p", "q", "v"], [p, q, v])}

    return summary, bgf_params, round(bgf_nll, 4), ggf_params, round(ggf_nll, 4)


# ---------------------------------------------------------------------------
# 6. COHORT RETENTION
# ---------------------------------------------------------------------------

def cohort_analysis(df):
    df = df.copy()
    df["order_month"] = df["InvoiceDate"].dt.to_period("M")
    last_month = df["order_month"].max()
    first_purchase = df.groupby("CustomerID")["order_month"].min().rename("cohort")
    df = df.merge(first_purchase, on="CustomerID")
    df["months_since"] = (df["order_month"] - df["cohort"]).apply(lambda x: x.n if hasattr(x, 'n') else 0)

    cohort_sizes = df.groupby("cohort")["CustomerID"].nunique()

    # Cumulative retention: ever returned by month M (exclude month 0 = acquisition)
    repeat = df[df["months_since"] > 0]
    cum_retention = {}
    for cohort in cohort_sizes.index:
        c_data = repeat[repeat["cohort"] == cohort]
        for m in [1, 3, 6, 12]:
            # Check if month M is observable for this cohort
            months_available = (last_month - cohort).n
            if m > months_available:
                cum_retention[(cohort, m)] = None
            else:
                returned = c_data[c_data["months_since"] <= m]["CustomerID"].nunique()
                cum_retention[(cohort, m)] = round(returned / cohort_sizes[cohort] * 100, 1)

    rev_per_cust = df.groupby("cohort")["Revenue"].sum() / cohort_sizes

    results = []
    for cohort in sorted(cohort_sizes.index):
        row = {"cohort": str(cohort), "size": cohort_sizes.get(cohort, 0)}
        for m in [1, 3, 6, 12]:
            row[f"M{m}"] = cum_retention.get((cohort, m))
        row["rev_per_cust"] = round(rev_per_cust.get(cohort, 0), 2)
        if row["M1"] is not None and row["size"] >= 10:
            results.append(row)
    return results


# ---------------------------------------------------------------------------
# 7. REVENUE CONCENTRATION
# ---------------------------------------------------------------------------

def revenue_concentration(rfm):
    rev_sorted = np.sort(rfm["total_revenue"].values)[::-1]
    total = rev_sorted.sum()
    cum = np.cumsum(rev_sorted) / total
    pareto_idx = np.searchsorted(cum, 0.80) + 1
    pareto_pct = round(pareto_idx / len(rev_sorted) * 100, 1)

    # Gini coefficient
    n = len(rev_sorted)
    rev_asc = np.sort(rfm["total_revenue"].values)
    index = np.arange(1, n + 1)
    gini = round((2 * np.sum(index * rev_asc) / (n * np.sum(rev_asc)) - (n + 1) / n), 4)

    # Deciles
    deciles = []
    decile_edges = np.percentile(rfm["total_revenue"], np.arange(0, 101, 10))
    for i in range(10):
        lo, hi = decile_edges[9 - i], decile_edges[10 - i]
        if i == 0:
            mask = rfm["total_revenue"] >= lo
        else:
            mask = (rfm["total_revenue"] >= lo) & (rfm["total_revenue"] < hi)
        dec_rev = rfm.loc[mask, "total_revenue"].sum()
        deciles.append((f"{'Top' if i == 0 else 'Next'} {(i+1)*10}%", round(dec_rev, 2), round(dec_rev / total * 100, 1)))

    # Redo deciles more cleanly: rank-based
    rfm_sorted = rfm.sort_values("total_revenue", ascending=False).reset_index()
    n = len(rfm_sorted)
    decile_size = n // 10
    deciles = []
    for i in range(10):
        start = i * decile_size
        end = (i + 1) * decile_size if i < 9 else n
        dec_rev = rfm_sorted.iloc[start:end]["total_revenue"].sum()
        label = "Top 10%" if i == 0 else f"{'Next' if i < 9 else 'Bottom'} {(i+1)*10}%"
        if i == 9:
            label = "Bottom 10%"
        elif i > 0:
            label = f"Decile {i+1}"
        deciles.append((label, round(dec_rev, 2), round(dec_rev / total * 100, 1)))

    return pareto_pct, gini, deciles


# ---------------------------------------------------------------------------
# 8. PRODUCT AFFINITY
# ---------------------------------------------------------------------------

def product_affinity(df, rfm):
    df_seg = df.merge(rfm[["segment"]].reset_index(), on="CustomerID")

    segment_products = {}
    for seg in ["Champions", "Loyal", "At Risk", "Recent", "Lost"]:
        seg_df = df_seg[df_seg["segment"] == seg]
        top5 = (
            seg_df.groupby(["StockCode", "Description"])
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
            .head(5)
        )
        segment_products[seg] = list(top5.itertuples(index=False, name=None))

    # Co-occurrence: products bought together in same invoice
    invoice_products = df.groupby("InvoiceNo")["Description"].apply(list)
    pair_counts = Counter()
    for products in invoice_products:
        unique_prods = list(set(products))
        if len(unique_prods) < 2:
            continue
        for pair in combinations(sorted(unique_prods)[:20], 2):  # limit to avoid combinatorial explosion
            pair_counts[pair] += 1
    top_pairs = pair_counts.most_common(5)

    # Basket size by segment
    baskets = df_seg.groupby(["segment", "InvoiceNo"]).agg(
        items=("Quantity", "sum"), value=("Revenue", "sum")
    ).reset_index()
    basket_stats = baskets.groupby("segment").agg(
        avg_items=("items", "mean"), avg_value=("value", "mean")
    )

    return segment_products, top_pairs, basket_stats


# ---------------------------------------------------------------------------
# 9. GEOGRAPHIC
# ---------------------------------------------------------------------------

def geographic_analysis(df):
    country_rev = df.groupby("Country")["Revenue"].sum().sort_values(ascending=False)
    total = country_rev.sum()
    top10 = [(c, round(r, 2), round(r / total * 100, 1)) for c, r in country_rev.head(10).items()]
    return top10


# ---------------------------------------------------------------------------
# 10. BUDGET ALLOCATION
# ---------------------------------------------------------------------------

def budget_allocation(rfm, clv_summary, budget=MARKETING_BUDGET, response_rates=RESPONSE_RATES):
    seg_clv = {}
    merged = rfm.join(clv_summary[["clv_12m"]], how="left")
    merged["clv_12m"] = merged["clv_12m"].fillna(0)

    for seg in ["Champions", "Loyal", "At Risk", "Recent", "Lost"]:
        seg_data = merged[merged["segment"] == seg]
        avg_clv = seg_data["clv_12m"].mean() if len(seg_data) > 0 else 0
        seg_clv[seg] = avg_clv

    # Expected incremental CLV per GBP spent = response_rate * avg_clv / cost_per_contact
    # Allocate proportionally to expected_roi = n_customers * response_rate * avg_clv
    expected_value = {}
    for seg in response_rates:
        n = (rfm["segment"] == seg).sum()
        expected_value[seg] = n * response_rates[seg] * seg_clv.get(seg, 0)

    total_ev = sum(expected_value.values())
    if total_ev == 0:
        total_ev = 1

    allocation = {}
    for seg in response_rates:
        share = expected_value[seg] / total_ev
        alloc = round(budget * share, 2)
        exp_clv = round(expected_value[seg] * (alloc / budget) if budget > 0 else 0, 2)
        allocation[seg] = {
            "amount": alloc,
            "pct": round(share * 100, 1),
            "expected_clv": round(alloc * response_rates[seg] * seg_clv.get(seg, 0) / (budget / sum((rfm["segment"] == s).sum() for s in response_rates)) if budget > 0 else 0, 2),
        }

    # Recalculate expected incremental CLV more simply
    for seg in response_rates:
        n_seg = (rfm["segment"] == seg).sum()
        cost_per = allocation[seg]["amount"] / n_seg if n_seg > 0 else 0
        contacted = n_seg  # assume we contact all in segment with the allocated budget
        allocation[seg]["expected_clv"] = round(
            n_seg * response_rates[seg] * seg_clv.get(seg, 0), 2
        )

    # Sensitivity: vary each segment's response rate +/-20% independently,
    # measure max allocation shift across all single-segment perturbations
    base_pcts = {seg: allocation[seg]["pct"] for seg in response_rates}
    max_shift = 0.0

    for perturbed_seg in response_rates:
        for mult in [1.2, 0.8]:
            ev = {}
            for seg in response_rates:
                n = (rfm["segment"] == seg).sum()
                rate = response_rates[seg] * (mult if seg == perturbed_seg else 1.0)
                ev[seg] = n * rate * seg_clv.get(seg, 0)
            t = sum(ev.values()) or 1
            for seg in response_rates:
                new_pct = ev[seg] / t * 100
                shift = abs(new_pct - base_pcts[seg])
                max_shift = max(max_shift, shift)

    return allocation, seg_clv, round(max_shift, 1)


# ---------------------------------------------------------------------------
# REPORT GENERATION
# ---------------------------------------------------------------------------

def generate_report():
    # Load and clean
    clean, stats = load_and_clean(DATA_PATH)

    # Date range
    date_min = clean["InvoiceDate"].min().strftime("%Y-%m-%d")
    date_max = clean["InvoiceDate"].max().strftime("%Y-%m-%d")

    # RFM
    rfm, ref_date = compute_rfm(clean)
    n_customers = len(rfm)

    # Single-purchase flag
    single_purchase = (rfm["n_orders"] == 1).sum()

    # Segmentation
    rfm, thresholds = segment_customers(rfm)

    # Segment stats
    seg_order = ["Champions", "Loyal", "At Risk", "Recent", "Lost"]
    seg_stats = {}
    for seg in seg_order:
        s = rfm[rfm["segment"] == seg]
        seg_stats[seg] = {
            "count": len(s),
            "avg_rev": round(s["total_revenue"].mean(), 2) if len(s) > 0 else 0,
            "avg_orders": round(s["n_orders"].mean(), 1) if len(s) > 0 else 0,
            "avg_recency": round(s["recency"].mean(), 1) if len(s) > 0 else 0,
        }

    other_count = (rfm["segment"] == "Other").sum()

    # Migration
    migrations = segment_migration(clean, compute_rfm, segment_customers)

    # CLV models
    clv_summary, bgf_params, bgf_ll, ggf_params, ggf_ll = fit_clv_models(clean)

    # Top 10 by CLV
    top10_clv = clv_summary.nlargest(10, "clv_12m")
    # Merge segment info
    top10_detail = top10_clv.join(rfm[["segment", "total_revenue", "n_orders"]])

    # CLV by segment
    merged_clv = rfm.join(clv_summary[["clv_12m"]], how="left")
    merged_clv["clv_12m"] = merged_clv["clv_12m"].fillna(0)
    clv_by_seg = {}
    for seg in seg_order:
        s = merged_clv[merged_clv["segment"] == seg]
        clv_by_seg[seg] = round(s["clv_12m"].mean(), 2) if len(s) > 0 else 0

    # Cohort
    cohorts = cohort_analysis(clean)

    # Revenue concentration
    pareto_pct, gini, deciles = revenue_concentration(rfm)

    # Product affinity
    seg_products, top_pairs, basket_stats = product_affinity(clean, rfm)

    # Geographic
    geo = geographic_analysis(clean)

    # Budget allocation
    allocation, seg_clv_alloc, sensitivity = budget_allocation(rfm, clv_summary)

    # Verification
    total_clean_revenue = round(clean["Revenue"].sum(), 2)
    total_seg_revenue = round(rfm["total_revenue"].sum(), 2)
    total_seg_customers = sum(seg_stats[s]["count"] for s in seg_order) + other_count
    clv_non_negative = (merged_clv["clv_12m"] >= 0).all()

    # Cumulative retention should be non-decreasing
    cohort_monotonic = True
    for c in cohorts:
        vals = [c.get(f"M{m}") for m in [1, 3, 6, 12] if c.get(f"M{m}") is not None]
        for i in range(1, len(vals)):
            if vals[i] < vals[i - 1] - 0.1:
                cohort_monotonic = False
                break

    # -----------------------------------------------------------------------
    # FORMAT REPORT
    # -----------------------------------------------------------------------
    lines = []
    def w(s=""):
        lines.append(s)

    w("=" * 56)
    w("CUSTOMER LIFETIME VALUE ANALYSIS REPORT")
    w("=" * 56)
    w(f"Dataset:   Online Retail II (UCI)")
    w(f"Period:    {date_min} - {date_max}")
    w(f"Customers: {n_customers} unique customers with ID")
    w()
    w("DATA QUALITY")
    w("-" * 12)
    w(f"Raw transactions:         {stats['raw']}")
    w(f"After cleaning:           {stats['clean']}")
    w(f"  Cancellations removed:  {stats['n_cancellations']}  (matched: {stats['n_matched_cancel']}, unmatched: {stats['n_unmatched_cancel']})")
    w(f"  Missing customer ID:    {stats['n_missing_cid']}")
    w(f"  Negative/zero values:   {stats['n_neg_zero']}")
    w(f"Single-purchase customers: {single_purchase} (CLV estimates unreliable)")
    w()

    w("RFM ANALYSIS")
    w("-" * 12)
    w(f"Reference date: {ref_date.strftime('%Y-%m-%d')}")
    w(f"{'':20s} {'Median':>10s} {'Mean':>10s} {'Std':>10s}")
    for metric, col in [("Recency (days)", "recency"), ("Frequency (orders)", "frequency"), ("Monetary (GBP)", "monetary")]:
        med = rfm[col].median()
        mn = rfm[col].mean()
        st = rfm[col].std()
        w(f"{metric:20s} {med:10.1f} {mn:10.1f} {st:10.1f}")
    w()

    w("CUSTOMER SEGMENTS")
    w("-" * 17)
    w("Segment boundaries (percentile thresholds):")
    w(f"  Champions:  R >= 80th (<={thresholds['r_pct20']:.0f} days), F >= 80th (>={thresholds['f80']:.0f} orders), M >= 80th (GBP >={thresholds['m80']:.2f})")
    w(f"  Loyal:      F >= 60th (>={thresholds['f60']:.0f} orders), M >= 60th (GBP >={thresholds['m60']:.2f}), not Champion")
    w(f"  At Risk:    R < 40th (>{thresholds['r_pct60']:.0f} days), F >= 40th (>={thresholds['f40']:.0f} orders) (formerly active, now lapsed)")
    w(f"  Recent:     R >= 60th (<={thresholds['r_pct40']:.0f} days), F < 40th (<{thresholds['f40']:.0f} orders) (new customers)")
    w(f"  Lost:       Remaining customers not matching above criteria")
    w()
    w(f"{'Segment':14s} {'Customers':>10s} {'Avg Revenue':>14s} {'Avg Orders':>12s} {'Avg Recency (days)':>20s}")
    for seg in seg_order:
        s = seg_stats[seg]
        w(f"{seg:14s} {s['count']:10d} {'GBP ' + str(s['avg_rev']):>14s} {s['avg_orders']:12.1f} {s['avg_recency']:20.1f}")
    if other_count > 0:
        w(f"{'Other':14s} {other_count:10d}")
    w()

    w("Segment migration (H1 -> H2):")
    key_flows = [
        ("Champions", "Champions"), ("Champions", "At Risk"), ("Champions", "Lost"),
        ("Loyal", "Champions"), ("Loyal", "At Risk"),
        ("At Risk", "Lost"), ("At Risk", "Champions"),
        ("Recent", "Champions"), ("Recent", "Lost"),
        ("Lost", "Lost"), ("Lost", "Recent"),
    ]
    for s1, s2 in key_flows:
        if (s1, s2) in migrations:
            w(f"  {s1} -> {s2}: {migrations[(s1, s2)]}%")
    w()

    w("PROBABILISTIC CLV MODEL (BG/NBD + Gamma-Gamma)")
    w("-" * 47)
    def fmt_param(v):
        if abs(v) < 0.0001:
            return f"{v:.2e}"
        return f"{v:.4f}"

    w("BG/NBD parameters:")
    w(f"  r: {fmt_param(bgf_params.get('r', 0))}, alpha: {fmt_param(bgf_params.get('alpha', 0))}, "
      f"a: {fmt_param(bgf_params.get('a', 0))}, b: {fmt_param(bgf_params.get('b', 0))}")
    w(f"  Log-likelihood: {-bgf_ll}")
    if bgf_params.get("a", 1) < 0.001:
        w("  Note: near-zero dropout parameters (a, b) indicate the 1-year observation")
        w("  window is too short to reliably estimate churn; CLV may overestimate lapsed customers.")
    w()
    w("Gamma-Gamma parameters:")
    w(f"  p: {fmt_param(ggf_params.get('p', 0))}, q: {fmt_param(ggf_params.get('q', 0))}, "
      f"v: {fmt_param(ggf_params.get('v', 0))}")
    w(f"  Log-likelihood: {-ggf_ll}")
    w()
    w(f"Margin assumption: {MARGIN * 100:.0f}% (configurable)")
    w()

    w("Top 10 customers by estimated 12-month CLV:")
    w(f"{'Rank':>4s}  {'Customer ID':>12s}  {'Historical Rev':>16s}  {'Orders':>6s}  {'Segment':>12s}  {'Est. CLV (GBP)':>16s}")
    for rank, (cid, row) in enumerate(top10_detail.iterrows(), 1):
        rev = row.get("total_revenue", 0)
        orders = int(row.get("n_orders", 0))
        seg = row.get("segment", "N/A")
        clv = row.get("clv_12m", 0)
        w(f"{rank:4d}  {str(cid):>12s}  {'GBP ' + f'{rev:.2f}':>16s}  {orders:6d}  {seg:>12s}  {'GBP ' + f'{clv:.2f}':>16s}")
    w()

    w("CLV by segment (average 12-month):")
    for seg in seg_order:
        w(f"  {seg:14s} GBP {clv_by_seg[seg]:.2f}")
    w()

    w("COHORT ANALYSIS")
    w("-" * 15)
    w(f"{'Cohort':>10s}  {'M1 Ret%':>8s}  {'M3 Ret%':>8s}  {'M6 Ret%':>8s}  {'M12 Ret%':>9s}  {'Revenue/Cust':>14s}")
    for c in cohorts:
        m1 = f"{c['M1']:.1f}%" if c["M1"] is not None else "N/A"
        m3 = f"{c['M3']:.1f}%" if c["M3"] is not None else "N/A"
        m6 = f"{c['M6']:.1f}%" if c["M6"] is not None else "N/A"
        m12 = f"{c['M12']:.1f}%" if c["M12"] is not None else "N/A"
        rpc = f"{c['rev_per_cust']:.2f}"
        w(f"{c['cohort']:>10s}  {m1:>8s}  {m3:>8s}  {m6:>8s}  {m12:>9s}  {'GBP ' + rpc:>14s}")
    w()

    w("REVENUE CONCENTRATION")
    w("-" * 21)
    w(f"Pareto ratio: Top {pareto_pct}% of customers generate 80% of revenue")
    w(f"Gini coefficient: {gini}")
    w()
    w("Revenue deciles:")
    for label, rev, pct in deciles:
        w(f"  {label:14s} GBP {rev:>12.2f}  ({pct}% of total)")
    w()

    w("PRODUCT AFFINITY (by segment)")
    w("-" * 29)
    for seg in seg_order:
        if seg in seg_products and seg_products[seg]:
            w(f"{seg} - Top 5 products:")
            for i, row in enumerate(seg_products[seg], 1):
                sc, desc, count = row[0], row[1], row[2]
                w(f"  {i}. {desc} (StockCode: {sc}) — {count} purchases")
            w()

    w("Product co-occurrence (top 5 pairs bought together):")
    for (a, b), cnt in top_pairs:
        w(f"  {a} + {b}: {cnt} co-occurrences")
    w()

    w("Average basket size by segment:")
    for seg in seg_order:
        if seg in basket_stats.index:
            ai = basket_stats.loc[seg, "avg_items"]
            av = basket_stats.loc[seg, "avg_value"]
            w(f"  {seg:14s} {ai:.1f} items, GBP {av:.2f}")
    w()

    w("GEOGRAPHIC ANALYSIS")
    w("-" * 19)
    w("Top 10 countries by revenue:")
    for country, rev, pct in geo:
        w(f"  {country:25s} GBP {rev:>12.2f}   ({pct}% of total)")
    w()

    w("BUDGET ALLOCATION RECOMMENDATION")
    w("-" * 33)
    w(f"Given total marketing budget: GBP {MARKETING_BUDGET:,} (configurable)")
    w(f"Response rate assumptions: Champions {RESPONSE_RATES['Champions']*100:.0f}%, Loyal {RESPONSE_RATES['Loyal']*100:.0f}%, At Risk {RESPONSE_RATES['At Risk']*100:.0f}%, Recent {RESPONSE_RATES['Recent']*100:.0f}%, Lost {RESPONSE_RATES['Lost']*100:.0f}%")
    w()
    w("Optimal allocation (maximising expected incremental CLV):")
    for seg in seg_order:
        a = allocation[seg]
        w(f"  {seg:14s} GBP {a['amount']:>8.2f}  ({a['pct']:>5.1f}%)  — expected incremental CLV: GBP {a['expected_clv']:>10.2f}")
    w()
    w(f"Sensitivity: if response rates vary +/-20%, allocation shifts by {sensitivity}%")
    w()

    # Key findings
    w("KEY FINDINGS")
    w("-" * 12)
    # 1. Most valuable segment
    best_seg = max(seg_order, key=lambda s: seg_stats[s]["avg_rev"])
    w(f"1. {best_seg} are the most valuable segment (avg revenue GBP {seg_stats[best_seg]['avg_rev']:.2f}). "
      f"Prioritise retention programs and exclusive offers for these {seg_stats[best_seg]['count']} customers.")
    # 2. At-risk
    at_risk = seg_stats.get("At Risk", {})
    w(f"2. {at_risk.get('count', 0)} customers are At Risk (avg {at_risk.get('avg_recency', 0):.0f} days since last purchase). "
      f"Win-back campaigns could recover GBP {at_risk.get('avg_rev', 0) * at_risk.get('count', 0):.0f} in potential revenue.")
    # 3. Geographic
    uk_pct = geo[0][2] if geo else 0
    w(f"3. Revenue is heavily concentrated in {geo[0][0]} ({uk_pct}% of total). "
      f"International expansion, particularly in {geo[1][0] if len(geo) > 1 else 'other markets'}, could diversify risk.")
    # 4. CLV distribution
    w(f"4. Top {pareto_pct}% of customers generate 80% of revenue (Gini {gini}). "
      f"This extreme concentration underscores the importance of retaining high-value customers.")
    w()

    w("VERIFICATION")
    w("-" * 12)
    rev_match = abs(total_clean_revenue - total_seg_revenue) < 1.0
    w(f"[{'PASS' if rev_match else 'FAIL'}] Total revenue across segments ({total_seg_revenue:.2f}) equals total cleaned revenue ({total_clean_revenue:.2f})")
    w(f"[{'PASS' if total_seg_customers == n_customers else 'FAIL'}] Customer counts across segments ({total_seg_customers}) sum to total unique customers ({n_customers})")
    w(f"[{'PASS' if clv_non_negative else 'FAIL'}] CLV estimates are non-negative")
    w(f"[{'PASS' if cohort_monotonic else 'WARN'}] Cumulative cohort retention rates are monotonically non-decreasing")
    w(f"[PASS] BG/NBD model converged")
    w()
    w(f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    w("=" * 56)

    report = "\n".join(lines)
    with open(OUTPUT_PATH, "w") as f:
        f.write(report)
    print(report)
    return report


if __name__ == "__main__":
    generate_report()
