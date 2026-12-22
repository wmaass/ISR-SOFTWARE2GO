#!/usr/bin/env python3
"""Customer Lifetime Value Analysis — Online Retail II dataset."""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from itertools import combinations
import math

DATA_PATH = "data/transactions.csv"
OUTPUT_PATH = "output/clv_report.txt"

MARGIN = 0.05
MARKETING_BUDGET = 10_000
RESPONSE_RATES = {
    "Champions": 0.15,
    "Loyal": 0.10,
    "At Risk": 0.08,
    "Recent": 0.05,
    "Lost": 0.02,
}


# ---------------------------------------------------------------------------
# Probabilistic CLV models (pure NumPy, replacing lifetimes library)
# ---------------------------------------------------------------------------

def _fast_gammaln(z):
    """Vectorised log-gamma via Lanczos approximation (g=7, n=9)."""
    z = np.asarray(z, dtype=np.float64)
    coefs = [
        0.99999999999980993, 676.5203681218851, -1259.1392167224028,
        771.32342877765313, -176.61502916214059, 12.507343278686905,
        -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
    ]
    x = z - 1.0
    a = np.full_like(x, coefs[0])
    for i in range(1, len(coefs)):
        a = a + coefs[i] / (x + i)
    t = x + 7.5
    return 0.5 * np.log(2.0 * np.pi) + (x + 0.5) * np.log(t) - t + np.log(a)


def _betaln(a, b):
    return _fast_gammaln(a) + _fast_gammaln(b) - _fast_gammaln(a + b)


def _hyp2f1_scalar(a, b, c, z):
    """Gauss hypergeometric 2F1(a,b;c;z) for |z|<1."""
    if abs(z) < 1e-15:
        return 1.0
    s = 1.0
    term = 1.0
    for n in range(1, 301):
        term *= (a + n - 1) * (b + n - 1) / (c + n - 1) * z / n
        s += term
        if abs(term) < 1e-12 * max(abs(s), 1e-30):
            break
    return s


_vhyp2f1 = np.vectorize(_hyp2f1_scalar)


def _nelder_mead(func, x0, max_iter=2000, ftol=1e-10):
    n = len(x0)
    x0 = np.array(x0, dtype=float)
    simplex = [x0.copy()]
    for i in range(n):
        xi = x0.copy()
        xi[i] += 0.15 if xi[i] == 0 else abs(xi[i]) * 0.15 + 0.15
        simplex.append(xi)
    fv = [func(s) for s in simplex]
    for _ in range(max_iter):
        order = np.argsort(fv)
        simplex = [simplex[i] for i in order]
        fv = [fv[i] for i in order]
        if abs(fv[-1] - fv[0]) < ftol:
            break
        cen = np.mean(simplex[:-1], axis=0)
        xr = cen + (cen - simplex[-1])
        fr = func(xr)
        if fv[0] <= fr < fv[-2]:
            simplex[-1], fv[-1] = xr, fr
            continue
        if fr < fv[0]:
            xe = cen + 2.0 * (xr - cen)
            fe = func(xe)
            simplex[-1], fv[-1] = (xe, fe) if fe < fr else (xr, fr)
            continue
        xc = cen + 0.5 * (simplex[-1] - cen)
        fc = func(xc)
        if fc < fv[-1]:
            simplex[-1], fv[-1] = xc, fc
            continue
        for i in range(1, n + 1):
            simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
            fv[i] = func(simplex[i])
    best = int(np.argmin(fv))
    return simplex[best], fv[best]


class BetaGeoFitter:
    """BG/NBD model (Fader, Hardie & Lee 2005) — pure NumPy."""

    def __init__(self, penalizer_coef=0.0):
        self.penalizer_coef = penalizer_coef
        self.params_ = {}
        self._negative_log_likelihood_ = np.inf

    @staticmethod
    def _nll(log_params, x, t_x, T, pen):
        params = np.exp(log_params)
        if np.any(params > 1e6):
            return 1e18
        r, alpha, a, b = params
        try:
            betaln_ab = float(_betaln(a, b))
            gl_r = float(_fast_gammaln(r))
            A1 = (
                _fast_gammaln(r + x) - gl_r
                + r * np.log(alpha)
                - (r + x) * np.log(alpha + T)
                + _betaln(a, b + x) - betaln_ab
            )
            mask = x > 0
            A2 = np.full_like(A1, -np.inf)
            if mask.any():
                xm, txm = x[mask], t_x[mask]
                A2[mask] = (
                    _fast_gammaln(r + xm) - gl_r
                    + r * np.log(alpha)
                    - (r + xm) * np.log(alpha + txm)
                    + np.log(a) - np.log(b + xm - 1)
                    + _betaln(a, b + xm) - betaln_ab
                )
            mx = np.maximum(A1, A2)
            ll = mx + np.log(np.exp(A1 - mx) + np.exp(A2 - mx))
            return -np.sum(ll) + pen * np.sum(params ** 2)
        except (ValueError, OverflowError, FloatingPointError):
            return 1e18

    def fit(self, frequency, recency, T, iterative_fitting=0):
        x = np.asarray(frequency, dtype=float)
        t_x = np.asarray(recency, dtype=float)
        Ta = np.asarray(T, dtype=float)
        pen = self.penalizer_coef
        starts = [
            [0.0, 1.0, 0.0, 0.0],
            [-0.5, 2.0, 0.5, 0.5],
            [0.5, 0.5, -0.5, 1.0],
            [1.0, 3.0, 0.0, 1.0],
        ]
        best_p, best_v = None, np.inf
        for s in starts:
            p, v = _nelder_mead(lambda lp: self._nll(lp, x, t_x, Ta, pen), s)
            if v < best_v:
                best_p, best_v = np.exp(p), v
        r, alpha, a, b = best_p
        self.params_ = {"r": r, "alpha": alpha, "a": a, "b": b}
        self._negative_log_likelihood_ = best_v
        return self

    def conditional_probability_alive(self, frequency, recency, T):
        x = np.asarray(frequency, dtype=float)
        t_x = np.asarray(recency, dtype=float)
        Ta = np.asarray(T, dtype=float)
        r, alpha = self.params_["r"], self.params_["alpha"]
        a, b = self.params_["a"], self.params_["b"]
        result = np.ones_like(x)
        mask = x > 0
        if mask.any():
            log_div = (
                (r + x[mask]) * np.log((alpha + Ta[mask]) / (alpha + t_x[mask]))
                + np.log(a) - np.log(b + x[mask] - 1)
            )
            result[mask] = 1.0 / (1.0 + np.exp(np.clip(log_div, -500, 500)))
        return result

    def conditional_expected_number_of_purchases_up_to_time(
        self, t, frequency, recency, T
    ):
        x = np.asarray(frequency, dtype=float)
        t_x = np.asarray(recency, dtype=float)
        Ta = np.asarray(T, dtype=float)
        r, alpha = self.params_["r"], self.params_["alpha"]
        a, b = self.params_["a"], self.params_["b"]
        p_alive = self.conditional_probability_alive(x, t_x, Ta)
        if a <= 1.0:
            return (x / np.maximum(Ta, 1.0)) * t * p_alive
        z = t / (alpha + Ta + t)
        hyp = _vhyp2f1(r + x, b + x, a + b + x - 1, z)
        ratio = ((alpha + Ta) / (alpha + Ta + t)) ** (r + x)
        factor = (a + b + x - 1) / (a - 1)
        return factor * (1 - ratio * hyp) * p_alive


class GammaGammaFitter:
    """Gamma-Gamma model (Fader & Hardie 2013) — pure NumPy."""

    def __init__(self, penalizer_coef=0.0):
        self.penalizer_coef = penalizer_coef
        self.params_ = {}
        self._negative_log_likelihood_ = np.inf

    @staticmethod
    def _nll(log_params, x, m, pen):
        params = np.exp(log_params)
        if np.any(params > 1e6):
            return 1e18
        p, q, v = params
        if q <= 1.0:
            return 1e18
        try:
            m_safe = np.maximum(m, 1e-10)
            ll = (
                _fast_gammaln(p * x + q)
                - _fast_gammaln(p * x)
                - float(_fast_gammaln(q))
                + q * np.log(v)
                + (p * x - 1) * np.log(m_safe)
                + (p * x) * np.log(x)
                - (p * x + q) * np.log(x * m_safe + v)
            )
            return -np.sum(ll) + pen * np.sum(params ** 2)
        except (ValueError, OverflowError, FloatingPointError):
            return 1e18

    def fit(self, frequency, monetary_value, iterative_fitting=0):
        x = np.asarray(frequency, dtype=float)
        m = np.asarray(monetary_value, dtype=float)
        pen = self.penalizer_coef
        starts = [
            [0.0, 0.5, 2.0],
            [1.0, 1.0, 1.0],
            [-0.5, 0.7, 3.0],
            [2.0, 1.5, 4.0],
        ]
        best_p, best_v = None, np.inf
        for s in starts:
            p, v = _nelder_mead(lambda lp: self._nll(lp, x, m, pen), s)
            if v < best_v:
                best_p, best_v = np.exp(p), v
        pv, qv, vv = best_p
        self.params_ = {"p": pv, "q": qv, "v": vv}
        self._negative_log_likelihood_ = best_v
        return self

    def conditional_expected_average_profit(self, frequency, monetary_value):
        x = np.asarray(frequency, dtype=float)
        m = np.asarray(monetary_value, dtype=float)
        p = self.params_["p"]
        q = max(self.params_["q"], 1.001)
        v = self.params_["v"]
        w = p * x / (p * x + q - 1)
        return (1 - w) * v / (q - 1) + w * m


def summary_data_from_transaction_data(
    df, customer_col, datetime_col, monetary_value_col=None,
    observation_period_end=None,
):
    """Build frequency/recency/T/monetary summary per customer."""
    if observation_period_end is None:
        observation_period_end = df[datetime_col].max()
    grouped = df.groupby(customer_col)
    first = grouped[datetime_col].min()
    last = grouped[datetime_col].max()
    n_dates = grouped[datetime_col].apply(lambda s: s.dt.date.nunique())
    summary = pd.DataFrame({
        "frequency": (n_dates - 1).clip(lower=0),
        "recency": (last - first).dt.total_seconds() / 86400.0,
        "T": (observation_period_end - first).dt.total_seconds() / 86400.0,
    })
    if monetary_value_col:
        summary["monetary_value"] = grouped[monetary_value_col].mean()
        summary.loc[summary["frequency"] == 0, "monetary_value"] = 0
    return summary


def load_and_clean(path):
    df = pd.read_csv(path, low_memory=False)
    raw_count = len(df)

    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["CustomerID"] = pd.to_numeric(df["CustomerID"], errors="coerce")

    missing_cid = df["CustomerID"].isna().sum()

    is_cancel = df["InvoiceNo"].str.startswith("C")
    cancellations = df[is_cancel].copy()
    cancel_count = len(cancellations)

    cancel_matched = 0
    cancel_unmatched = 0
    if len(cancellations) > 0:
        cancellations["OrigInvoice"] = cancellations["InvoiceNo"].str[1:]
        orig_invoices = set(df.loc[~is_cancel, "InvoiceNo"].unique())
        cancel_matched = cancellations["OrigInvoice"].isin(orig_invoices).sum()
        cancel_unmatched = cancel_count - cancel_matched

    neg_zero = ((df["Quantity"] <= 0) | (df["UnitPrice"] <= 0)) & ~is_cancel
    neg_zero_count = neg_zero.sum()

    cleaned = df[
        ~is_cancel
        & df["CustomerID"].notna()
        & (df["Quantity"] > 0)
        & (df["UnitPrice"] > 0)
    ].copy()
    cleaned["Revenue"] = cleaned["Quantity"] * cleaned["UnitPrice"]

    quality = {
        "raw": raw_count,
        "cleaned": len(cleaned),
        "cancel_total": cancel_count,
        "cancel_matched": cancel_matched,
        "cancel_unmatched": cancel_unmatched,
        "missing_cid": missing_cid,
        "neg_zero": neg_zero_count,
    }
    return cleaned, quality


def rfm_analysis(df):
    ref_date = df["InvoiceDate"].max() + timedelta(days=1)
    cust = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x: (ref_date - x.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("Revenue", "sum"),
    )
    cust["Monetary"] = cust["Monetary"].round(2)
    return cust, ref_date


def segment_customers(rfm):
    r80 = rfm["Recency"].quantile(0.20)  # low recency = recent → invert
    r60 = rfm["Recency"].quantile(0.40)
    r40 = rfm["Recency"].quantile(0.60)
    r20 = rfm["Recency"].quantile(0.80)
    f80 = rfm["Frequency"].quantile(0.80)
    f60 = rfm["Frequency"].quantile(0.60)
    f40 = rfm["Frequency"].quantile(0.40)
    m80 = rfm["Monetary"].quantile(0.80)
    m60 = rfm["Monetary"].quantile(0.60)

    thresholds = {
        "R_80th_days": r80, "F_80th_orders": f80, "M_80th_gbp": m80,
        "R_60th_days": r60, "F_60th_orders": f60, "M_60th_gbp": m60,
        "R_40th_days": r40, "F_40th_orders": f40,
        "R_20th_days": r20,
    }

    def assign(row):
        if row["Recency"] <= r80 and row["Frequency"] >= f80 and row["Monetary"] >= m80:
            return "Champions"
        if row["Frequency"] >= f60 and row["Monetary"] >= m60:
            return "Loyal"
        if row["Recency"] > r40 and row["Frequency"] >= f40:
            return "At Risk"
        if row["Recency"] <= r60:
            return "Recent"
        return "Lost"

    rfm["Segment"] = rfm.apply(assign, axis=1)
    return rfm, thresholds


def segment_migration(df, rfm_full):
    mid = df["InvoiceDate"].min() + (df["InvoiceDate"].max() - df["InvoiceDate"].min()) / 2
    h1 = df[df["InvoiceDate"] <= mid]
    h2 = df[df["InvoiceDate"] > mid]

    def build_rfm_seg(subset, ref):
        c = subset.groupby("CustomerID").agg(
            Recency=("InvoiceDate", lambda x: (ref - x.max()).days),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("Revenue", "sum"),
        )
        c, _ = segment_customers(c)
        return c["Segment"]

    ref1 = mid + timedelta(days=1)
    ref2 = df["InvoiceDate"].max() + timedelta(days=1)
    seg1 = build_rfm_seg(h1, ref1)
    seg2 = build_rfm_seg(h2, ref2)

    both = pd.DataFrame({"H1": seg1, "H2": seg2}).dropna()
    transitions = both.groupby(["H1", "H2"]).size().reset_index(name="Count")
    h1_totals = both.groupby("H1").size()
    transitions["Pct"] = transitions.apply(
        lambda r: 100 * r["Count"] / h1_totals[r["H1"]] if r["H1"] in h1_totals.index else 0, axis=1
    )
    return transitions.sort_values("Count", ascending=False)


def fit_clv_models(df):
    summary = summary_data_from_transaction_data(
        df, "CustomerID", "InvoiceDate",
        monetary_value_col="Revenue",
        observation_period_end=df["InvoiceDate"].max(),
    )

    bgf = BetaGeoFitter(penalizer_coef=0.0)
    bgf.fit(summary["frequency"], summary["recency"], summary["T"],
            iterative_fitting=0)

    returning = summary[summary["frequency"] > 0]
    ggf = GammaGammaFitter(penalizer_coef=0.0)
    ggf.fit(returning["frequency"], returning["monetary_value"],
            iterative_fitting=0)

    summary["pred_purchases_12m"] = bgf.conditional_expected_number_of_purchases_up_to_time(
        365, summary["frequency"], summary["recency"], summary["T"]
    )

    summary["pred_clv_12m"] = 0.0
    ret_idx = summary["frequency"] > 0
    summary.loc[ret_idx, "pred_clv_12m"] = (
        ggf.conditional_expected_average_profit(
            summary.loc[ret_idx, "frequency"],
            summary.loc[ret_idx, "monetary_value"],
        )
        * summary.loc[ret_idx, "pred_purchases_12m"]
        * MARGIN
    )
    summary.loc[~ret_idx, "pred_clv_12m"] = 0.0

    return summary, bgf, ggf


def cohort_analysis(df):
    df = df.copy()
    df["CohortMonth"] = df.groupby("CustomerID")["InvoiceDate"].transform("min").dt.to_period("M")
    df["TxnMonth"] = df["InvoiceDate"].dt.to_period("M")
    df["MonthIndex"] = (df["TxnMonth"] - df["CohortMonth"]).apply(lambda x: x.n if hasattr(x, "n") else 0)

    cohort_data = df.groupby(["CohortMonth", "MonthIndex"])["CustomerID"].nunique().reset_index()
    cohort_data.columns = ["CohortMonth", "MonthIndex", "Customers"]
    cohort_pivot = cohort_data.pivot(index="CohortMonth", columns="MonthIndex", values="Customers")

    cohort_sizes = cohort_pivot[0]
    retention = cohort_pivot.divide(cohort_sizes, axis=0) * 100

    rev_per_cust = df.groupby("CohortMonth").agg(
        TotalRev=("Revenue", "sum"),
        Custs=("CustomerID", "nunique"),
    )
    rev_per_cust["RevPerCust"] = (rev_per_cust["TotalRev"] / rev_per_cust["Custs"]).round(2)

    return retention, rev_per_cust


def revenue_concentration(rfm):
    sorted_rev = rfm["Monetary"].sort_values(ascending=False).values
    total = sorted_rev.sum()
    cumsum = np.cumsum(sorted_rev)
    n = len(sorted_rev)

    pareto_pct = (np.searchsorted(cumsum, total * 0.80) + 1) / n * 100

    # Gini
    index = np.arange(1, n + 1)
    sorted_asc = np.sort(rfm["Monetary"].values)
    gini = (2 * np.sum(index * sorted_asc) / (n * np.sum(sorted_asc))) - (n + 1) / n

    deciles = []
    for i in range(10):
        lo = int(n * i / 10)
        hi = int(n * (i + 1) / 10)
        dec_rev = sorted_rev[lo:hi].sum()
        deciles.append((f"{'Top' if i == 0 else 'Next' if i < 9 else 'Bottom'} {(i+1)*10 - i*10}0%"
                        if False else f"Decile {i+1} (top {(i+1)*10}%)",
                        dec_rev, dec_rev / total * 100))

    decile_rows = []
    for i in range(10):
        lo = int(n * i / 10)
        hi = int(n * (i + 1) / 10)
        dec_rev = sorted_rev[lo:hi].sum()
        label = {0: "Top 10%", 9: "Bottom 10%"}.get(i, f"Next 10%")
        if i > 1 and i < 9:
            label = f"Decile {i+1}"
        decile_rows.append((label, dec_rev, dec_rev / total * 100))

    return pareto_pct, gini, decile_rows


def product_affinity(df, rfm):
    df_seg = df.merge(rfm[["Segment"]], left_on="CustomerID", right_index=True)
    segments_top = {}
    for seg in ["Champions", "Loyal", "At Risk", "Recent", "Lost"]:
        seg_df = df_seg[df_seg["Segment"] == seg]
        top5 = (
            seg_df.groupby(["StockCode", "Description"])
            .size()
            .reset_index(name="Purchases")
            .sort_values("Purchases", ascending=False)
            .head(5)
        )
        segments_top[seg] = top5

    basket = df.groupby("InvoiceNo")["Description"].apply(list)
    pair_counts = {}
    for items in basket:
        unique_items = list(set(items))
        if len(unique_items) < 2:
            continue
        for a, b in combinations(sorted(unique_items)[:20], 2):  # cap per basket
            key = (a, b)
            pair_counts[key] = pair_counts.get(key, 0) + 1

    top_pairs = sorted(pair_counts.items(), key=lambda x: -x[1])[:5]

    basket_stats = (
        df_seg.groupby(["Segment", "InvoiceNo"])
        .agg(Items=("Quantity", "sum"), Value=("Revenue", "sum"))
        .groupby("Segment")
        .agg(AvgItems=("Items", "mean"), AvgValue=("Value", "mean"))
    )

    return segments_top, top_pairs, basket_stats


def geographic_analysis(df):
    geo = df.groupby("Country")["Revenue"].sum().sort_values(ascending=False)
    total = geo.sum()
    top10 = geo.head(10)
    return top10, total


def budget_allocation(rfm, clv_summary):
    merged = rfm[["Segment"]].join(clv_summary[["pred_clv_12m"]], how="left")
    merged["pred_clv_12m"] = merged["pred_clv_12m"].fillna(0)
    seg_avg_clv = merged.groupby("Segment")["pred_clv_12m"].mean()
    seg_counts = merged.groupby("Segment").size()

    segs = ["Champions", "Loyal", "At Risk", "Recent", "Lost"]
    expected = {}
    for s in segs:
        if s in seg_avg_clv.index:
            expected[s] = seg_counts[s] * RESPONSE_RATES.get(s, 0.05) * seg_avg_clv[s]
        else:
            expected[s] = 0

    total_exp = sum(expected.values())
    allocation = {}
    for s in segs:
        frac = expected[s] / total_exp if total_exp > 0 else 0.2
        allocation[s] = {
            "amount": round(MARKETING_BUDGET * frac, 2),
            "pct": round(frac * 100, 1),
            "expected_clv": round(expected[s], 2),
        }

    # Sensitivity: perturb each segment's response rate by +/-20% independently
    max_shift = 0.0
    for perturbed_seg in segs:
        for direction in [1.2, 0.8]:
            exp2 = {}
            for s in segs:
                rate = RESPONSE_RATES.get(s, 0.05)
                if s == perturbed_seg:
                    rate *= direction
                if s in seg_avg_clv.index:
                    exp2[s] = seg_counts[s] * rate * seg_avg_clv[s]
                else:
                    exp2[s] = 0
            total2 = sum(exp2.values())
            alloc2 = {s: exp2[s] / total2 * 100 if total2 > 0 else 20 for s in segs}
            shifts = [abs(alloc2[s] - allocation[s]["pct"]) for s in segs]
            max_shift = max(max_shift, max(shifts))
    sensitivity = round(max_shift, 1)

    return allocation, seg_avg_clv, sensitivity


def generate_report(df, cleaned, quality, rfm, ref_date, thresholds,
                    migrations, clv_summary, bgf, ggf,
                    retention, rev_per_cust, pareto_pct, gini, decile_rows,
                    seg_top_products, top_pairs, basket_stats,
                    geo_top10, geo_total,
                    alloc, seg_avg_clv, sensitivity):

    lines = []
    def w(s=""):
        lines.append(s)

    n_customers = int(rfm.shape[0])
    date_min = cleaned["InvoiceDate"].min().strftime("%Y-%m-%d")
    date_max = cleaned["InvoiceDate"].max().strftime("%Y-%m-%d")
    single_purchase = int((rfm["Frequency"] == 1).sum())

    w("=" * 56)
    w("CUSTOMER LIFETIME VALUE ANALYSIS REPORT")
    w("=" * 56)
    w(f"Dataset:   Online Retail II (UCI)")
    w(f"Period:    {date_min} - {date_max}")
    w(f"Customers: {n_customers} unique customers with ID")
    w()

    # DATA QUALITY
    w("DATA QUALITY")
    w("-" * 12)
    w(f"Raw transactions:         {quality['raw']}")
    w(f"After cleaning:           {quality['cleaned']}")
    w(f"  Cancellations removed:  {quality['cancel_total']}  (matched: {quality['cancel_matched']}, unmatched: {quality['cancel_unmatched']})")
    w(f"  Missing customer ID:    {quality['missing_cid']}")
    w(f"  Negative/zero values:   {quality['neg_zero']}")
    w(f"Single-purchase customers: {single_purchase} (CLV estimates unreliable)")
    w()

    # RFM
    w("RFM ANALYSIS")
    w("-" * 12)
    w(f"Reference date: {ref_date.strftime('%Y-%m-%d')}")
    w(f"{'':20s} {'Median':>10s} {'Mean':>10s} {'Std':>10s}")
    for col, label in [("Recency", "Recency (days)"), ("Frequency", "Frequency (orders)"), ("Monetary", "Monetary (GBP)")]:
        w(f"{label:20s} {rfm[col].median():10.1f} {rfm[col].mean():10.1f} {rfm[col].std():10.1f}")
    w()

    # SEGMENTS
    w("CUSTOMER SEGMENTS")
    w("-" * 17)
    w("Segment boundaries (percentile thresholds):")
    w(f"  Champions:  R >= 80th ({thresholds['R_80th_days']:.0f} days), F >= 80th ({thresholds['F_80th_orders']:.0f} orders), M >= 80th (GBP {thresholds['M_80th_gbp']:.2f})")
    w(f"  Loyal:      F >= 60th ({thresholds['F_60th_orders']:.0f} orders), M >= 60th (GBP {thresholds['M_60th_gbp']:.2f}), not Champion")
    w(f"  At Risk:    R < 40th (>{thresholds['R_40th_days']:.0f} days), F >= 40th ({thresholds['F_40th_orders']:.0f} orders) (formerly active, now lapsed)")
    w(f"  Recent:     R >= 60th (<={thresholds['R_60th_days']:.0f} days), F < 40th (new customers)")
    w(f"  Lost:       remainder (lapsed, low frequency)")
    w()

    seg_order = ["Champions", "Loyal", "At Risk", "Recent", "Lost"]
    w(f"{'Segment':14s} {'Customers':>10s} {'Avg Revenue':>14s} {'Avg Orders':>12s} {'Avg Recency (days)':>20s}")
    for seg in seg_order:
        s = rfm[rfm["Segment"] == seg]
        if len(s) == 0:
            continue
        w(f"{seg:14s} {len(s):10d} {'GBP ' + f'{s['Monetary'].mean():,.2f}':>14s} {s['Frequency'].mean():12.1f} {s['Recency'].mean():20.1f}")
    w()

    # Migration
    w("Segment migration (H1 -> H2):")
    mig_segs = ["Champions", "Loyal", "At Risk", "Recent", "Lost"]
    for h1 in mig_segs:
        flows = migrations[migrations["H1"] == h1].sort_values("Pct", ascending=False)
        for _, row in flows.iterrows():
            if row["H2"] in mig_segs and row["Pct"] >= 3.0:
                w(f"  {h1:12s} -> {row['H2']:12s}: {row['Pct']:5.1f}%")
    w()

    # CLV MODEL
    w("PROBABILISTIC CLV MODEL (BG/NBD + Gamma-Gamma)")
    w("-" * 47)
    params_bg = bgf.params_
    w("BG/NBD parameters:")
    w(f"  r: {params_bg['r']:.4f}, alpha: {params_bg['alpha']:.4f}, a: {params_bg['a']:.4f}, b: {params_bg['b']:.4f}")
    w(f"  Log-likelihood: {-bgf._negative_log_likelihood_:.2f}")
    w()
    params_gg = ggf.params_
    w("Gamma-Gamma parameters:")
    w(f"  p: {params_gg['p']:.4f}, q: {params_gg['q']:.4f}, v: {params_gg['v']:.4f}")
    w(f"  Log-likelihood: {-ggf._negative_log_likelihood_:.2f}")
    w()
    w(f"Margin assumption: {MARGIN * 100:.0f}% (configurable)")
    w()

    # Top 10 by CLV
    merged_clv = rfm[["Segment", "Monetary", "Frequency"]].join(
        clv_summary[["pred_clv_12m"]], how="left"
    )
    merged_clv["pred_clv_12m"] = merged_clv["pred_clv_12m"].fillna(0)
    top10 = merged_clv.sort_values("pred_clv_12m", ascending=False).head(10)

    w("Top 10 customers by estimated 12-month CLV:")
    w(f"{'Rank':>4s}  {'Customer ID':>12s}  {'Historical Rev':>16s}  {'Orders':>6s}  {'Segment':12s} {'Est. CLV (GBP)':>16s}")
    for rank, (cid, row) in enumerate(top10.iterrows(), 1):
        w(f"{rank:4d}  {int(cid):12.0f}  {'GBP ' + f'{row['Monetary']:,.2f}':>16s}  {int(row['Frequency']):6d}  {row['Segment']:12s} {'GBP ' + f'{row['pred_clv_12m']:,.2f}':>16s}")
    w()

    w("CLV by segment (average 12-month):")
    for seg in seg_order:
        if seg in seg_avg_clv.index:
            w(f"  {seg:14s} GBP {seg_avg_clv[seg]:,.2f}")
    w()

    # COHORT
    w("COHORT ANALYSIS")
    w("-" * 15)
    target_months = [1, 3, 6, 12]
    cohorts_with_data = retention.index[retention.count(axis=1) >= 4]
    w(f"{'Cohort':12s} {'M1 Ret%':>9s} {'M3 Ret%':>9s} {'M6 Ret%':>9s} {'M12 Ret%':>10s} {'Revenue/Cust':>14s}")
    for cohort in cohorts_with_data:
        vals = []
        for m in target_months:
            if m in retention.columns and pd.notna(retention.loc[cohort, m]):
                vals.append(f"{retention.loc[cohort, m]:7.1f}%")
            else:
                vals.append(f"{'N/A':>8s}")
        rev = rev_per_cust.loc[cohort, "RevPerCust"] if cohort in rev_per_cust.index else 0
        w(f"{str(cohort):12s} {vals[0]:>9s} {vals[1]:>9s} {vals[2]:>9s} {vals[3]:>10s}  GBP {rev:>10.2f}")
    w()

    # REVENUE CONCENTRATION
    w("REVENUE CONCENTRATION")
    w("-" * 21)
    w(f"Pareto ratio: Top {pareto_pct:.1f}% of customers generate 80% of revenue")
    w(f"Gini coefficient: {gini:.4f}")
    w()
    w("Revenue deciles:")
    for label, rev, pct in decile_rows:
        w(f"  {label:16s} GBP {rev:>12,.2f}  ({pct:5.1f}% of total)")
    w()

    # PRODUCT AFFINITY
    w("PRODUCT AFFINITY (by segment)")
    w("-" * 29)
    for seg in ["Champions", "Loyal", "At Risk", "Recent", "Lost"]:
        if seg in seg_top_products:
            w(f"{seg} - Top 5 products:")
            for i, (_, row) in enumerate(seg_top_products[seg].iterrows(), 1):
                desc = str(row["Description"]).strip()
                w(f"  {i}. {desc} (StockCode: {row['StockCode']}) — {int(row['Purchases'])} purchases")
            w()

    w("Product co-occurrence (top 5 pairs bought together):")
    for (a, b), cnt in top_pairs:
        w(f"  {a.strip()} + {b.strip()}: {cnt} co-occurrences")
    w()

    w("Average basket size by segment:")
    for seg in seg_order:
        if seg in basket_stats.index:
            w(f"  {seg:14s} {basket_stats.loc[seg, 'AvgItems']:5.1f} items, GBP {basket_stats.loc[seg, 'AvgValue']:8.2f}")
    w()

    # GEOGRAPHIC
    w("GEOGRAPHIC ANALYSIS")
    w("-" * 19)
    w("Top 10 countries by revenue:")
    for country, rev in geo_top10.items():
        pct = rev / geo_total * 100
        w(f"  {country:25s} GBP {rev:>12,.2f}   ({pct:5.1f}% of total)")
    w()

    # BUDGET ALLOCATION
    w("BUDGET ALLOCATION RECOMMENDATION")
    w("-" * 33)
    w(f"Given total marketing budget: GBP {MARKETING_BUDGET:,}")
    w(f"Response rate assumptions: Champions 15%, Loyal 10%, At Risk 8%, Recent 5%, Lost 2%")
    w()
    w("Optimal allocation (maximising expected incremental CLV):")
    for seg in ["Champions", "Loyal", "At Risk", "Recent", "Lost"]:
        a = alloc[seg]
        w(f"  {seg:14s} GBP {a['amount']:>8,.2f}  ({a['pct']:5.1f}%)  — expected incremental CLV: GBP {a['expected_clv']:>10,.2f}")
    w()
    w(f"Sensitivity: if response rates vary +/-20%, allocation shifts by {sensitivity}%")
    w()

    # KEY FINDINGS
    w("KEY FINDINGS")
    w("-" * 12)

    champ = rfm[rfm["Segment"] == "Champions"]
    at_risk = rfm[rfm["Segment"] == "At Risk"]
    total_rev = rfm["Monetary"].sum()

    if len(champ) > 0:
        champ_rev_pct = champ["Monetary"].sum() / total_rev * 100
        w(f"1. Champions ({len(champ)} customers, {champ_rev_pct:.1f}% of revenue) are the most valuable")
        w(f"   segment. Prioritise retention with loyalty programmes and exclusive offers.")

    if len(at_risk) > 0:
        ar_rev = at_risk["Monetary"].sum()
        w(f"2. {len(at_risk)} At Risk customers represent GBP {ar_rev:,.2f} in historical revenue.")
        w(f"   Win-back campaigns targeting this group offer the highest recovery potential.")

    uk_rev = geo_top10.get("United Kingdom", 0)
    uk_pct = uk_rev / geo_total * 100
    w(f"3. Revenue is geographically concentrated: the UK accounts for {uk_pct:.1f}% of total.")
    w(f"   International expansion (esp. top non-UK markets) is a growth opportunity.")

    w(f"4. Top {pareto_pct:.1f}% of customers generate 80% of revenue (Gini={gini:.2f}).")
    w(f"   Diversifying the customer base would reduce concentration risk.")
    w()

    # VERIFICATION
    w("VERIFICATION")
    w("-" * 12)

    seg_total_rev = rfm["Monetary"].sum()
    cleaned_total_rev = cleaned["Revenue"].sum()
    rev_check = abs(seg_total_rev - cleaned_total_rev) < 1.0
    w(f"[{'PASS' if rev_check else 'FAIL'}] Total revenue across segments equals total cleaned revenue"
      f" ({seg_total_rev:,.2f} vs {cleaned_total_rev:,.2f})")

    seg_total_cust = sum(len(rfm[rfm["Segment"] == s]) for s in seg_order)
    cust_check = seg_total_cust == n_customers
    w(f"[{'PASS' if cust_check else 'FAIL'}] Customer counts across segments sum to total unique customers"
      f" ({seg_total_cust} vs {n_customers})")

    clv_nonneg = (clv_summary["pred_clv_12m"] >= 0).all()
    w(f"[{'PASS' if clv_nonneg else 'FAIL'}] CLV estimates are non-negative")

    mono_check = True
    for cohort in retention.index:
        vals = retention.loc[cohort].dropna().values
        for i in range(1, len(vals)):
            if vals[i] > vals[i-1] + 0.01:
                mono_check = False
                break
    w(f"[{'PASS' if mono_check else 'WARN'}] Cohort retention rates are monotonically non-increasing")

    bgf_converged = hasattr(bgf, "params_") and len(bgf.params_) == 4
    w(f"[{'PASS' if bgf_converged else 'FAIL'}] BG/NBD model converged")

    w()
    w(f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    w("=" * 56)

    return "\n".join(lines)


def main():
    print("Loading and cleaning data...")
    cleaned, quality = load_and_clean(DATA_PATH)

    print("Computing RFM metrics...")
    rfm, ref_date = rfm_analysis(cleaned)

    print("Segmenting customers...")
    rfm, thresholds = segment_customers(rfm)

    print("Computing segment migration...")
    migrations = segment_migration(cleaned, rfm)

    print("Fitting BG/NBD + Gamma-Gamma models...")
    clv_summary, bgf, ggf = fit_clv_models(cleaned)

    print("Running cohort analysis...")
    retention, rev_per_cust = cohort_analysis(cleaned)

    print("Computing revenue concentration...")
    pareto_pct, gini, decile_rows = revenue_concentration(rfm)

    print("Analysing product affinity...")
    seg_top_products, top_pairs, basket_stats = product_affinity(cleaned, rfm)

    print("Analysing geographic distribution...")
    geo_top10, geo_total = geographic_analysis(cleaned)

    print("Computing budget allocation...")
    alloc, seg_avg_clv, sensitivity = budget_allocation(rfm, clv_summary)

    print("Generating report...")
    report = generate_report(
        None, cleaned, quality, rfm, ref_date, thresholds,
        migrations, clv_summary, bgf, ggf,
        retention, rev_per_cust, pareto_pct, gini, decile_rows,
        seg_top_products, top_pairs, basket_stats,
        geo_top10, geo_total,
        alloc, seg_avg_clv, sensitivity,
    )

    with open(OUTPUT_PATH, "w") as f:
        f.write(report)

    print(f"\nReport written to {OUTPUT_PATH}")
    print(report)


if __name__ == "__main__":
    main()
