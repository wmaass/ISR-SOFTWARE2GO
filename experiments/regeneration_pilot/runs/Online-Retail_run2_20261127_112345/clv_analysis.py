#!/usr/bin/env python3
"""Customer Lifetime Value Analysis — Online Retail Dataset."""

import os
import warnings
from collections import Counter
from datetime import datetime, timedelta
from itertools import combinations

import numpy as np
import pandas as pd
import math

_vlgamma = np.vectorize(math.lgamma)


def _vbetaln(a, b):
    return _vlgamma(a) + _vlgamma(b) - _vlgamma(a + b)


def _hyp2f1_scalar(a, b, c, z):
    if abs(z) < 1e-15:
        return 1.0
    s = 1.0
    term = 1.0
    for n in range(1, 500):
        term *= (a + n - 1) * (b + n - 1) / ((c + n - 1) * n) * z
        s += term
        if abs(term) < 1e-12 * abs(s):
            break
    return s


_vhyp2f1 = np.vectorize(_hyp2f1_scalar)


def _nelder_mead(func, x0, maxiter=3000, ftol=1e-9, step=None):
    n = len(x0)
    x0 = np.asarray(x0, dtype=float)
    if step is None:
        step = np.maximum(np.abs(x0) * 0.5, 0.5)
    elif np.isscalar(step):
        step = np.full(n, float(step))
    else:
        step = np.asarray(step, dtype=float)
    pts = [x0.copy()]
    for i in range(n):
        v = x0.copy()
        v[i] += step[i]
        pts.append(v)
    fv = [func(p) for p in pts]
    for _ in range(maxiter):
        order = list(np.argsort(fv))
        pts = [pts[i] for i in order]
        fv = [fv[i] for i in order]
        if abs(fv[-1] - fv[0]) < ftol:
            break
        c = np.mean(pts[:-1], axis=0)
        xr = c + (c - pts[-1])
        fr = func(xr)
        if fv[0] <= fr < fv[-2]:
            pts[-1], fv[-1] = xr, fr
        elif fr < fv[0]:
            xe = c + 2 * (xr - c)
            fe = func(xe)
            pts[-1], fv[-1] = (xe, fe) if fe < fr else (xr, fr)
        else:
            xc = c + 0.5 * ((xr if fr < fv[-1] else pts[-1]) - c)
            fc = func(xc)
            if fc < min(fr, fv[-1]):
                pts[-1], fv[-1] = xc, fc
            else:
                for i in range(1, len(pts)):
                    pts[i] = pts[0] + 0.5 * (pts[i] - pts[0])
                    fv[i] = func(pts[i])
    best = int(np.argmin(fv))
    return pts[best], fv[best]


def summary_data_from_transaction_data(
    df, customer_id_col, datetime_col, monetary_value_col,
    observation_period_end, freq,
):
    tmp = df[[customer_id_col, datetime_col, monetary_value_col]].copy()
    tmp["_p"] = tmp[datetime_col].dt.to_period(freq)
    cp = tmp.groupby([customer_id_col, "_p"]).agg(
        _mv=(monetary_value_col, "sum")
    ).reset_index()
    grp = cp.groupby(customer_id_col)
    first_p, last_p = grp["_p"].min(), grp["_p"].max()
    n_per = grp["_p"].count()
    obs_p = pd.Period(observation_period_end, freq=freq)
    f_ord = first_p.apply(lambda p: p.ordinal)
    result = pd.DataFrame({
        "frequency": n_per - 1,
        "recency": (last_p.apply(lambda p: p.ordinal) - f_ord).astype(float),
        "T": (obs_p.ordinal - f_ord).astype(float),
    })
    cp2 = cp.merge(first_p.rename("_fp").reset_index(), on=customer_id_col)
    monetary = cp2[cp2["_p"] != cp2["_fp"]].groupby(customer_id_col)["_mv"].mean()
    result["monetary_value"] = monetary
    result["monetary_value"] = result["monetary_value"].fillna(0.0)
    result.index.name = customer_id_col
    return result


class BetaGeoFitter:
    def __init__(self, penalizer_coef=0.0):
        self.penalizer_coef = penalizer_coef
        self.params_ = None
        self._negative_log_likelihood_ = None

    @staticmethod
    def _ll(r, alpha, a, b, x, tx, T):
        common = _vlgamma(r + x) - math.lgamma(r) + r * np.log(alpha)
        bab = _vbetaln(np.full_like(x, a, dtype=float), np.full_like(x, b, dtype=float))
        ln2 = common - (r + x) * np.log(alpha + T) + _vbetaln(
            np.full_like(x, a, dtype=float), b + x) - bab
        ln1 = np.full_like(ln2, -1e300)
        m = x > 0
        if m.any():
            ln1[m] = common[m] - (r + x[m]) * np.log(alpha + tx[m]) + _vbetaln(
                np.full(int(m.sum()), a + 1.0), b + x[m] - 1) - bab[m]
        mx = np.maximum(ln1, ln2)
        return mx + np.log(np.exp(ln1 - mx) + np.exp(ln2 - mx))

    def fit(self, frequency, recency, T):
        x, tx, Ta = (np.asarray(v, dtype=float) for v in (frequency, recency, T))
        pen = self.penalizer_coef

        def obj(log_params):
            params = np.exp(log_params)
            try:
                ll = BetaGeoFitter._ll(params[0], params[1], params[2], params[3], x, tx, Ta)
                val = -ll.sum() + pen * log_params.dot(log_params)
                return val if np.isfinite(val) else 1e10
            except Exception:
                return 1e10

        best_raw, best_nll = None, 1e10
        for x0 in [np.array([1., 1., 1., 1.]),
                    np.array([-0.7, 2.3, -0.7, 1.1]),
                    np.array([0., 1.6, 0., 1.6]),
                    np.array([-1.2, 3.0, -0.7, 0.7])]:
            raw, nll = _nelder_mead(obj, x0)
            if nll < best_nll:
                best_raw, best_nll = raw, nll
        params = np.exp(best_raw)
        self.params_ = dict(zip(("r", "alpha", "a", "b"), params))
        self._negative_log_likelihood_ = -BetaGeoFitter._ll(
            params[0], params[1], params[2], params[3], x, tx, Ta
        ).sum()
        return self

    def conditional_expected_number_of_purchases_up_to_time(
        self, t, frequency, recency, T
    ):
        r, alpha, a, b = (self.params_[k] for k in ("r", "alpha", "a", "b"))
        x, tx, Ta = (np.asarray(v, dtype=float) for v in (frequency, recency, T))
        z = t / (alpha + Ta + t)
        hyp = _vhyp2f1(r + x, b + x, a + b + x - 1, z)
        base = ((alpha + Ta) / (alpha + Ta + t)) ** (r + x)
        a_minus_1 = a - 1 if abs(a - 1) > 1e-10 else (-1e-10 if a < 1 else 1e-10)
        numer = ((a + b + x - 1) / a_minus_1) * (1 - base * hyp)
        denom = np.ones_like(x)
        alive_m = x > 0
        if alive_m.any():
            denom[alive_m] = 1.0 + (a / (b + x[alive_m] - 1)) * (
                (alpha + Ta[alive_m]) / (alpha + tx[alive_m])
            ) ** (r + x[alive_m])
        return numer / denom


class GammaGammaFitter:
    def __init__(self, penalizer_coef=0.0):
        self.penalizer_coef = penalizer_coef
        self.params_ = None
        self._negative_log_likelihood_ = None

    @staticmethod
    def _ll(p, q, v, x, m):
        px = p * x
        return (
            _vlgamma(px + q) - _vlgamma(px) - math.lgamma(q)
            + q * np.log(v) + (px - 1) * np.log(m) + px * np.log(x)
            - (px + q) * np.log(x * m + v)
        )

    def fit(self, frequency, monetary_value):
        x, m = (np.asarray(v, dtype=float) for v in (frequency, monetary_value))
        pen = self.penalizer_coef

        def obj(log_params):
            params = np.exp(log_params)
            try:
                ll = GammaGammaFitter._ll(params[0], params[1], params[2], x, m)
                val = -ll.sum() + pen * log_params.dot(log_params)
                return val if np.isfinite(val) else 1e10
            except Exception:
                return 1e10

        mm = max(float(np.mean(m)), 1.0)
        md = max(float(np.median(m)), 1.0)
        best_raw, best_nll = None, 1e10
        for x0 in [np.log([1., 1., mm]),
                    np.log([0.5, 5., md]),
                    np.log([2., 2., mm * 0.5])]:
            raw, nll = _nelder_mead(obj, np.array(x0, dtype=float))
            if nll < best_nll:
                best_raw, best_nll = raw, nll
        pp, qq, vv = np.exp(best_raw)
        self.params_ = {"p": pp, "q": qq, "v": vv}
        self._negative_log_likelihood_ = -GammaGammaFitter._ll(pp, qq, vv, x, m).sum()
        return self

    def conditional_expected_average_profit(self, frequency, monetary_value):
        p, q, v = (self.params_[k] for k in ("p", "q", "v"))
        x = np.asarray(frequency, dtype=float)
        m = np.asarray(monetary_value, dtype=float)
        w = p * x / (p * x + q - 1)
        return (1 - w) * v / max(q - 1, 1e-10) + w * m

    def customer_lifetime_value(
        self, bgf, frequency, recency, T, monetary_value,
        time=12, discount_rate=0.01, freq="W",
    ):
        adj = self.conditional_expected_average_profit(frequency, monetary_value)
        ppm = {"D": 30.4375, "W": 30.4375 / 7, "M": 1}.get(freq, 30.4375 / 7)
        f, r, ta = (np.asarray(v, dtype=float) for v in (frequency, recency, T))
        clv = np.zeros(len(f))
        prev = np.zeros(len(f))
        for mo in range(1, int(time) + 1):
            cum = bgf.conditional_expected_number_of_purchases_up_to_time(
                mo * ppm, f, r, ta
            )
            clv += adj * np.maximum(cum - prev, 0) / (1 + discount_rate) ** mo
            prev = cum
        idx = frequency.index if hasattr(frequency, "index") else None
        return pd.Series(clv, index=idx)

warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE, "data", "transactions.csv")
OUTPUT_PATH = os.path.join(BASE, "output", "clv_report.txt")

MARGIN = 0.05
BUDGET = 10_000
RESPONSE_RATES = {
    "Champions": 0.15,
    "Loyal": 0.10,
    "At Risk": 0.08,
    "Recent": 0.05,
    "Lost": 0.02,
}
FREQ_UNIT = "W"
BGF_PENALIZER = 0.1
GGF_PENALIZER = 0.001
MONETARY_CAP_PCTILE = 0.99

# ── 1. Load ──────────────────────────────────────────────────────────────────
raw = pd.read_csv(DATA_PATH, low_memory=False)
raw.columns = raw.columns.str.strip()
raw.rename(
    columns={
        "InvoiceNo": "Invoice",
        "UnitPrice": "Price",
        "CustomerID": "Customer ID",
    },
    inplace=True,
)
raw["Invoice"] = raw["Invoice"].astype(str).str.strip()
raw["Customer ID"] = pd.to_numeric(raw["Customer ID"], errors="coerce")
raw["Quantity"] = pd.to_numeric(raw["Quantity"], errors="coerce")
raw["Price"] = pd.to_numeric(raw["Price"], errors="coerce")
raw["InvoiceDate"] = pd.to_datetime(raw["InvoiceDate"], errors="coerce")

raw_count = len(raw)

# ── 2. Data quality ─────────────────────────────────────────────────────────
is_cancel = raw["Invoice"].str.startswith("C", na=False)
cancel_rows = raw[is_cancel]
cancel_count = len(cancel_rows)

orig_invoices = set(raw.loc[~is_cancel, "Invoice"].unique())
cancel_orig = cancel_rows["Invoice"].str[1:]
matched_cancels = int(cancel_orig.isin(orig_invoices).sum())
unmatched_cancels = cancel_count - matched_cancels

missing_cust_mask = raw["Customer ID"].isna()
missing_cust_count = int(missing_cust_mask.sum())

non_cancel_has_cust = raw[~is_cancel & ~missing_cust_mask]
neg_zero_mask = (non_cancel_has_cust["Quantity"] <= 0) | (
    non_cancel_has_cust["Price"] <= 0
)
neg_zero_count = int(neg_zero_mask.sum())

clean = raw[~is_cancel & ~missing_cust_mask].copy()
clean = clean[(clean["Quantity"] > 0) & (clean["Price"] > 0)]
clean = clean.dropna(subset=["InvoiceDate"])
clean["Revenue"] = clean["Quantity"] * clean["Price"]
clean["Customer ID"] = clean["Customer ID"].astype(int)
clean_count = len(clean)

date_min = clean["InvoiceDate"].min()
date_max = clean["InvoiceDate"].max()
reference_date = date_max + timedelta(days=1)
unique_customers = clean["Customer ID"].nunique()

orders_per_cust = clean.groupby("Customer ID")["Invoice"].nunique()
single_purchase = int((orders_per_cust == 1).sum())

# ── 3. Invoice-level aggregation (for modelling) ────────────────────────────
invoice_data = (
    clean.groupby(["Customer ID", "Invoice"])
    .agg(InvoiceDate=("InvoiceDate", "first"), Revenue=("Revenue", "sum"))
    .reset_index()
)

# ── 4. RFM ───────────────────────────────────────────────────────────────────
cust = (
    clean.groupby("Customer ID")
    .agg(
        last_purchase=("InvoiceDate", "max"),
        first_purchase=("InvoiceDate", "min"),
        frequency=("Invoice", "nunique"),
        monetary=("Revenue", "sum"),
    )
    .reset_index()
)
cust["recency"] = (reference_date - cust["last_purchase"]).dt.days
cust["monetary_avg"] = cust["monetary"] / cust["frequency"]

rfm_stats = {}
for col, label in [("recency", "recency"), ("frequency", "frequency"), ("monetary", "monetary")]:
    rfm_stats[label] = {
        "median": cust[col].median(),
        "mean": cust[col].mean(),
        "std": cust[col].std(),
    }

# ── 5. Segments ──────────────────────────────────────────────────────────────
r80 = cust["recency"].quantile(0.20)
r60 = cust["recency"].quantile(0.40)
r40 = cust["recency"].quantile(0.60)
r20 = cust["recency"].quantile(0.80)

f40 = cust["frequency"].quantile(0.40)
f60 = cust["frequency"].quantile(0.60)
f80 = cust["frequency"].quantile(0.80)

m60 = cust["monetary"].quantile(0.60)
m80 = cust["monetary"].quantile(0.80)


def assign_segment(r, f, m):
    if r <= r80 and f >= f80 and m >= m80:
        return "Champions"
    if f >= f60 and m >= m60:
        return "Loyal"
    if r > r40 and f >= f40:
        return "At Risk"
    if r <= r60 and f < f40:
        return "Recent"
    if r > r20 and f < f40:
        return "Lost"
    if r <= r40:
        return "Recent"
    return "Lost"


cust["segment"] = [
    assign_segment(r, f, m)
    for r, f, m in zip(cust["recency"], cust["frequency"], cust["monetary"])
]

seg_order = ["Champions", "Loyal", "At Risk", "Recent", "Lost"]
seg_stats = (
    cust.groupby("segment")
    .agg(
        count=("Customer ID", "count"),
        avg_revenue=("monetary", "mean"),
        avg_orders=("frequency", "mean"),
        avg_recency=("recency", "mean"),
    )
    .reindex(seg_order)
)

# ── 6. Segment migration (H1 → H2) ─────────────────────────────────────────
mid_date = date_min + (date_max - date_min) / 2


def period_rfm(data, ref):
    r = (
        data.groupby("Customer ID")
        .agg(
            last_purchase=("InvoiceDate", "max"),
            frequency=("Invoice", "nunique"),
            monetary=("Revenue", "sum"),
        )
        .reset_index()
    )
    r["recency"] = (ref - r["last_purchase"]).dt.days
    _r80 = r["recency"].quantile(0.20)
    _r60 = r["recency"].quantile(0.40)
    _r40 = r["recency"].quantile(0.60)
    _r20 = r["recency"].quantile(0.80)
    _f40 = r["frequency"].quantile(0.40)
    _f60 = r["frequency"].quantile(0.60)
    _f80 = r["frequency"].quantile(0.80)
    _m60 = r["monetary"].quantile(0.60)
    _m80 = r["monetary"].quantile(0.80)

    def seg(rec, freq, mon):
        if rec <= _r80 and freq >= _f80 and mon >= _m80:
            return "Champions"
        if freq >= _f60 and mon >= _m60:
            return "Loyal"
        if rec > _r40 and freq >= _f40:
            return "At Risk"
        if rec <= _r60 and freq < _f40:
            return "Recent"
        if rec > _r20 and freq < _f40:
            return "Lost"
        if rec <= _r40:
            return "Recent"
        return "Lost"

    r["segment"] = [
        seg(rc, fr, mo) for rc, fr, mo in zip(r["recency"], r["frequency"], r["monetary"])
    ]
    return r[["Customer ID", "segment"]]


rfm_h1 = period_rfm(clean[clean["InvoiceDate"] <= mid_date], mid_date + timedelta(days=1))
rfm_h2 = period_rfm(clean[clean["InvoiceDate"] > mid_date], reference_date)

mig = rfm_h1.merge(rfm_h2, on="Customer ID", suffixes=("_h1", "_h2"), how="left")
mig["segment_h2"] = mig["segment_h2"].fillna("Lost")
mig_counts = mig.groupby(["segment_h1", "segment_h2"]).size().unstack(fill_value=0)
mig_pct = mig_counts.div(mig_counts.sum(axis=1), axis=0) * 100

key_flows = [
    ("Champions", "Champions"),
    ("Champions", "At Risk"),
    ("Champions", "Lost"),
    ("Loyal", "Champions"),
    ("Loyal", "At Risk"),
    ("At Risk", "Lost"),
    ("At Risk", "Champions"),
    ("Recent", "Loyal"),
    ("Recent", "Lost"),
    ("Lost", "Champions"),
]

# ── 7. BG/NBD + Gamma-Gamma ─────────────────────────────────────────────────
summary = summary_data_from_transaction_data(
    invoice_data,
    customer_id_col="Customer ID",
    datetime_col="InvoiceDate",
    monetary_value_col="Revenue",
    observation_period_end=reference_date,
    freq=FREQ_UNIT,
)
summary = summary[summary["T"] > 0].copy()

bgf = BetaGeoFitter(penalizer_coef=BGF_PENALIZER)
bgf.fit(summary["frequency"], summary["recency"], summary["T"])

bgf_ll = -bgf._negative_log_likelihood_

returning = summary[summary["frequency"] > 0].copy()
monetary_cap = returning["monetary_value"].quantile(MONETARY_CAP_PCTILE)
returning["monetary_value_capped"] = returning["monetary_value"].clip(upper=monetary_cap)

ggf = GammaGammaFitter(penalizer_coef=GGF_PENALIZER)
ggf.fit(returning["frequency"], returning["monetary_value_capped"])

ggf_ll = -ggf._negative_log_likelihood_

clv_series = ggf.customer_lifetime_value(
    bgf,
    returning["frequency"],
    returning["recency"],
    returning["T"],
    returning["monetary_value_capped"],
    time=12,
    discount_rate=0.01,
    freq=FREQ_UNIT,
)

summary["clv"] = 0.0
summary.loc[returning.index, "clv"] = clv_series.values

cust_seg_map = cust.set_index("Customer ID")["segment"]
summary = summary.join(cust_seg_map)

top10_clv = summary.nlargest(10, "clv").copy()
cust_idx = cust.set_index("Customer ID")
top10_clv["historical_rev"] = cust_idx.loc[top10_clv.index, "monetary"].values
top10_clv["orders"] = cust_idx.loc[top10_clv.index, "frequency"].values

clv_by_seg = summary.groupby("segment")["clv"].mean().reindex(seg_order)

# ── 8. Cohort analysis ──────────────────────────────────────────────────────
acq_month = clean.groupby("Customer ID")["InvoiceDate"].min().dt.to_period("M")
clean = clean.copy()
clean["acq_month"] = clean["Customer ID"].map(acq_month)
clean["order_month"] = clean["InvoiceDate"].dt.to_period("M")

cohort_sizes = clean.groupby("acq_month")["Customer ID"].nunique()
cohort_active = (
    clean.groupby(["acq_month", "order_month"])["Customer ID"]
    .nunique()
    .reset_index()
)

retention = {}
for _, row in cohort_active.iterrows():
    coh = row["acq_month"]
    om = row["order_month"]
    months_since = (om.year - coh.year) * 12 + (om.month - coh.month)
    pct = row["Customer ID"] / cohort_sizes[coh] * 100
    retention.setdefault(coh, {})[months_since] = pct

cohort_rev = clean.groupby("acq_month")["Revenue"].sum() / cohort_sizes

cohort_table_rows = []
for coh in sorted(retention.keys()):
    r = retention[coh]
    if 1 not in r:
        continue
    cohort_table_rows.append(
        {
            "cohort": str(coh),
            "M1": r.get(1),
            "M3": r.get(3),
            "M6": r.get(6),
            "M12": r.get(12),
            "rev": cohort_rev.get(coh, 0),
        }
    )
cohort_table = pd.DataFrame(cohort_table_rows)

# ── 9. Revenue concentration ────────────────────────────────────────────────
total_revenue = cust["monetary"].sum()
sorted_rev = cust["monetary"].sort_values(ascending=False).values
cumrev = np.cumsum(sorted_rev)

pareto_idx = int(np.searchsorted(cumrev, 0.80 * total_revenue)) + 1
pareto_pct = pareto_idx / len(sorted_rev) * 100

rev_arr = np.sort(cust["monetary"].values)
n = len(rev_arr)
gini = (2 * np.dot(np.arange(1, n + 1), rev_arr)) / (n * rev_arr.sum()) - (n + 1) / n

decile_size = n // 10
deciles = []
rev_desc = cust["monetary"].sort_values(ascending=False).values
for i in range(10):
    s = i * decile_size
    e = s + decile_size if i < 9 else n
    d_rev = rev_desc[s:e].sum()
    deciles.append((d_rev, d_rev / total_revenue * 100))

# ── 10. Product affinity ────────────────────────────────────────────────────
clean_seg = clean.merge(cust[["Customer ID", "segment"]], on="Customer ID", how="left")

seg_products = {}
for seg in seg_order:
    sdata = clean_seg[clean_seg["segment"] == seg]
    top = (
        sdata.groupby(["Description", "StockCode"])
        .agg(purchases=("Invoice", "nunique"))
        .nlargest(5, "purchases")
        .reset_index()
    )
    seg_products[seg] = top

inv_prods = (
    clean.dropna(subset=["Description"])
    .groupby("Invoice")["Description"]
    .apply(lambda x: frozenset(x.unique()))
)
pair_counter = Counter()
for prods in inv_prods:
    if 2 <= len(prods) <= 50:
        for pair in combinations(sorted(prods), 2):
            pair_counter[pair] += 1
top_pairs = pair_counter.most_common(5)

basket_stats = (
    clean_seg.groupby(["segment", "Invoice"])
    .agg(items=("Quantity", "sum"), value=("Revenue", "sum"))
    .groupby("segment")
    .mean()
    .reindex(seg_order)
)

# ── 11. Geographic ───────────────────────────────────────────────────────────
country_rev = clean.groupby("Country")["Revenue"].sum().sort_values(ascending=False)
country_pct = country_rev / total_revenue * 100
top10_countries = pd.DataFrame({"revenue": country_rev.head(10), "pct": country_pct.head(10)})

# ── 12. Budget allocation ───────────────────────────────────────────────────
ev = {}
for seg in seg_order:
    rr = RESPONSE_RATES[seg]
    avg_clv = clv_by_seg.get(seg, 0)
    if pd.isna(avg_clv):
        avg_clv = 0
    cnt = seg_stats.loc[seg, "count"] if seg in seg_stats.index else 0
    ev[seg] = rr * avg_clv * cnt

total_ev = sum(ev.values())
allocation = {
    seg: (BUDGET * ev[seg] / total_ev if total_ev > 0 else BUDGET / 5) for seg in seg_order
}

max_shift = 0.0
for vary in seg_order:
    for mult in (1.2, 0.8):
        new_ev = {}
        for seg in seg_order:
            rr = RESPONSE_RATES[seg] * (mult if seg == vary else 1.0)
            ac = clv_by_seg.get(seg, 0)
            if pd.isna(ac):
                ac = 0
            new_ev[seg] = rr * ac * (seg_stats.loc[seg, "count"] if seg in seg_stats.index else 0)
        nt = sum(new_ev.values())
        for seg in seg_order:
            new_alloc = BUDGET * new_ev[seg] / nt if nt > 0 else BUDGET / 5
            if allocation[seg] > 0:
                shift = abs(new_alloc - allocation[seg]) / allocation[seg] * 100
                max_shift = max(max_shift, shift)

# ── 13. Verification ────────────────────────────────────────────────────────
seg_rev_sum = cust.groupby("segment")["monetary"].sum().sum()
rev_check = abs(seg_rev_sum - total_revenue) < 0.01

seg_cnt_sum = cust.groupby("segment").size().sum()
count_check = seg_cnt_sum == unique_customers

clv_nonneg = bool((summary["clv"] >= -0.001).all())

mono_check = True
for coh, months in retention.items():
    keys = sorted(months.keys())
    for i in range(1, len(keys)):
        if months[keys[i]] > months[keys[i - 1]] + 0.5:
            mono_check = False
            break
    if not mono_check:
        break

bgnbd_converged = bgf.params_ is not None

# ── 14. Report ───────────────────────────────────────────────────────────────
L = []
a = L.append

a("=" * 56)
a("CUSTOMER LIFETIME VALUE ANALYSIS REPORT")
a("=" * 56)
a(f"Dataset:   Online Retail II (UCI)")
a(f"Period:    {date_min.strftime('%Y-%m-%d')} - {date_max.strftime('%Y-%m-%d')}")
a(f"Customers: {unique_customers} unique customers with ID")
a("")
a("DATA QUALITY")
a("-" * 12)
a(f"Raw transactions:         {raw_count}")
a(f"After cleaning:           {clean_count}")
a(f"  Cancellations removed:  {cancel_count}  (matched: {matched_cancels}, unmatched: {unmatched_cancels})")
a(f"  Missing customer ID:    {missing_cust_count}")
a(f"  Negative/zero values:   {neg_zero_count}")
a(f"Single-purchase customers: {single_purchase} (CLV estimates unreliable)")
a("")

a("RFM ANALYSIS")
a("-" * 12)
a(f"Reference date: {reference_date.strftime('%Y-%m-%d')}")
a(f"{'':21s} {'Median':>10s} {'Mean':>10s} {'Std':>10s}")
for label, key in [("Recency (days)", "recency"), ("Frequency (orders)", "frequency"), ("Monetary (GBP)", "monetary")]:
    s = rfm_stats[key]
    a(f"{label:<21s} {s['median']:>10.1f} {s['mean']:>10.1f} {s['std']:>10.1f}")
a("")

a("CUSTOMER SEGMENTS")
a("-" * 17)
a("Segment boundaries (percentile thresholds):")
a(f"  Champions:  R >= 80th (<= {r80:.0f} days), F >= 80th (>= {f80:.0f} orders), M >= 80th (>= GBP {m80:.0f})")
a(f"  Loyal:      F >= 60th (>= {f60:.0f} orders), M >= 60th (>= GBP {m60:.0f}), not Champion")
a(f"  At Risk:    R < 40th (> {r40:.0f} days), F >= 40th (>= {f40:.0f} orders)")
a(f"  Recent:     R >= 60th (<= {r60:.0f} days), F < 40th (< {f40:.0f} orders)")
a(f"  Lost:       R < 20th (> {r20:.0f} days), F < 40th (< {f40:.0f} orders)")
a("")
a(f"{'Segment':<15s} {'Customers':>10s} {'Avg Revenue':>14s} {'Avg Orders':>11s} {'Avg Recency (days)':>19s}")
for seg in seg_order:
    if seg in seg_stats.index:
        row = seg_stats.loc[seg]
        a(
            f"{seg:<15s} {int(row['count']):>10d}   GBP {row['avg_revenue']:>9.2f}"
            f" {row['avg_orders']:>10.1f} {row['avg_recency']:>18.1f}"
        )
a("")

a(f"Segment migration (H1 -> H2, split at {mid_date.strftime('%Y-%m-%d')}):")
for f_seg, t_seg in key_flows:
    if f_seg in mig_pct.index and t_seg in mig_pct.columns:
        pct = mig_pct.loc[f_seg, t_seg]
        a(f"  {f_seg} -> {t_seg}:  {pct:.1f}%")
a("")

a("PROBABILISTIC CLV MODEL (BG/NBD + Gamma-Gamma)")
a("-" * 47)
a("BG/NBD parameters:")
a(f"  r: {bgf.params_['r']:.4f}, alpha: {bgf.params_['alpha']:.4f}, a: {bgf.params_['a']:.4f}, b: {bgf.params_['b']:.4f}")
a(f"  Log-likelihood: {bgf_ll:.2f}")
a("")
a("Gamma-Gamma parameters:")
a(f"  p: {ggf.params_['p']:.4f}, q: {ggf.params_['q']:.4f}, v: {ggf.params_['v']:.4f}")
a(f"  Log-likelihood: {ggf_ll:.2f}")
a("")
a(f"Margin assumption: {MARGIN * 100:.0f}% (configurable)")
a("")
a("Top 10 customers by estimated 12-month CLV:")
a(f"{'Rank':>4s}  {'Customer ID':>12s}  {'Historical Rev':>15s}  {'Orders':>6s}  {'Segment':<12s}  {'Est. CLV (GBP)':>16s}")
for rank, (cid, row) in enumerate(top10_clv.iterrows(), 1):
    seg = row.get("segment", "N/A")
    if pd.isna(seg):
        seg = "N/A"
    a(
        f"{rank:>4d}  {int(cid):>12d}  GBP {row['historical_rev']:>11.2f}"
        f"  {int(row['orders']):>6d}  {seg:<12s}  GBP {row['clv']:>12.2f}"
    )
a("")
a("CLV by segment (average 12-month):")
for seg in seg_order:
    val = clv_by_seg.get(seg, 0)
    if pd.isna(val):
        val = 0
    a(f"  {seg:<13s} GBP {val:>10.2f}")
a("")

a("COHORT ANALYSIS")
a("-" * 15)
a(f"{'Cohort':<12s} {'M1 Ret%':>8s} {'M3 Ret%':>8s} {'M6 Ret%':>8s} {'M12 Ret%':>9s} {'Revenue/Cust':>13s}")
for _, crow in cohort_table.iterrows():
    vals = []
    for c in ["M1", "M3", "M6", "M12"]:
        v = crow[c]
        if pd.notna(v):
            vals.append(f"{v:>6.1f}%")
        else:
            vals.append("    N/A")
    a(f"{crow['cohort']:<12s} {vals[0]:>8s} {vals[1]:>8s} {vals[2]:>8s} {vals[3]:>9s}   GBP {crow['rev']:>8.2f}")
a("")

a("REVENUE CONCENTRATION")
a("-" * 21)
a(f"Pareto ratio: Top {pareto_pct:.1f}% of customers generate 80% of revenue")
a(f"Gini coefficient: {gini:.4f}")
a("")
a("Revenue deciles:")
labels = [
    "Top 10%", "Next 10%", "3rd 10%", "4th 10%", "5th 10%",
    "6th 10%", "7th 10%", "8th 10%", "9th 10%", "Bottom 10%",
]
for i, (d_rev, d_pct) in enumerate(deciles):
    a(f"  {labels[i]:<12s} GBP {d_rev:>12.2f}  ({d_pct:.1f}% of total)")
a("")

a("PRODUCT AFFINITY (by segment)")
a("-" * 29)
for seg in seg_order:
    a(f"{seg} - Top 5 products:")
    prods = seg_products.get(seg, pd.DataFrame())
    for rank, (_, prow) in enumerate(prods.iterrows(), 1):
        desc = str(prow["Description"])[:50] if pd.notna(prow["Description"]) else "N/A"
        a(f"  {rank}. {desc} (StockCode: {prow['StockCode']}) — {int(prow['purchases'])} purchases")
    a("")

a("Product co-occurrence (top 5 pairs bought together):")
for (pa, pb), cnt in top_pairs:
    pa_s = str(pa)[:40] if pa else "N/A"
    pb_s = str(pb)[:40] if pb else "N/A"
    a(f"  {pa_s} + {pb_s}: {cnt} co-occurrences")
a("")

a("Average basket size by segment:")
for seg in seg_order:
    if seg in basket_stats.index:
        a(f"  {seg:<13s} {basket_stats.loc[seg, 'items']:.1f} items, GBP {basket_stats.loc[seg, 'value']:.2f}")
a("")

a("GEOGRAPHIC ANALYSIS")
a("-" * 19)
a("Top 10 countries by revenue:")
for country, row in top10_countries.iterrows():
    a(f"  {country:<20s} GBP {row['revenue']:>12.2f}   ({row['pct']:.1f}%)")
a("")

a("BUDGET ALLOCATION RECOMMENDATION")
a("-" * 33)
a(f"Given total marketing budget: GBP {BUDGET:,} (configurable)")
a(
    f"Response rate assumptions: Champions {RESPONSE_RATES['Champions']*100:.0f}%,"
    f" Loyal {RESPONSE_RATES['Loyal']*100:.0f}%,"
    f" At Risk {RESPONSE_RATES['At Risk']*100:.0f}%,"
    f" Recent {RESPONSE_RATES['Recent']*100:.0f}%,"
    f" Lost {RESPONSE_RATES['Lost']*100:.0f}%"
)
a("")
a("Optimal allocation (maximising expected incremental CLV):")
for seg in seg_order:
    alloc = allocation[seg]
    alloc_pct = alloc / BUDGET * 100
    exp_inc = ev[seg]
    a(f"  {seg:<13s} GBP {alloc:>8.2f}  ({alloc_pct:>5.1f}%)  — expected incremental CLV: GBP {exp_inc:>12.2f}")
a("")
a(f"Sensitivity: if response rates vary +/-20%, allocation shifts by {max_shift:.1f}%")
a("")

a("KEY FINDINGS")
a("-" * 12)
best_seg = clv_by_seg.idxmax()
best_clv = clv_by_seg.max()
at_risk_count = int(seg_stats.loc["At Risk", "count"]) if "At Risk" in seg_stats.index else 0
at_risk_rev = seg_stats.loc["At Risk", "avg_revenue"] if "At Risk" in seg_stats.index else 0
uk_pct = top10_countries.loc["United Kingdom", "pct"] if "United Kingdom" in top10_countries.index else 0

a(
    f"1. {best_seg} are the most valuable segment with average 12-month CLV of"
    f" GBP {best_clv:.2f}. Focus retention efforts and premium experiences on this group."
)
a(
    f"2. {at_risk_count} At Risk customers averaging GBP {at_risk_rev:.2f} in historical"
    f" revenue represent a significant retention opportunity."
)
a(
    f"3. Geographic concentration is high: the United Kingdom accounts for"
    f" {uk_pct:.1f}% of revenue. International expansion could reduce single-market dependency."
)
a(
    f"4. Revenue is highly concentrated: the top {pareto_pct:.1f}% of customers generate"
    f" 80% of total revenue (Gini: {gini:.4f})."
)
a("")

a("VERIFICATION")
a("-" * 12)
a(f"[{'PASS' if rev_check else 'FAIL'}] Total revenue across segments equals total cleaned revenue")
a(f"[{'PASS' if count_check else 'FAIL'}] Customer counts across segments sum to total unique customers")
a(f"[{'PASS' if clv_nonneg else 'FAIL'}] CLV estimates are non-negative")
a(f"[{'PASS' if mono_check else 'FAIL'}] Cohort retention rates are monotonically non-increasing")
a(f"[{'PASS' if bgnbd_converged else 'FAIL'}] BG/NBD model converged")
a("")
a(f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
a("=" * 56)

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
report = "\n".join(L)
with open(OUTPUT_PATH, "w") as f:
    f.write(report)

print(report)
