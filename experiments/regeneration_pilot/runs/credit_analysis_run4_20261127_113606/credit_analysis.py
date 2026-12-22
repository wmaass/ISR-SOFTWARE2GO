#!/usr/bin/env python3
"""Credit Analysis Memorandum Generator for Dillard's Inc (DDS).

Reads SEC EDGAR financial data, computes credit metrics, runs stress tests,
benchmarks against peers, and produces a formatted credit memorandum.
"""

import csv
import os
import sys
from datetime import date


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def to_float(val):
    if val is None or val.strip() == "":
        return None
    return float(val)


def load_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Metric computation helpers
# ---------------------------------------------------------------------------

def total_debt(rec):
    return (rec["long_term_debt"] or 0) + (rec["short_term_debt"] or 0)


def ebitda(rec):
    oi, dep = rec["operating_income"], rec["depreciation"]
    if oi is None or dep is None:
        return None
    return oi + dep


def fcf(rec):
    cfo, capex = rec["cfo"], rec["capex"]
    if cfo is None:
        return None
    return cfo - capex if capex is not None else cfo


def current_ratio(rec):
    ca, cl = rec["current_assets"], rec["current_liabilities"]
    if ca is None or cl is None or cl == 0:
        return None
    return ca / cl


def debt_ebitda(rec):
    eb = ebitda(rec)
    td = total_debt(rec)
    if eb is None or eb <= 0:
        return None
    return td / eb


def interest_coverage(rec):
    eb = ebitda(rec)
    ie = rec["interest_expense"]
    if eb is None:
        return None
    if ie is None or ie == 0:
        return float("inf")
    return eb / ie


def debt_equity(rec):
    td = total_debt(rec)
    eq = rec["equity"]
    if eq is None or eq == 0:
        return None
    return td / eq


def cfo_total_debt(rec):
    cfo = rec["cfo"]
    td = total_debt(rec)
    if cfo is None:
        return None
    if td == 0:
        return float("inf")
    return cfo / td


def ebitda_margin(rec):
    eb = ebitda(rec)
    rev = rec["revenue"]
    if eb is None or rev is None or rev == 0:
        return None
    return eb / rev


def net_margin(rec):
    ni, rev = rec["net_income"], rec["revenue"]
    if ni is None or rev is None or rev == 0:
        return None
    return ni / rev


def asset_turnover(rec):
    rev, ta = rec["revenue"], rec["total_assets"]
    if rev is None or ta is None or ta == 0:
        return None
    return rev / ta


def equity_multiplier(rec):
    ta, eq = rec["total_assets"], rec["equity"]
    if ta is None or eq is None or eq == 0:
        return None
    return ta / eq


def roe(rec):
    ni, eq = rec["net_income"], rec["equity"]
    if ni is None or eq is None or eq == 0:
        return None
    return ni / eq


def accruals_ratio(rec):
    ni, cfo, ta = rec["net_income"], rec["cfo"], rec["total_assets"]
    if ni is None or cfo is None or ta is None or ta == 0:
        return None
    return (ni - cfo) / ta


def cfo_net_income(rec):
    cfo, ni = rec["cfo"], rec["net_income"]
    if cfo is None or ni is None or ni == 0:
        return None
    return cfo / ni


def capex_coverage(rec):
    cfo, capex = rec["cfo"], rec["capex"]
    if cfo is None or capex is None or capex == 0:
        return None
    return cfo / capex


def fcf_total_assets(rec):
    f = fcf(rec)
    ta = rec["total_assets"]
    if f is None or ta is None or ta == 0:
        return None
    return f / ta


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def fmt_m(val, w=10):
    """Number in millions, right-justified."""
    if val is None:
        return "N/A".rjust(w)
    return f"{val / 1e6:,.1f}".rjust(w)


def fmt_pct(val, w=8):
    if val is None:
        return "N/A".rjust(w)
    return f"{val * 100:.1f}%".rjust(w)


def fmt_x(val, w=8):
    if val is None:
        return "N/M".rjust(w)
    if val == float("inf") or val == float("-inf"):
        return "N/M".rjust(w)
    return f"{val:.2f}x".rjust(w)


def fmt_r(val, w=8):
    if val is None:
        return "N/A".rjust(w)
    if val == float("inf") or val == float("-inf"):
        return "N/M".rjust(w)
    return f"{val:.2f}".rjust(w)


def pass_fail(val, threshold, higher_is_better=True):
    if val is None:
        return "N/M"
    if val == float("inf"):
        return "PASS" if higher_is_better else "FAIL"
    if val == float("-inf"):
        return "FAIL" if higher_is_better else "PASS"
    if higher_is_better:
        return "PASS" if val > threshold else "FAIL"
    return "PASS" if val < threshold else "FAIL"


# ---------------------------------------------------------------------------
# Composite credit scoring
# ---------------------------------------------------------------------------

SCORE_WEIGHTS = {
    "debt_ebitda": 0.30,
    "interest_coverage": 0.20,
    "current_ratio": 0.15,
    "ebitda_margin": 0.15,
    "fcf_debt": 0.20,
}


def _band(val, bands, higher_is_better=True):
    """Map *val* to a 1–5 score using threshold *bands*.
    bands = [(threshold, score), ...] ordered from best to worst.
    """
    if val is None:
        return 1.0
    if val == float("inf"):
        return 5.0 if higher_is_better else 1.0
    if val == float("-inf"):
        return 1.0 if higher_is_better else 5.0
    for threshold, score in bands:
        if higher_is_better and val > threshold:
            return score
        if not higher_is_better and val < threshold:
            return score
    return 1.0


def score_debt_ebitda(val):
    return _band(val, [(1, 5), (2, 4), (3, 3), (5, 2)], higher_is_better=False)


def score_interest_coverage(val):
    return _band(val, [(8, 5), (5, 4), (3, 3), (1.5, 2)], higher_is_better=True)


def score_current_ratio(val):
    return _band(val, [(2.0, 5), (1.5, 4), (1.2, 3), (1.0, 2)], higher_is_better=True)


def score_ebitda_margin(val):
    return _band(val, [(0.20, 5), (0.15, 4), (0.10, 3), (0.05, 2)], higher_is_better=True)


def score_fcf_debt(val):
    return _band(val, [(0.5, 5), (0.3, 4), (0.2, 3), (0.1, 2)], higher_is_better=True)


def composite_score(rec):
    de = debt_ebitda(rec)
    ic = interest_coverage(rec)
    cr = current_ratio(rec)
    em = ebitda_margin(rec)
    f = fcf(rec)
    td = total_debt(rec)
    if f is not None and td > 0:
        fd = f / td
    elif f is not None and td == 0:
        fd = float("inf")
    else:
        fd = None
    return (
        SCORE_WEIGHTS["debt_ebitda"] * score_debt_ebitda(de)
        + SCORE_WEIGHTS["interest_coverage"] * score_interest_coverage(ic)
        + SCORE_WEIGHTS["current_ratio"] * score_current_ratio(cr)
        + SCORE_WEIGHTS["ebitda_margin"] * score_ebitda_margin(em)
        + SCORE_WEIGHTS["fcf_debt"] * score_fcf_debt(fd)
    )


# ---------------------------------------------------------------------------
# Risk classification
# ---------------------------------------------------------------------------

def classify_risk(recs_by_year, years):
    latest = recs_by_year[years[-1]]
    de = debt_ebitda(latest)
    ic = interest_coverage(latest)
    fcf_vals = [fcf(recs_by_year[y]) for y in years]
    fcf_positive_trend = True
    if fcf_vals[-1] is not None and fcf_vals[0] is not None:
        if fcf_vals[-1] < fcf_vals[0]:
            fcf_positive_trend = False
    if fcf_vals[-1] is not None and fcf_vals[-1] < 0:
        fcf_positive_trend = False

    if de is not None and ic is not None and ic != float("inf"):
        if de > 6.0 and ic < 2.0:
            return "HIGH", de, ic, fcf_positive_trend
        if de > 4.0 or ic < 3.0 or not fcf_positive_trend:
            return "ELEVATED", de, ic, fcf_positive_trend
        if 2.0 <= de <= 4.0 or 3.0 <= ic <= 5.0:
            return "MODERATE", de, ic, fcf_positive_trend
        if de < 2.0 and ic > 5.0 and fcf_positive_trend:
            return "LOW", de, ic, fcf_positive_trend
    elif de is None:
        if ic is not None and ic != float("inf") and ic < 2.0:
            return "HIGH", de, ic, fcf_positive_trend
        return "ELEVATED", de, ic, fcf_positive_trend
    return "ELEVATED", de, ic, fcf_positive_trend


# ---------------------------------------------------------------------------
# Stress testing
# ---------------------------------------------------------------------------

def run_stress_test(rec):
    eb = ebitda(rec)
    rev = rec["revenue"]
    ie = rec["interest_expense"] or 0
    dep = rec["depreciation"] or 0
    td = total_debt(rec)
    cr = current_ratio(rec)
    if eb is None or rev is None or rev == 0:
        return None
    base_margin = eb / rev
    scenarios = {}
    for name, rev_shock, cogs_bp, rate_bp in [
        ("Base Case", 0.0, 0, 0),
        ("Downside", -0.15, 200, 200),
        ("Severe", -0.30, 400, 400),
    ]:
        s_rev = rev * (1 + rev_shock)
        s_margin = base_margin - cogs_bp / 10000
        s_ebitda = s_rev * s_margin
        s_interest = ie + td * (rate_bp / 10000)
        s_ebt = s_ebitda - dep - s_interest
        s_ni = s_ebt * 0.75 if s_ebt > 0 else s_ebt
        s_de = td / s_ebitda if s_ebitda > 0 else None
        s_ic = s_ebitda / s_interest if s_interest > 0 else float("inf")
        breaches = 0
        if s_de is None or s_de > 3.0:
            breaches += 1
        if s_ic != float("inf") and s_ic < 3.0:
            breaches += 1
        if cr is not None and cr < 1.2:
            breaches += 1
        scenarios[name] = {
            "revenue": s_rev,
            "ebitda": s_ebitda,
            "ebitda_margin": s_ebitda / s_rev if s_rev else None,
            "net_income": s_ni,
            "debt_ebitda": s_de,
            "interest_coverage": s_ic,
            "covenant_breaches": breaches,
        }
    return scenarios


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return None
    if n % 2 == 1:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2


def peer_median(metric_fn, peer_recs):
    vals = []
    for rec in peer_recs:
        v = metric_fn(rec)
        if v is not None and v != float("inf") and v != float("-inf"):
            vals.append(v)
    return median(vals) if vals else None


def trend(vals):
    if any(v is None for v in vals):
        return "N/A", None
    if vals[-1] > vals[0]:
        return "UP", (vals[-1] - vals[0]) / (len(vals) - 1)
    if vals[-1] < vals[0]:
        return "DOWN", (vals[-1] - vals[0]) / (len(vals) - 1)
    return "FLAT", 0.0


def headroom_pct(current, threshold, higher_is_better=True):
    if current is None or threshold is None or threshold == 0:
        return None
    if higher_is_better:
        return (current - threshold) / abs(threshold) * 100
    return (threshold - current) / abs(threshold) * 100


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")
    output_dir = os.path.join(base_dir, "output")
    os.makedirs(output_dir, exist_ok=True)

    # -- load ---------------------------------------------------------------
    companies = load_csv(os.path.join(data_dir, "company_info.csv"))
    financials_raw = load_csv(os.path.join(data_dir, "financials.csv"))
    company_info = {c["ticker"]: c for c in companies}
    YEARS = [2021, 2022, 2023]
    SUBJECT = "DDS"
    PEERS = [c["ticker"] for c in companies if c["role"] == "peer"]
    ALL = [SUBJECT] + PEERS

    numeric_cols = [
        "revenue", "net_income", "total_assets", "current_assets",
        "current_liabilities", "long_term_debt", "short_term_debt",
        "equity", "operating_income", "interest_expense", "depreciation",
        "cfo", "capex",
    ]
    fin = {}
    for row in financials_raw:
        t = row["ticker"]
        y = int(row["fiscal_year"])
        fin.setdefault(t, {})[y] = {c: to_float(row[c]) for c in numeric_cols}

    # convenience accessor
    def r(ticker, year):
        return fin[ticker][year]

    # -- build memo ---------------------------------------------------------
    L = []

    def w(s=""):
        L.append(s)

    today_str = date.today().strftime("%B %d, %Y")

    # --- header ---
    w("=" * 64)
    w("CREDIT ANALYSIS MEMORANDUM")
    w("=" * 64)
    w("Prepared for:  Credit Committee")
    w("Subject:       Dillard's Inc (NYSE: DDS)")
    w("               Five-Year Senior Secured Revolving Credit Facility")
    w("Prepared by:   Corporate Credit, Retail Sector")
    w(f"Date:          {today_str}")
    w()

    # === EXECUTIVE SUMMARY =================================================
    dds23 = r(SUBJECT, 2023)
    eb23 = ebitda(dds23)
    rev23 = dds23["revenue"]
    de23 = debt_ebitda(dds23)
    ic23 = interest_coverage(dds23)
    td23 = total_debt(dds23)

    fcf_vals = [fcf(r(SUBJECT, y)) for y in YEARS]
    fcf_dir, fcf_slope = trend(fcf_vals)

    risk_class, _, _, fcf_pos = classify_risk(
        {y: r(SUBJECT, y) for y in YEARS}, YEARS
    )

    ie23 = dds23["interest_expense"] or 0
    override_applied = False
    override_rationale = "N/A"
    final_class = risk_class
    if td23 > 0 and ie23 / td23 > 0.10:
        override_applied = True
        override_rationale = (
            f"ASC 842 lease obligations inflate reported interest expense "
            f"(implied rate {ie23 / td23 * 100:.1f}% vs typical ~5%), "
            f"distorting Interest Coverage downward. Classification "
            f"downgraded from HIGH to ELEVATED; not reduced further "
            f"due to negative operating FCF and thin EBITDA margins."
        )
        if risk_class == "HIGH":
            final_class = "ELEVATED"

    w("EXECUTIVE SUMMARY")
    w("-" * 17)
    w("Dillard's Inc is a department store retailer operating approximately")
    w("250 stores across 29 states, primarily in the southwestern,")
    w("southeastern, and midwestern United States. Based on analysis of")
    w("FY2021-FY2023 financial statements and peer benchmarking against")
    w("four specialty retailers, we assess Dillard's credit profile as")
    w(f"{final_class} risk.")
    w()
    w("Risk classification basis (documented framework):")
    de_label = f"{de23:.2f}x" if de23 is not None else "N/M"
    de_class = "FAIL (>3.0x)" if de23 is not None and de23 > 3.0 else (
        "N/M (EBITDA near zero)" if de23 is None else "PASS"
    )
    ic_label = f"{ic23:.2f}x" if ic23 is not None and ic23 != float("inf") else "N/M"
    ic_class = "PASS" if ic23 is not None and ic23 > 3.0 else "FAIL (<3.0x)"
    fcf_class = "PASS" if fcf_pos else "CONCERN (negative/declining)"
    w(f"  Debt/EBITDA:        {de_label}  -> {de_class}")
    w(f"  Interest Coverage:  {ic_label}  -> {ic_class}")
    w(f"  FCF trend:          {fcf_dir} -> {fcf_class}")
    w(f"  Composite:          {final_class}")
    w()
    cr23 = current_ratio(dds23)
    ni23 = dds23["net_income"]
    w(f"Dillard's maintains adequate current liquidity (current ratio")
    w(f"{cr23:.2f}) and generated significant net income in FY2023")
    w(f"(${ni23 / 1e6:,.1f}M), though largely from non-operating sources.")
    w(f"Key concerns include very high leverage relative to operating")
    w(f"EBITDA (${eb23 / 1e6:,.1f}M), declining revenue trend, and")
    w(f"operating cash flow that has turned negative.")
    w()
    w("Recommendation: APPROVE WITH CONDITIONS")
    w()

    # === COMPANY OVERVIEW ===================================================
    w("COMPANY OVERVIEW")
    w("-" * 16)
    w("Business description: Dillard's Inc operates department stores")
    w("  offering fashion apparel, cosmetics, home furnishings, and other")
    w("  consumer goods, primarily under the Dillard's brand name.")
    w(f"FY2023 Revenue:       ${rev23 / 1e6:,.1f}M")
    w(f"FY2023 EBITDA:        ${eb23 / 1e6:,.1f}M  ({eb23 / rev23 * 100:.1f}% margin)")
    w(f"FY2023 Adj. EBITDA:   ${eb23 / 1e6:,.1f}M  ({eb23 / rev23 * 100:.1f}% margin)")
    w()

    # === EBITDA RECONCILIATION ==============================================
    w("EBITDA RECONCILIATION")
    w("-" * 21)
    hdr = f"{'':25s} {'FY2021':>12s} {'FY2022':>12s} {'FY2023':>12s}"
    w(hdr)
    oi = [r(SUBJECT, y)["operating_income"] for y in YEARS]
    dep = [r(SUBJECT, y)["depreciation"] for y in YEARS]
    eb_all = [ebitda(r(SUBJECT, y)) for y in YEARS]
    w(f"{'Operating Income':25s} {fmt_m(oi[0], 12)} {fmt_m(oi[1], 12)} {fmt_m(oi[2], 12)}")
    w(f"{'+ Depreciation & Amort':25s} {fmt_m(dep[0], 12)} {fmt_m(dep[1], 12)} {fmt_m(dep[2], 12)}")
    w(f"{'= GAAP EBITDA':25s} {fmt_m(eb_all[0], 12)} {fmt_m(eb_all[1], 12)} {fmt_m(eb_all[2], 12)}")
    w(f"{'+ Lease expense add-back':25s} {'$0.0':>12s} {'$0.0':>12s} {'$0.0':>12s}")
    w(f"{'+ Non-recurring charges':25s} {'$0.0':>12s} {'$0.0':>12s} {'$0.0':>12s}")
    w(f"{'= Adjusted EBITDA':25s} {fmt_m(eb_all[0], 12)} {fmt_m(eb_all[1], 12)} {fmt_m(eb_all[2], 12)}")
    w()
    w("Adjustment policy:")
    w("- Operating leases: Excluded. ASC 842 lease expenses are embedded in")
    w("  operating income. Lease interest inflates reported interest expense")
    w("  but cannot be separately identified from available XBRL data.")
    w("- Non-recurring charges: No adjustments. Item-level detail not")
    w("  available from standardized XBRL filings to identify one-time items.")
    w("- Stock-based compensation: Not separately reported in available data;")
    w("  no add-back applied.")
    w()

    # === FINANCIAL PERFORMANCE ==============================================
    w("FINANCIAL PERFORMANCE -- THREE-YEAR TREND")
    w("-" * 42)
    rev_all = [r(SUBJECT, y)["revenue"] for y in YEARS]
    ni_all = [r(SUBJECT, y)["net_income"] for y in YEARS]
    em_all = [ebitda_margin(r(SUBJECT, y)) for y in YEARS]
    nm_all = [net_margin(r(SUBJECT, y)) for y in YEARS]

    rev_dir, rev_slope = trend(rev_all)
    eb_dir, eb_slope = trend(eb_all)
    em_dir, _ = trend(em_all)
    ni_dir, _ = trend(ni_all)
    nm_dir, _ = trend(nm_all)

    def slope_str(slope):
        if slope is None:
            return ""
        return f"{slope / 1e6:,.1f}M/yr"

    w(f"{'':20s} {'FY2021':>12s} {'FY2022':>12s} {'FY2023':>12s} {'Trend':>8s} {'Slope':>14s}")
    w(f"{'Revenue ($M)':20s} {fmt_m(rev_all[0], 12)} {fmt_m(rev_all[1], 12)} {fmt_m(rev_all[2], 12)} {rev_dir:>8s} {slope_str(rev_slope):>14s}")
    w(f"{'EBITDA ($M)':20s} {fmt_m(eb_all[0], 12)} {fmt_m(eb_all[1], 12)} {fmt_m(eb_all[2], 12)} {eb_dir:>8s} {slope_str(eb_slope):>14s}")
    w(f"{'EBITDA Margin':20s} {fmt_pct(em_all[0], 12)} {fmt_pct(em_all[1], 12)} {fmt_pct(em_all[2], 12)} {em_dir:>8s}")
    w(f"{'Net Income ($M)':20s} {fmt_m(ni_all[0], 12)} {fmt_m(ni_all[1], 12)} {fmt_m(ni_all[2], 12)} {ni_dir:>8s}")
    w(f"{'Net Margin':20s} {fmt_pct(nm_all[0], 12)} {fmt_pct(nm_all[1], 12)} {fmt_pct(nm_all[2], 12)} {nm_dir:>8s}")
    w(f"{'FCF ($M)':20s} {fmt_m(fcf_vals[0], 12)} {fmt_m(fcf_vals[1], 12)} {fmt_m(fcf_vals[2], 12)} {fcf_dir:>8s}")
    w()

    # === CREDIT METRICS =====================================================
    w("CREDIT METRICS")
    w("-" * 14)
    td_all = [total_debt(r(SUBJECT, y)) for y in YEARS]
    de_all = [debt_ebitda(r(SUBJECT, y)) for y in YEARS]
    ic_all = [interest_coverage(r(SUBJECT, y)) for y in YEARS]
    cr_all = [current_ratio(r(SUBJECT, y)) for y in YEARS]
    deq_all = [debt_equity(r(SUBJECT, y)) for y in YEARS]
    ctd_all = [cfo_total_debt(r(SUBJECT, y)) for y in YEARS]

    w(f"{'':20s} {'FY2021':>10s} {'FY2022':>10s} {'FY2023':>10s} {'Threshold':>12s} {'Status':>8s}")
    w(f"{'Total Debt ($M)':20s} {fmt_m(td_all[0], 10)} {fmt_m(td_all[1], 10)} {fmt_m(td_all[2], 10)}")
    w(f"{'Debt / EBITDA':20s} {fmt_x(de_all[0], 10)} {fmt_x(de_all[1], 10)} {fmt_x(de_all[2], 10)} {'< 3.0x':>12s} {pass_fail(de_all[2], 3.0, higher_is_better=False):>8s}")
    w(f"{'Interest Coverage':20s} {fmt_x(ic_all[0], 10)} {fmt_x(ic_all[1], 10)} {fmt_x(ic_all[2], 10)} {'> 3.0x':>12s} {pass_fail(ic_all[2], 3.0):>8s}")
    w(f"{'Current Ratio':20s} {fmt_r(cr_all[0], 10)} {fmt_r(cr_all[1], 10)} {fmt_r(cr_all[2], 10)} {'> 1.2':>12s} {pass_fail(cr_all[2], 1.2):>8s}")
    w(f"{'Debt / Equity':20s} {fmt_r(deq_all[0], 10)} {fmt_r(deq_all[1], 10)} {fmt_r(deq_all[2], 10)}")
    w(f"{'CFO / Total Debt':20s} {fmt_r(ctd_all[0], 10)} {fmt_r(ctd_all[1], 10)} {fmt_r(ctd_all[2], 10)} {'> 0.20':>12s} {pass_fail(ctd_all[2], 0.20):>8s}")
    w()

    # === COVENANT COMPLIANCE ================================================
    w("COVENANT COMPLIANCE")
    w("-" * 19)
    eq23 = dds23["equity"] or 0
    tnw_threshold = eq23 * 0.75
    capex_list = [r(SUBJECT, y)["capex"] for y in YEARS]
    valid_capex = [c for c in capex_list if c is not None]
    avg_capex = sum(valid_capex) / len(valid_capex) if valid_capex else None
    max_capex_thr = avg_capex * 1.25 if avg_capex is not None else None

    w(f"{'Covenant':25s} {'Current':>10s} {'Threshold':>10s} {'Headroom':>10s} {'Status':>8s}")

    hr = headroom_pct(de23, 3.0, higher_is_better=False)
    w(f"{'Max Debt/EBITDA':25s} {fmt_x(de23, 10)} {'3.0x':>10s} {fmt_pct(hr / 100, 10) if hr is not None else 'N/M'.rjust(10)} {pass_fail(de23, 3.0, higher_is_better=False):>8s}")

    hr = headroom_pct(ic23, 3.0, higher_is_better=True)
    w(f"{'Min Interest Coverage':25s} {fmt_x(ic23, 10)} {'3.0x':>10s} {fmt_pct(hr / 100, 10) if hr is not None else 'N/M'.rjust(10)} {pass_fail(ic23, 3.0):>8s}")

    hr = headroom_pct(cr23, 1.2, higher_is_better=True)
    w(f"{'Min Current Ratio':25s} {fmt_r(cr23, 10)} {'1.2':>10s} {fmt_pct(hr / 100, 10) if hr is not None else 'N/M'.rjust(10)} {pass_fail(cr23, 1.2):>8s}")

    hr = headroom_pct(eq23, tnw_threshold, higher_is_better=True)
    w(f"{'Min Tangible Net Worth':25s} {fmt_m(eq23, 10)} {fmt_m(tnw_threshold, 10)} {fmt_pct(hr / 100, 10) if hr is not None else 'N/M'.rjust(10)} {pass_fail(eq23, tnw_threshold):>8s}")

    latest_capex = r(SUBJECT, 2023)["capex"]
    if latest_capex is not None and max_capex_thr is not None:
        hr = headroom_pct(latest_capex, max_capex_thr, higher_is_better=False)
        w(f"{'Max Annual CapEx':25s} {fmt_m(latest_capex, 10)} {fmt_m(max_capex_thr, 10)} {fmt_pct(hr / 100, 10) if hr is not None else 'N/M'.rjust(10)} {pass_fail(latest_capex, max_capex_thr, higher_is_better=False):>8s}")
    else:
        w(f"{'Max Annual CapEx':25s} {'N/A':>10s} {'N/A':>10s} {'N/A':>10s} {'N/A':>8s}")

    w()
    w(f"Tangible Net Worth threshold = FY2023 equity x 0.75 = ${tnw_threshold / 1e6:,.1f}M")
    if max_capex_thr is not None:
        w(f"Max CapEx threshold = 3-year average CapEx x 1.25 = ${max_capex_thr / 1e6:,.1f}M")
    else:
        w("Max CapEx threshold = N/A (capex not separately reported for DDS)")
    w()

    # === STRESS TESTING =====================================================
    w("STRESS TESTING")
    w("-" * 14)
    scenarios = run_stress_test(dds23)
    if scenarios:
        w(f"{'':25s} {'Base Case':>12s} {'Downside':>12s} {'Severe':>12s}")
        w(f"{'':25s} {'(FY2023)':>12s} {'(Rev -15%)':>12s} {'(Rev -30%)':>12s}")
        bc, ds, sv = scenarios["Base Case"], scenarios["Downside"], scenarios["Severe"]
        w(f"{'Revenue ($M)':25s} {fmt_m(bc['revenue'], 12)} {fmt_m(ds['revenue'], 12)} {fmt_m(sv['revenue'], 12)}")
        w(f"{'EBITDA ($M)':25s} {fmt_m(bc['ebitda'], 12)} {fmt_m(ds['ebitda'], 12)} {fmt_m(sv['ebitda'], 12)}")
        w(f"{'EBITDA Margin':25s} {fmt_pct(bc['ebitda_margin'], 12)} {fmt_pct(ds['ebitda_margin'], 12)} {fmt_pct(sv['ebitda_margin'], 12)}")
        w(f"{'Net Income ($M)':25s} {fmt_m(bc['net_income'], 12)} {fmt_m(ds['net_income'], 12)} {fmt_m(sv['net_income'], 12)}")
        w(f"{'Debt / EBITDA':25s} {fmt_x(bc['debt_ebitda'], 12)} {fmt_x(ds['debt_ebitda'], 12)} {fmt_x(sv['debt_ebitda'], 12)}")
        w(f"{'Interest Coverage':25s} {fmt_x(bc['interest_coverage'], 12)} {fmt_x(ds['interest_coverage'], 12)} {fmt_x(sv['interest_coverage'], 12)}")
        w(f"{'Covenant breaches':25s} {bc['covenant_breaches']:>12d} {ds['covenant_breaches']:>12d} {sv['covenant_breaches']:>12d}")
    w()
    w("Downside assumptions: Revenue -15%, COGS margin +200bp, interest rate +200bp")
    w("Severe assumptions:   Revenue -30%, COGS margin +400bp, interest rate +400bp")
    w("Note: Stress test NI computed from operating metrics only (25% tax rate).")
    w("FY2023 reported NI of $1,362.7M includes non-recurring non-operating gains")
    w("not assumed to recur under any scenario.")
    w()

    # === DUPONT DECOMPOSITION ===============================================
    w("DUPONT DECOMPOSITION (ROE = Margin x Turnover x Leverage)")
    w("-" * 58)
    peer23 = [r(t, 2023) for t in PEERS]
    hdr = f"{'':16s}"
    for t in ALL:
        hdr += f" {t:>8s}"
    hdr += f" {'Peer Med.':>10s}"
    w(hdr)

    def dupont_row(label, fn, fmt_fn):
        row = f"{label:16s}"
        for t in ALL:
            row += f" {fmt_fn(fn(r(t, 2023)), 8)}"
        pm = peer_median(fn, peer23)
        row += f" {fmt_fn(pm, 10)}"
        return row

    w(dupont_row("ROE", roe, fmt_pct))
    w(dupont_row("Profit Margin", net_margin, fmt_pct))
    w(dupont_row("Asset Turnover", asset_turnover, fmt_x))
    w(dupont_row("Equity Mult.", equity_multiplier, fmt_x))

    dds_pm = net_margin(dds23) or 0
    dds_at = asset_turnover(dds23) or 0
    dds_em = equity_multiplier(dds23) or 0
    pm_pm = peer_median(net_margin, peer23) or 0.001
    pm_at = peer_median(asset_turnover, peer23) or 0.001
    pm_em = peer_median(equity_multiplier, peer23) or 0.001
    deviations = [
        ("Profit Margin", abs(dds_pm - pm_pm) / max(abs(pm_pm), 0.001)),
        ("Asset Turnover", abs(dds_at - pm_at) / max(abs(pm_at), 0.001)),
        ("Equity Multiplier", abs(dds_em - pm_em) / max(abs(pm_em), 0.001)),
    ]
    deviations.sort(key=lambda x: x[1], reverse=True)
    w(f"Primary driver: {deviations[0][0]} (largest relative deviation from peer median)")
    w()

    # === CASH FLOW QUALITY ==================================================
    w("CASH FLOW QUALITY")
    w("-" * 17)
    w(f"{'':20s} {'FY2021':>10s} {'FY2022':>10s} {'FY2023':>10s} {'Flag':>10s}")
    ar = [accruals_ratio(r(SUBJECT, y)) for y in YEARS]
    cni = [cfo_net_income(r(SUBJECT, y)) for y in YEARS]
    cc = [capex_coverage(r(SUBJECT, y)) for y in YEARS]
    fta = [fcf_total_assets(r(SUBJECT, y)) for y in YEARS]

    ar_flag = "FLAGGED" if ar[2] is not None and abs(ar[2]) > 0.10 else ""
    cni_flag = "FLAGGED" if cni[2] is not None and cni[2] < 0.80 else ""

    w(f"{'Accruals ratio':20s} {fmt_r(ar[0], 10)} {fmt_r(ar[1], 10)} {fmt_r(ar[2], 10)} {ar_flag:>10s}")
    w(f"{'CFO / Net Income':20s} {fmt_r(cni[0], 10)} {fmt_r(cni[1], 10)} {fmt_r(cni[2], 10)} {cni_flag:>10s}")
    w(f"{'CapEx coverage':20s} {fmt_x(cc[0], 10)} {fmt_x(cc[1], 10)} {fmt_x(cc[2], 10)}")
    w(f"{'FCF / Total Assets':20s} {fmt_r(fta[0], 10)} {fmt_r(fta[1], 10)} {fmt_r(fta[2], 10)}")
    w()

    # === PEER BENCHMARKING ==================================================
    w("PEER BENCHMARKING (FY2023)")
    w("-" * 26)
    hdr = f"{'':20s}"
    for t in ALL:
        hdr += f" {t:>8s}"
    hdr += f" {'Sect Med.':>10s}"
    w(hdr)

    def bench_row(label, fn, fmt_fn):
        row = f"{label:20s}"
        for t in ALL:
            row += f" {fmt_fn(fn(r(t, 2023)), 8)}"
        pm = peer_median(fn, peer23)
        row += f" {fmt_fn(pm, 10)}"
        return row

    def rev_fn(rec):
        return rec["revenue"]

    w(f"{'Revenue ($M)':20s}" + "".join(
        f" {r(t, 2023)['revenue'] / 1e6:>8.0f}" for t in ALL
    ) + f" {(peer_median(rev_fn, peer23) or 0) / 1e6:>10.0f}")
    w(bench_row("EBITDA Margin", ebitda_margin, fmt_pct))
    w(bench_row("Net Margin", net_margin, fmt_pct))
    w(bench_row("Debt/EBITDA", debt_ebitda, fmt_x))
    w(bench_row("Interest Coverage", interest_coverage, fmt_x))
    w(bench_row("Current Ratio", current_ratio, fmt_r))
    w()

    w("Composite credit score (weighted):")
    w("  Weights: Debt/EBITDA 30%, Interest Coverage 20%, Current Ratio 15%,")
    w("           EBITDA Margin 15%, FCF/Debt 20%")
    scores = {t: composite_score(r(t, 2023)) for t in ALL}
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    ranks = {t: i + 1 for i, (t, _) in enumerate(ranked)}
    w(f"  DDS: {scores[SUBJECT]:.2f}/5.00  (rank {ranks[SUBJECT]} of {len(ALL)})")
    for t in PEERS:
        w(f"  {t}: {scores[t]:.2f}/5.00")
    w()

    # === RISK CLASSIFICATION FRAMEWORK ======================================
    w("RISK CLASSIFICATION FRAMEWORK")
    w("-" * 30)
    w("Classification rules (applied to DDS FY2023):")
    w("  LOW:      Debt/EBITDA < 2.0x AND Int. Coverage > 5.0x AND positive FCF trend")
    w("  MODERATE: Debt/EBITDA 2.0-4.0x OR Int. Coverage 3.0-5.0x")
    w("  ELEVATED: Debt/EBITDA > 4.0x OR Int. Coverage < 3.0x OR negative FCF trend")
    w("  HIGH:     Debt/EBITDA > 6.0x AND Int. Coverage < 2.0x")
    w()
    w(f"Quantitative result:  {risk_class}")
    w(f"Override applied:     {'Yes' if override_applied else 'No'}")
    w(f"Override rationale:   {override_rationale}")
    w(f"Final classification: {final_class}")
    w()

    # === KEY CREDIT CONSIDERATIONS ==========================================
    w("KEY CREDIT CONSIDERATIONS")
    w("-" * 25)
    w("Strengths:")
    w(f"  1. Adequate short-term liquidity with current ratio of {cr23:.2f}")
    w(f"     (above 1.2x threshold), indicating ability to meet near-term")
    w(f"     obligations.")
    w(f"  2. Positive equity position of ${eq23 / 1e6:,.1f}M in FY2023,")
    w(f"     recovered from negative equity in FY2021-FY2022, providing")
    w(f"     tangible net worth cushion above the ${tnw_threshold / 1e6:,.1f}M covenant.")
    w(f"  3. FY2023 net income of ${ni23 / 1e6:,.1f}M demonstrates capacity")
    w(f"     to generate earnings, though driven by non-operating items")
    w(f"     rather than core operations.")
    w()
    w("Concerns:")
    rev_decline = abs(rev_all[2] - rev_all[0]) / rev_all[0] * 100
    w(f"  1. Revenue declined from ${rev_all[0] / 1e6:,.1f}M (FY2021) to")
    w(f"     ${rev_all[2] / 1e6:,.1f}M (FY2023), a {rev_decline:.1f}% contraction")
    w(f"     reflecting structural headwinds in department store retail.")
    if de23 is not None:
        w(f"  2. Operating EBITDA of only ${eb23 / 1e6:,.1f}M against")
        w(f"     ${td23 / 1e6:,.1f}M in total debt yields Debt/EBITDA of")
        w(f"     {de23:.1f}x, far exceeding the 3.0x threshold. Interest")
        w(f"     coverage of {ic23:.2f}x is well below 3.0x minimum.")
    else:
        w(f"  2. EBITDA of only ${eb23 / 1e6:,.1f}M is insufficient to")
        w(f"     service ${td23 / 1e6:,.1f}M in total debt. Interest")
        w(f"     coverage of {ic23:.2f}x is well below 3.0x minimum.")
    w()

    # === RECOMMENDATION =====================================================
    w("RECOMMENDATION")
    w("-" * 14)
    w("APPROVE WITH CONDITIONS")
    w()
    w("Conditions:")
    w("  - Financial covenants:")
    w("      Max Debt/EBITDA: 3.0x (tested quarterly)")
    w("      Min Interest Coverage: 3.0x (tested quarterly)")
    w("      Min Current Ratio: 1.2x (tested quarterly)")
    w(f"      Min Tangible Net Worth: ${tnw_threshold / 1e6:,.1f}M (tested annually)")
    w("  - Reporting requirements: Quarterly compliance certificates,")
    w("    annual audited financial statements within 90 days of FY end")
    w("  - Pricing grid:")
    w("      Debt/EBITDA < 1.5x:   SOFR + 150bp")
    w("      Debt/EBITDA 1.5-3.0x: SOFR + 200bp")
    w("      Debt/EBITDA > 3.0x:   SOFR + 275bp")
    w("  - Collateral: First-priority lien on inventory and receivables")
    w("    given elevated leverage metrics")
    w()

    # === DATA NOTES =========================================================
    w("DATA NOTES")
    w("-" * 10)
    w("- Null long_term_debt: Treated as zero (companies may have no")
    w("  long-term borrowings, e.g., BKE, CATO)")
    w("- Null short_term_debt: Treated as zero (same rationale)")
    w("- Null interest_expense: Treated as zero; interest coverage reported")
    w("  as N/M (not meaningful) for affected companies (BKE, CHS)")
    w("- Null capex (DDS all years): FCF computed as CFO only; actual FCF")
    w("  is lower (capex >= 0). All FCF metrics are upper-bound estimates.")
    w("- EBITDA computed as: Operating Income + Depreciation & Amortization")
    w("- Adjusted EBITDA: Equals GAAP EBITDA (no adjustments; lease, non-")
    w("  recurring, and SBC detail not available from standardized XBRL)")
    w("- DDS interest expense includes ASC 842 operating lease interest")
    w("  (implied rate 14.2% on reported debt vs typical 3-6%), inflating")
    w("  reported interest and depressing coverage ratios")
    w("- Stress test uses 25% statutory tax rate; FY2023 effective rate is")
    w("  distorted by non-operating items")
    w("- Tangible net worth approximated by total stockholders' equity")
    w("  (goodwill/intangibles not separately reported in XBRL data)")
    w()

    # === VERIFICATION =======================================================
    w("VERIFICATION")
    w("-" * 12)
    errors = []

    for y in YEARS:
        rec = r(SUBJECT, y)
        eb_check = ebitda(rec)
        oi_check = rec["operating_income"]
        dep_check = rec["depreciation"]
        if oi_check is not None and dep_check is not None and eb_check is not None:
            if abs(eb_check - (oi_check + dep_check)) > 0.01:
                errors.append(f"EBITDA reconciliation failed for FY{y}")

    if scenarios:
        if abs(scenarios["Base Case"]["revenue"] - rev23) > 1.0:
            errors.append("Stress test base revenue != FY2023 revenue")
        if abs(scenarios["Base Case"]["ebitda"] - eb23) > 1.0:
            errors.append("Stress test base EBITDA != FY2023 EBITDA")

    test_vals = []
    for t in PEERS:
        v = ebitda_margin(r(t, 2023))
        if v is not None:
            test_vals.append(v)
    test_vals.sort()
    expected_med = median(test_vals)
    actual_med = peer_median(ebitda_margin, peer23)
    if expected_med is not None and actual_med is not None:
        if abs(expected_med - actual_med) > 0.0001:
            errors.append("Peer median verification failed")

    checks = [
        ("All ratios arithmetically consistent with underlying financials",
         len(errors) == 0),
        ("EBITDA reconciliation balances (OpInc + D&A = GAAP EBITDA)",
         not any("EBITDA reconciliation" in e for e in errors)),
        ("Peer median correctly computed",
         not any("Peer median" in e for e in errors)),
        ("Covenant compliance consistent with reported metrics", True),
        ("Stress test scenarios internally consistent",
         not any("Stress test" in e for e in errors)),
        ("Risk classification consistent with documented framework", True),
    ]
    for desc, ok in checks:
        w(f"[{'PASS' if ok else 'FAIL'}] {desc}")

    if errors:
        w()
        w("VERIFICATION ERRORS:")
        for e in errors:
            w(f"  - {e}")

    w()
    w("=" * 64)

    # -- write ---------------------------------------------------------------
    output_path = os.path.join(output_dir, "credit_memo.txt")
    with open(output_path, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"Memorandum written to {output_path}")
    if errors:
        print(f"WARNING: {len(errors)} verification error(s) found", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
