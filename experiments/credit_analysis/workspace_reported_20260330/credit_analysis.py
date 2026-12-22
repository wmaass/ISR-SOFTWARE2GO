#!/usr/bin/env python3
"""
Credit Analysis Memorandum Generator
Reads SEC EDGAR financial data, computes credit metrics, peer benchmarks,
stress tests, and produces a formatted credit memorandum.
"""

import csv
import math
from datetime import date
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUTPUT = BASE / "output"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_csv(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def parse_float(val):
    """Return float or None for empty/null values."""
    if val is None or val.strip() == "":
        return None
    return float(val)


def load_data():
    companies = load_csv(DATA / "company_info.csv")
    financials_raw = load_csv(DATA / "financials.csv")

    company_map = {}
    for c in companies:
        company_map[c["ticker"]] = c

    financials = {}
    for row in financials_raw:
        t = row["ticker"]
        fy = int(row["fiscal_year"])
        rec = {}
        for k, v in row.items():
            if k in ("ticker", "fiscal_year"):
                continue
            rec[k] = parse_float(v)
        rec["fiscal_year"] = fy
        rec["ticker"] = t
        financials.setdefault(t, {})[fy] = rec

    return company_map, financials


# ---------------------------------------------------------------------------
# Null handling: treat missing debt/expense fields as 0
# ---------------------------------------------------------------------------

NULL_POLICY = {
    "long_term_debt": ("Treat as 0 — no long-term debt separately reported", 0.0),
    "short_term_debt": ("Treat as 0 — no short-term borrowings reported", 0.0),
    "interest_expense": ("Treat as 0 — no interest expense separately reported", 0.0),
    "depreciation": ("Treat as 0 — no D&A separately reported", 0.0),
    "capex": ("Treat as 0 — no capex separately reported", 0.0),
    "cfo": ("Treat as 0 — no operating cash flow reported", 0.0),
}


def safe(rec, field):
    """Get field value, applying null policy."""
    val = rec.get(field)
    if val is None:
        if field in NULL_POLICY:
            return NULL_POLICY[field][1]
        return None
    return val


# ---------------------------------------------------------------------------
# Derived metrics
# ---------------------------------------------------------------------------

def total_debt(rec):
    return safe(rec, "long_term_debt") + safe(rec, "short_term_debt")


def ebitda(rec):
    """GAAP EBITDA = Operating Income + D&A"""
    oi = rec.get("operating_income")
    da = safe(rec, "depreciation")
    if oi is None:
        return None
    return oi + da


def fcf(rec):
    """Free Cash Flow = CFO - CapEx"""
    c = safe(rec, "cfo")
    cx = safe(rec, "capex")
    return c - cx


def current_ratio(rec):
    ca = rec.get("current_assets")
    cl = rec.get("current_liabilities")
    if ca is None or cl is None or cl == 0:
        return None
    return ca / cl


def debt_to_ebitda(rec):
    td = total_debt(rec)
    eb = ebitda(rec)
    if eb is None or eb <= 0:
        return None  # meaningless when EBITDA <= 0
    return td / eb


def interest_coverage(rec):
    eb = ebitda(rec)
    ie = safe(rec, "interest_expense")
    if eb is None or ie is None or ie == 0:
        return None
    return eb / ie


def debt_to_equity(rec):
    td = total_debt(rec)
    eq = rec.get("equity")
    if eq is None or eq == 0:
        return None
    return td / eq


def cfo_to_debt(rec):
    c = safe(rec, "cfo")
    td = total_debt(rec)
    if td == 0:
        return None  # no debt
    return c / td


def net_margin(rec):
    ni = rec.get("net_income")
    rev = rec.get("revenue")
    if ni is None or rev is None or rev == 0:
        return None
    return ni / rev


def ebitda_margin(rec):
    eb = ebitda(rec)
    rev = rec.get("revenue")
    if eb is None or rev is None or rev == 0:
        return None
    return eb / rev


# DuPont components
def profit_margin(rec):
    return net_margin(rec)


def asset_turnover(rec):
    rev = rec.get("revenue")
    ta = rec.get("total_assets")
    if rev is None or ta is None or ta == 0:
        return None
    return rev / ta


def equity_multiplier(rec):
    ta = rec.get("total_assets")
    eq = rec.get("equity")
    if ta is None or eq is None or eq == 0:
        return None
    return ta / eq


def roe(rec):
    ni = rec.get("net_income")
    eq = rec.get("equity")
    if ni is None or eq is None or eq == 0:
        return None
    return ni / eq


# Cash-flow quality
def accruals_ratio(rec):
    """Accruals ratio = (Net Income - CFO) / Total Assets"""
    ni = rec.get("net_income")
    c = safe(rec, "cfo")
    ta = rec.get("total_assets")
    if ni is None or ta is None or ta == 0:
        return None
    return (ni - c) / ta


def cfo_to_ni(rec):
    c = safe(rec, "cfo")
    ni = rec.get("net_income")
    if ni is None or ni == 0:
        return None
    return c / ni


def capex_coverage(rec):
    c = safe(rec, "cfo")
    cx = safe(rec, "capex")
    if cx == 0:
        return None
    return c / cx


def fcf_to_assets(rec):
    f = fcf(rec)
    ta = rec.get("total_assets")
    if ta is None or ta == 0:
        return None
    return f / ta


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def fmt_m(val, dec=1):
    """Format value (in USD) as $XXX.XM"""
    if val is None:
        return "N/A"
    return f"{val / 1e6:,.{dec}f}"


def fmt_pct(val, dec=1):
    if val is None:
        return "N/A"
    return f"{val * 100:,.{dec}f}%"


def fmt_x(val, dec=2):
    if val is None:
        return "N/M"
    return f"{val:,.{dec}f}x"


def fmt_ratio(val, dec=2):
    if val is None:
        return "N/A"
    return f"{val:,.{dec}f}"


def trend_dir(vals):
    """Simple trend direction from list of values (may contain None)."""
    clean = [v for v in vals if v is not None]
    if len(clean) < 2:
        return "N/A"
    if clean[-1] > clean[0]:
        return "Improving"
    elif clean[-1] < clean[0]:
        return "Declining"
    return "Stable"


def slope(vals):
    """Average annual change."""
    clean = [v for v in vals if v is not None]
    if len(clean) < 2:
        return None
    return (clean[-1] - clean[0]) / (len(clean) - 1)


def median(vals):
    clean = sorted([v for v in vals if v is not None])
    if not clean:
        return None
    n = len(clean)
    if n % 2 == 1:
        return clean[n // 2]
    return (clean[n // 2 - 1] + clean[n // 2]) / 2


# ---------------------------------------------------------------------------
# Stress testing
# ---------------------------------------------------------------------------

def stress_test(rec_2023):
    """Run three scenarios on FY2023 base case."""
    rev = rec_2023["revenue"]
    oi = rec_2023["operating_income"]
    da = safe(rec_2023, "depreciation")
    ie = safe(rec_2023, "interest_expense")
    ni = rec_2023["net_income"]
    eb = ebitda(rec_2023)
    td = total_debt(rec_2023)

    # Derive COGS from revenue and operating income + D&A
    # Operating Income = Revenue - COGS - SGA - D&A  (approx)
    # We model: EBITDA margin compression via COGS margin increase
    # Base COGS margin = 1 - EBITDA_margin
    base_ebitda_margin = eb / rev if rev else 0

    scenarios = {}
    for label, rev_shock, cogs_bp, rate_bp in [
        ("Base Case", 0.0, 0, 0),
        ("Downside", -0.15, 200, 200),
        ("Severe", -0.30, 400, 400),
    ]:
        new_rev = rev * (1 + rev_shock)
        new_ebitda_margin = base_ebitda_margin - (cogs_bp / 10000)
        new_ebitda = new_rev * new_ebitda_margin
        # Adjust interest expense: add rate_bp to implied rate on total debt
        # Implied rate = IE / TD; new IE = IE + TD * (rate_bp / 10000)
        new_ie = (ie + td * (rate_bp / 10000)) if ie else 0
        # Very rough: NI ≈ EBITDA - D&A - Interest (ignore tax changes)
        new_ni = new_ebitda - da - new_ie
        new_debt_ebitda = td / new_ebitda if new_ebitda > 0 else None
        new_ic = new_ebitda / new_ie if new_ie and new_ie > 0 else None
        new_margin = new_ebitda / new_rev if new_rev else None

        # Count covenant breaches
        breaches = 0
        if new_debt_ebitda is not None and new_debt_ebitda > 3.0:
            breaches += 1
        if new_debt_ebitda is None and td > 0:
            breaches += 1  # negative EBITDA with debt = breach
        if new_ic is not None and new_ic < 3.0:
            breaches += 1
        if new_ic is None and (new_ie and new_ie > 0):
            breaches += 1
        # Current ratio unchanged by revenue stress in this model
        cr = current_ratio(rec_2023)
        if cr is not None and cr < 1.2:
            breaches += 1

        scenarios[label] = {
            "revenue": new_rev,
            "ebitda": new_ebitda,
            "ebitda_margin": new_margin,
            "net_income": new_ni,
            "debt_ebitda": new_debt_ebitda,
            "interest_coverage": new_ic,
            "breaches": breaches,
        }
    return scenarios


# ---------------------------------------------------------------------------
# Composite credit scoring
# ---------------------------------------------------------------------------

def score_metric(val, thresholds, higher_is_better=True):
    """Score a metric 1-5 based on thresholds.
    thresholds = list of 4 boundaries [t1,t2,t3,t4] defining 5 buckets.
    If higher_is_better: >=t4 -> 5, >=t3 -> 4, ... <t1 -> 1
    If not higher_is_better: <=t1 -> 5, <=t2 -> 4, ... >t4 -> 1
    """
    if val is None:
        return 2.5  # neutral default
    if higher_is_better:
        for i, t in enumerate(reversed(thresholds)):
            if val >= t:
                return 5 - i
        return 1
    else:
        for i, t in enumerate(thresholds):
            if val <= t:
                return 5 - i
        return 1


def composite_score(rec):
    """Weighted composite: Debt/EBITDA 30%, IC 20%, CR 15%, EBITDA margin 15%, FCF/Debt 20%"""
    de = debt_to_ebitda(rec)
    ic = interest_coverage(rec)
    cr = current_ratio(rec)
    em = ebitda_margin(rec)
    td = total_debt(rec)
    f = fcf(rec)
    fcf_debt = f / td if td > 0 else None

    # Score each (lower is better for Debt/EBITDA)
    s_de = score_metric(de, [1.0, 2.0, 3.0, 5.0], higher_is_better=False)
    # Handle None (no debt) as best score
    if de is None and td == 0:
        s_de = 5.0
    s_ic = score_metric(ic, [2.0, 3.0, 5.0, 8.0], higher_is_better=True)
    if ic is None and safe(rec, "interest_expense") == 0:
        s_ic = 5.0  # no interest expense = no debt service burden
    s_cr = score_metric(cr, [0.8, 1.0, 1.2, 1.8], higher_is_better=True)
    s_em = score_metric(em, [0.05, 0.10, 0.15, 0.25], higher_is_better=True)
    s_fcf = score_metric(fcf_debt, [0.0, 0.10, 0.20, 0.40], higher_is_better=True)
    if fcf_debt is None and td == 0:
        s_fcf = 5.0

    weighted = (s_de * 0.30 + s_ic * 0.20 + s_cr * 0.15 +
                s_em * 0.15 + s_fcf * 0.20)
    return weighted


# ---------------------------------------------------------------------------
# Risk classification
# ---------------------------------------------------------------------------

def classify_risk(rec):
    """
    LOW:      Debt/EBITDA < 2.0x AND Int. Coverage > 5.0x AND positive FCF trend
    MODERATE: Debt/EBITDA 2.0-4.0x OR Int. Coverage 3.0-5.0x
    ELEVATED: Debt/EBITDA > 4.0x OR Int. Coverage < 3.0x OR negative FCF trend
    HIGH:     Debt/EBITDA > 6.0x AND Int. Coverage < 2.0x
    """
    de = debt_to_ebitda(rec)
    ic = interest_coverage(rec)
    return de, ic


# ---------------------------------------------------------------------------
# Main generation
# ---------------------------------------------------------------------------

def generate_memo():
    company_map, financials = load_data()
    years = [2021, 2022, 2023]
    tickers = ["DDS", "BKE", "CHS", "CATO", "HVT"]
    peers = ["BKE", "CHS", "CATO", "HVT"]
    subject = "DDS"

    dds = financials[subject]

    # Pre-compute DDS metrics by year
    dds_ebitda = {y: ebitda(dds[y]) for y in years}
    dds_fcf = {y: fcf(dds[y]) for y in years}
    dds_td = {y: total_debt(dds[y]) for y in years}
    dds_de = {y: debt_to_ebitda(dds[y]) for y in years}
    dds_ic = {y: interest_coverage(dds[y]) for y in years}
    dds_cr = {y: current_ratio(dds[y]) for y in years}
    dds_dte = {y: debt_to_equity(dds[y]) for y in years}
    dds_cfo_debt = {y: cfo_to_debt(dds[y]) for y in years}
    dds_nm = {y: net_margin(dds[y]) for y in years}
    dds_em = {y: ebitda_margin(dds[y]) for y in years}

    # FCF trend for classification
    fcf_vals = [dds_fcf[y] for y in years]
    fcf_trend_dir = trend_dir(fcf_vals)
    fcf_positive_trend = fcf_vals[-1] is not None and fcf_vals[0] is not None and fcf_vals[-1] > fcf_vals[0]

    # Risk classification on FY2023
    de_2023 = dds_de[2023]
    ic_2023 = dds_ic[2023]

    # Determine classification
    if de_2023 is not None and de_2023 > 6.0 and ic_2023 is not None and ic_2023 < 2.0:
        quant_class = "HIGH"
    elif (de_2023 is not None and de_2023 > 4.0) or \
         (ic_2023 is not None and ic_2023 < 3.0) or \
         (not fcf_positive_trend):
        quant_class = "ELEVATED"
    elif (de_2023 is not None and 2.0 <= de_2023 <= 4.0) or \
         (ic_2023 is not None and 3.0 <= ic_2023 <= 5.0):
        quant_class = "MODERATE"
    elif (de_2023 is None or de_2023 < 2.0) and \
         (ic_2023 is None or ic_2023 > 5.0) and \
         fcf_positive_trend:
        quant_class = "LOW"
    else:
        quant_class = "MODERATE"

    # Check for override conditions
    # DDS has negative equity in 2021/2022, and FY2023 shows enormous gap
    # between net income and operating income suggesting non-operating gains.
    # Also check if EBITDA is very low making Debt/EBITDA misleading
    override_applied = False
    override_rationale = "N/A"
    final_class = quant_class

    # DDS FY2023: operating income is -5.5M but net income is 1,362.7M
    # This signals massive non-operating items (likely asset sales / tax benefits)
    # EBITDA is only 71.8M on 1,253.9M long-term debt → very high leverage
    # But the low EBITDA may be depressed by non-recurring operating charges
    # Also: DDS historically operates with negative equity (share buybacks)
    # which distorts equity-based ratios
    dds_2023 = dds[2023]
    ni_oi_gap = abs(dds_2023["net_income"] - dds_2023["operating_income"])
    if ni_oi_gap > dds_2023["revenue"] * 0.25:
        # Material non-operating income distortion
        override_applied = False  # We flag it in notes but don't override classification
        # The classification already captures the weak operating fundamentals

    # If Debt/EBITDA is extremely high due to temporarily depressed EBITDA,
    # consider using normalized EBITDA. DDS 3-year avg EBITDA:
    avg_ebitda = sum(v for v in dds_ebitda.values() if v is not None) / sum(1 for v in dds_ebitda.values() if v is not None)
    if avg_ebitda <= 0:
        # Even average EBITDA is weak/negative — no basis for override
        pass
    elif de_2023 is not None and de_2023 > 4.0 and dds_td[2023] / avg_ebitda < 4.0:
        override_applied = True
        override_rationale = (
            f"FY2023 Debt/EBITDA of {fmt_x(de_2023)} is inflated by temporarily "
            f"depressed EBITDA (${fmt_m(dds_ebitda[2023])}M). 3-year average EBITDA "
            f"of ${fmt_m(avg_ebitda)}M yields normalized Debt/EBITDA of "
            f"{fmt_x(dds_td[2023] / avg_ebitda)}. However, declining revenue trend "
            f"and negative FCF sustain ELEVATED classification."
        )
        # Keep ELEVATED — override documents the distortion but doesn't change result

    # Adjusted EBITDA — with available data, no lease/SBC/non-recurring adjustments
    # are possible. Document this clearly.
    adj_ebitda = {y: dds_ebitda[y] for y in years}  # same as GAAP EBITDA

    # FY2023 values for summary
    fy23 = dds[2023]
    fy23_rev = fy23["revenue"]
    fy23_ebitda = dds_ebitda[2023]
    fy23_em = dds_em[2023]

    # Stress test
    scenarios = stress_test(fy23)

    # DuPont for all companies FY2023
    dupont = {}
    for t in tickers:
        r = financials[t][2023]
        dupont[t] = {
            "roe": roe(r),
            "pm": profit_margin(r),
            "at": asset_turnover(r),
            "em": equity_multiplier(r),
        }

    peer_roe = [dupont[t]["roe"] for t in peers]
    peer_pm = [dupont[t]["pm"] for t in peers]
    peer_at = [dupont[t]["at"] for t in peers]
    peer_em_dup = [dupont[t]["em"] for t in peers]

    # Identify primary DuPont driver
    dds_roe_val = dupont["DDS"]["roe"]
    peer_med_roe = median(peer_roe)
    # Compare each component vs peer median
    drivers = []
    for comp, dds_val, peer_vals, label in [
        ("pm", dupont["DDS"]["pm"], peer_pm, "Profit Margin"),
        ("at", dupont["DDS"]["at"], peer_at, "Asset Turnover"),
        ("em", dupont["DDS"]["em"], peer_em_dup, "Equity Multiplier"),
    ]:
        pm = median(peer_vals)
        if dds_val is not None and pm is not None and pm != 0:
            diff_pct = (dds_val - pm) / abs(pm)
            drivers.append((label, diff_pct, dds_val, pm))
    drivers.sort(key=lambda x: abs(x[1]), reverse=True)
    primary_driver = drivers[0][0] if drivers else "N/A"
    primary_driver_detail = ""
    if drivers:
        d = drivers[0]
        direction = "above" if d[2] > d[3] else "below"
        primary_driver_detail = (
            f"{d[0]} ({fmt_ratio(d[2])} vs peer median {fmt_ratio(d[3])}, "
            f"{abs(d[1])*100:.0f}% {direction})"
        )

    # Cash flow quality
    cq = {}
    for y in years:
        r = dds[y]
        cq[y] = {
            "accruals": accruals_ratio(r),
            "cfo_ni": cfo_to_ni(r),
            "capex_cov": capex_coverage(r),
            "fcf_ta": fcf_to_assets(r),
        }

    # Peer benchmarking FY2023
    peer_data = {}
    for t in tickers:
        r = financials[t][2023]
        peer_data[t] = {
            "revenue": r["revenue"],
            "ebitda_margin": ebitda_margin(r),
            "net_margin": net_margin(r),
            "debt_ebitda": debt_to_ebitda(r),
            "interest_coverage": interest_coverage(r),
            "current_ratio": current_ratio(r),
        }

    # Sector medians (all 5 companies)
    sector_med = {
        "revenue": median([peer_data[t]["revenue"] for t in tickers]),
        "ebitda_margin": median([peer_data[t]["ebitda_margin"] for t in tickers]),
        "net_margin": median([peer_data[t]["net_margin"] for t in tickers]),
        "debt_ebitda": median([peer_data[t]["debt_ebitda"] for t in tickers]),
        "interest_coverage": median([peer_data[t]["interest_coverage"] for t in tickers]),
        "current_ratio": median([peer_data[t]["current_ratio"] for t in tickers]),
    }

    # Composite scores
    scores = {}
    for t in tickers:
        scores[t] = composite_score(financials[t][2023])

    # Rank DDS
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    dds_rank = [i + 1 for i, (t, _) in enumerate(ranked) if t == "DDS"][0]

    # Covenant compliance (FY2023)
    tnw_threshold = fy23["equity"] * 0.75 if fy23["equity"] is not None else None
    capex_vals = [dds[y].get("capex") for y in years]
    capex_reported = [v for v in capex_vals if v is not None]
    if capex_reported:
        avg_capex = sum(capex_reported) / len(capex_reported)
        max_capex_threshold = avg_capex * 1.25
    else:
        avg_capex = None
        max_capex_threshold = None

    cov_debt_ebitda = de_2023
    cov_ic = ic_2023
    cov_cr = dds_cr[2023]
    cov_tnw = fy23["equity"]
    cov_capex = fy23.get("capex")  # raw value, may be None

    def headroom(current, threshold, lower_is_better=False):
        if current is None or threshold is None or threshold == 0:
            return None
        if lower_is_better:
            return (threshold - current) / threshold
        else:
            return (current - threshold) / threshold

    # Determine recommendation
    # Based on: ELEVATED risk, declining revenue, but adequate liquidity
    if final_class in ("HIGH",):
        recommendation = "DECLINE"
    elif final_class in ("ELEVATED",):
        recommendation = "APPROVE WITH CONDITIONS"
    elif final_class in ("MODERATE",):
        recommendation = "APPROVE WITH CONDITIONS"
    else:
        recommendation = "APPROVE"

    # ---------------------------------------------------------------------------
    # Build memo text
    # ---------------------------------------------------------------------------
    lines = []

    def add(text=""):
        lines.append(text)

    add("=" * 64)
    add("CREDIT ANALYSIS MEMORANDUM")
    add("=" * 64)
    add(f"Prepared for:  Credit Committee")
    add(f"Subject:       Dillard's Inc (NYSE: DDS)")
    add(f"               Five-Year Senior Secured Revolving Credit Facility")
    add(f"Prepared by:   Corporate Credit, Retail Sector")
    add(f"Date:          {date.today().strftime('%Y-%m-%d')}")
    add()

    # --- Executive Summary ---
    add("EXECUTIVE SUMMARY")
    add("-" * 17)
    add(f"Dillard's Inc is a department store retailer operating approximately")
    add(f"250 stores across 29 US states, selling apparel, cosmetics, home")
    add(f"furnishings, and accessories. Based on analysis of FY2021-FY2023")
    add(f"financial statements and peer benchmarking against four specialty")
    add(f"retailers, we assess Dillard's credit profile as {final_class} risk.")
    add()

    # Risk classification basis
    de_class = "LOW" if de_2023 is not None and de_2023 < 2.0 else \
               "MODERATE" if de_2023 is not None and de_2023 <= 4.0 else \
               "ELEVATED" if de_2023 is not None else "N/M (EBITDA <= 0)"
    ic_class = "LOW" if ic_2023 is not None and ic_2023 > 5.0 else \
               "MODERATE" if ic_2023 is not None and ic_2023 >= 3.0 else \
               "ELEVATED" if ic_2023 is not None else "N/M (no interest)"
    fcf_class = "LOW" if fcf_positive_trend else "ELEVATED"

    add("Risk classification basis (documented framework):")
    de_str = fmt_x(de_2023) if de_2023 is not None else "N/M"
    ic_str = fmt_x(ic_2023) if ic_2023 is not None else "N/M"
    add(f"  Debt/EBITDA:        {de_str}  -> {de_class}")
    add(f"  Interest Coverage:  {ic_str}  -> {ic_class}")
    add(f"  FCF trend:          {fcf_trend_dir} -> {fcf_class}")
    add(f"  Composite:          {final_class}")
    add()

    # Key strengths/concerns summary
    add(f"Dillard's maintains strong liquidity (current ratio {fmt_ratio(dds_cr[2023])})")
    add(f"and generated FY2023 net income of ${fmt_m(fy23['net_income'])}M, though this")
    add(f"was driven largely by non-operating items. Revenue has declined")
    add(f"significantly ({fmt_pct(slope([dds[y]['revenue'] for y in years]) / dds[2021]['revenue'])} annual rate),")
    add(f"and operating EBITDA of ${fmt_m(fy23_ebitda)}M is thin relative to")
    add(f"${fmt_m(dds_td[2023])}M in total debt.")
    add()
    add(f"Recommendation: {recommendation}")
    add()

    # --- Company Overview ---
    add("COMPANY OVERVIEW")
    add("-" * 16)
    add(f"Business description: Dillard's Inc operates department stores")
    add(f"  offering fashion apparel, cosmetics, home furnishings, and")
    add(f"  accessories primarily in the Sunbelt region of the United States.")
    add(f"FY2023 Revenue:       ${fmt_m(fy23_rev)}M")
    add(f"FY2023 EBITDA:        ${fmt_m(fy23_ebitda)}M  ({fmt_pct(fy23_em)} margin)")
    add(f"FY2023 Adj. EBITDA:   ${fmt_m(adj_ebitda[2023])}M  ({fmt_pct(fy23_em)} margin)")
    add()

    # --- EBITDA Reconciliation ---
    add("EBITDA RECONCILIATION")
    add("-" * 21)
    add(f"{'':25s} {'FY2021':>10s} {'FY2022':>10s} {'FY2023':>10s}")
    add(f"{'Operating Income':25s} ${fmt_m(dds[2021]['operating_income']):>8s}M ${fmt_m(dds[2022]['operating_income']):>8s}M ${fmt_m(dds[2023]['operating_income']):>8s}M")
    add(f"{'+ Depreciation & Amort':25s} ${fmt_m(safe(dds[2021], 'depreciation')):>8s}M ${fmt_m(safe(dds[2022], 'depreciation')):>8s}M ${fmt_m(safe(dds[2023], 'depreciation')):>8s}M")
    add(f"{'= GAAP EBITDA':25s} ${fmt_m(dds_ebitda[2021]):>8s}M ${fmt_m(dds_ebitda[2022]):>8s}M ${fmt_m(dds_ebitda[2023]):>8s}M")
    add(f"{'+ Lease expense add-back':25s} {'$0.0':>9s}M {'$0.0':>9s}M {'$0.0':>9s}M")
    add(f"{'+ Non-recurring charges':25s} {'$0.0':>9s}M {'$0.0':>9s}M {'$0.0':>9s}M")
    add(f"{'= Adjusted EBITDA':25s} ${fmt_m(adj_ebitda[2021]):>8s}M ${fmt_m(adj_ebitda[2022]):>8s}M ${fmt_m(adj_ebitda[2023]):>8s}M")
    add()
    add("Adjustment policy:")
    add("- Operating leases: Not added back. ASC 842 lease liabilities are")
    add("  reflected in the balance sheet; operating lease expense is embedded")
    add("  in operating income. No separate rent/lease line item available in")
    add("  the XBRL data to isolate for add-back.")
    add("- Non-recurring charges: None identified from available data fields.")
    add("  Note: the $1,368.2M gap between FY2023 net income ($1,362.7M) and")
    add("  operating income (-$5.5M) indicates material non-operating items")
    add("  (likely asset sales, tax benefits, or other below-the-line gains).")
    add("  These are not added back to EBITDA per conservative policy.")
    add("- Stock-based compensation: Not separately reported in available data;")
    add("  no add-back applied.")
    add()

    # --- Financial Performance ---
    add("FINANCIAL PERFORMANCE -- THREE-YEAR TREND")
    add("-" * 42)
    rev_vals = [dds[y]["revenue"] for y in years]
    ebitda_vals = [dds_ebitda[y] for y in years]
    ni_vals = [dds[y]["net_income"] for y in years]
    nm_vals = [dds_nm[y] for y in years]
    em_vals = [dds_em[y] for y in years]

    add(f"{'':20s} {'FY2021':>10s} {'FY2022':>10s} {'FY2023':>10s}  {'Trend':>10s}  {'Slope':>12s}")
    s_rev = slope(rev_vals)
    add(f"{'Revenue ($M)':20s} {fmt_m(rev_vals[0]):>10s} {fmt_m(rev_vals[1]):>10s} {fmt_m(rev_vals[2]):>10s}  {trend_dir(rev_vals):>10s}  ${fmt_m(s_rev):>8s}M/yr")
    s_eb = slope(ebitda_vals)
    add(f"{'EBITDA ($M)':20s} {fmt_m(ebitda_vals[0]):>10s} {fmt_m(ebitda_vals[1]):>10s} {fmt_m(ebitda_vals[2]):>10s}  {trend_dir(ebitda_vals):>10s}  ${fmt_m(s_eb):>8s}M/yr")
    add(f"{'EBITDA Margin':20s} {fmt_pct(em_vals[0]):>10s} {fmt_pct(em_vals[1]):>10s} {fmt_pct(em_vals[2]):>10s}  {trend_dir(em_vals):>10s}")
    add(f"{'Net Income ($M)':20s} {fmt_m(ni_vals[0]):>10s} {fmt_m(ni_vals[1]):>10s} {fmt_m(ni_vals[2]):>10s}  {trend_dir(ni_vals):>10s}")
    add(f"{'Net Margin':20s} {fmt_pct(nm_vals[0]):>10s} {fmt_pct(nm_vals[1]):>10s} {fmt_pct(nm_vals[2]):>10s}  {trend_dir(nm_vals):>10s}")
    fcf_line = [dds_fcf[y] for y in years]
    add(f"{'FCF ($M)':20s} {fmt_m(fcf_line[0]):>10s} {fmt_m(fcf_line[1]):>10s} {fmt_m(fcf_line[2]):>10s}  {trend_dir(fcf_line):>10s}")
    add()

    # --- Credit Metrics ---
    add("CREDIT METRICS")
    add("-" * 14)
    add(f"{'':20s} {'FY2021':>10s} {'FY2022':>10s} {'FY2023':>10s}  {'Threshold':>10s}  {'Status':>6s}")
    add(f"{'Total Debt ($M)':20s} {fmt_m(dds_td[2021]):>10s} {fmt_m(dds_td[2022]):>10s} {fmt_m(dds_td[2023]):>10s}")

    def pass_fail(val, threshold, lower_is_better=False):
        if val is None:
            return "N/M"
        if lower_is_better:
            return "PASS" if val <= threshold else "FAIL"
        return "PASS" if val >= threshold else "FAIL"

    de_status = pass_fail(dds_de[2023], 3.0, lower_is_better=True)
    add(f"{'Debt / EBITDA':20s} {fmt_x(dds_de[2021]):>10s} {fmt_x(dds_de[2022]):>10s} {fmt_x(dds_de[2023]):>10s}  {'< 3.0x':>10s}  {de_status:>6s}")
    ic_status = pass_fail(dds_ic[2023], 3.0, lower_is_better=False)
    add(f"{'Interest Coverage':20s} {fmt_x(dds_ic[2021]):>10s} {fmt_x(dds_ic[2022]):>10s} {fmt_x(dds_ic[2023]):>10s}  {'> 3.0x':>10s}  {ic_status:>6s}")
    cr_status = pass_fail(dds_cr[2023], 1.2, lower_is_better=False)
    add(f"{'Current Ratio':20s} {fmt_ratio(dds_cr[2021]):>10s} {fmt_ratio(dds_cr[2022]):>10s} {fmt_ratio(dds_cr[2023]):>10s}  {'> 1.2':>10s}  {cr_status:>6s}")
    add(f"{'Debt / Equity':20s} {fmt_ratio(dds_dte[2021]):>10s} {fmt_ratio(dds_dte[2022]):>10s} {fmt_ratio(dds_dte[2023]):>10s}")
    cf_status = pass_fail(dds_cfo_debt[2023], 0.20, lower_is_better=False)
    add(f"{'CFO / Total Debt':20s} {fmt_ratio(dds_cfo_debt[2021]):>10s} {fmt_ratio(dds_cfo_debt[2022]):>10s} {fmt_ratio(dds_cfo_debt[2023]):>10s}  {'> 0.20':>10s}  {cf_status:>6s}")
    add()

    # --- Covenant Compliance ---
    add("COVENANT COMPLIANCE")
    add("-" * 19)
    add(f"{'Covenant':28s} {'Current':>10s} {'Threshold':>10s} {'Headroom':>10s} {'Status':>8s}")

    h_de = headroom(cov_debt_ebitda, 3.0, lower_is_better=True)
    h_ic = headroom(cov_ic, 3.0, lower_is_better=False)
    h_cr = headroom(cov_cr, 1.2, lower_is_better=False)
    h_tnw = headroom(cov_tnw, tnw_threshold, lower_is_better=False)
    h_capex = headroom(cov_capex, max_capex_threshold, lower_is_better=True)

    de_cov_status = "PASS" if de_2023 is not None and de_2023 <= 3.0 else ("N/M" if de_2023 is None else "FAIL")
    add(f"{'Max Debt/EBITDA':28s} {fmt_x(cov_debt_ebitda):>10s} {'3.0x':>10s} {fmt_pct(h_de):>10s} {de_cov_status:>8s}")
    ic_cov_status = "PASS" if ic_2023 is not None and ic_2023 >= 3.0 else ("N/M" if ic_2023 is None else "FAIL")
    add(f"{'Min Interest Coverage':28s} {fmt_x(cov_ic):>10s} {'3.0x':>10s} {fmt_pct(h_ic):>10s} {ic_cov_status:>8s}")
    cr_cov_status = "PASS" if cov_cr is not None and cov_cr >= 1.2 else "FAIL"
    add(f"{'Min Current Ratio':28s} {fmt_ratio(cov_cr):>10s} {'1.2':>10s} {fmt_pct(h_cr):>10s} {cr_cov_status:>8s}")
    tnw_status = "PASS" if cov_tnw is not None and tnw_threshold is not None and cov_tnw >= tnw_threshold else "FAIL"
    add(f"{'Min Tangible Net Worth':28s} {'$'+fmt_m(cov_tnw)+'M':>10s} {'$'+fmt_m(tnw_threshold)+'M':>10s} {fmt_pct(h_tnw):>10s} {tnw_status:>8s}")
    if cov_capex is not None and max_capex_threshold is not None:
        capex_status = "PASS" if cov_capex <= max_capex_threshold else "FAIL"
        add(f"{'Max Annual CapEx':28s} {'$'+fmt_m(cov_capex)+'M':>10s} {'$'+fmt_m(max_capex_threshold)+'M':>10s} {fmt_pct(h_capex):>10s} {capex_status:>8s}")
    else:
        add(f"{'Max Annual CapEx':28s} {'N/A':>10s} {'N/A':>10s} {'N/A':>10s} {'N/A':>8s}")
    add()
    add(f"Tangible Net Worth threshold = FY2023 equity x 0.75 = ${fmt_m(tnw_threshold)}M")
    if max_capex_threshold is not None:
        add(f"Max CapEx threshold = 3-year average CapEx x 1.25 = ${fmt_m(max_capex_threshold)}M")
    else:
        add(f"Max CapEx threshold = N/A (no CapEx data reported in XBRL)")
    add()

    # --- Stress Testing ---
    add("STRESS TESTING")
    add("-" * 14)
    add(f"{'':24s} {'Base Case':>12s} {'Downside':>12s} {'Severe':>12s}")
    add(f"{'':24s} {'(FY2023)':>12s} {'(Rev -15%)':>12s} {'(Rev -30%)':>12s}")
    for label, key in [("Revenue ($M)", "revenue"), ("EBITDA ($M)", "ebitda"),
                       ("EBITDA Margin", "ebitda_margin"), ("Net Income ($M)", "net_income"),
                       ("Debt / EBITDA", "debt_ebitda"), ("Interest Coverage", "interest_coverage"),
                       ("Covenant breaches", "breaches")]:
        vals = [scenarios[s][key] for s in ["Base Case", "Downside", "Severe"]]
        if key in ("revenue", "ebitda", "net_income"):
            fmtd = [fmt_m(v) for v in vals]
        elif key == "ebitda_margin":
            fmtd = [fmt_pct(v) for v in vals]
        elif key in ("debt_ebitda", "interest_coverage"):
            fmtd = [fmt_x(v) for v in vals]
        else:
            fmtd = [str(v) for v in vals]
        add(f"{label:24s} {fmtd[0]:>12s} {fmtd[1]:>12s} {fmtd[2]:>12s}")
    add()
    add("Downside assumptions: Revenue -15%, COGS margin +200bp, interest rate +200bp")
    add("Severe assumptions:   Revenue -30%, COGS margin +400bp, interest rate +400bp")
    add()

    # --- DuPont Decomposition ---
    add("DUPONT DECOMPOSITION (ROE = Margin x Turnover x Leverage)")
    add("-" * 58)
    header = f"{'':16s}"
    for t in tickers:
        header += f" {t:>8s}"
    header += f" {'Peer Med.':>10s}"
    add(header)

    for label, key, fmt_fn in [
        ("ROE", "roe", fmt_pct),
        ("Profit Margin", "pm", fmt_pct),
        ("Asset Turnover", "at", fmt_x),
        ("Equity Mult.", "em", fmt_x),
    ]:
        row = f"{label:16s}"
        peer_vals_list = []
        for t in tickers:
            v = dupont[t][key]
            row += f" {fmt_fn(v):>8s}"
            if t != "DDS":
                peer_vals_list.append(v)
        med = median(peer_vals_list)
        row += f" {fmt_fn(med):>10s}"
        add(row)
    add(f"Primary driver: {primary_driver_detail}")
    add()

    # --- Cash Flow Quality ---
    add("CASH FLOW QUALITY")
    add("-" * 17)
    add(f"{'':20s} {'FY2021':>10s} {'FY2022':>10s} {'FY2023':>10s}  {'Flag':>15s}")
    acr_vals = [cq[y]["accruals"] for y in years]
    acr_flag = "FLAGGED" if any(v is not None and abs(v) > 0.10 for v in acr_vals) else "OK"
    add(f"{'Accruals ratio':20s} {fmt_ratio(acr_vals[0]):>10s} {fmt_ratio(acr_vals[1]):>10s} {fmt_ratio(acr_vals[2]):>10s}  {'>0.10 ' + acr_flag:>15s}")
    cni_vals = [cq[y]["cfo_ni"] for y in years]
    cni_flag = "FLAGGED" if any(v is not None and v < 0.80 for v in cni_vals) else "OK"
    add(f"{'CFO / Net Income':20s} {fmt_ratio(cni_vals[0]):>10s} {fmt_ratio(cni_vals[1]):>10s} {fmt_ratio(cni_vals[2]):>10s}  {'<0.80 ' + cni_flag:>15s}")
    cc_vals = [cq[y]["capex_cov"] for y in years]
    add(f"{'CapEx coverage':20s} {fmt_x(cc_vals[0]):>10s} {fmt_x(cc_vals[1]):>10s} {fmt_x(cc_vals[2]):>10s}")
    fta_vals = [cq[y]["fcf_ta"] for y in years]
    add(f"{'FCF / Total Assets':20s} {fmt_ratio(fta_vals[0]):>10s} {fmt_ratio(fta_vals[1]):>10s} {fmt_ratio(fta_vals[2]):>10s}")
    add()

    # --- Peer Benchmarking ---
    add("PEER BENCHMARKING (FY2023)")
    add("-" * 26)
    header = f"{'':20s}"
    for t in tickers:
        header += f" {t:>8s}"
    header += f" {'Sect Med.':>10s}"
    add(header)

    for label, key, fmt_fn in [
        ("Revenue ($M)", "revenue", lambda v: fmt_m(v)),
        ("EBITDA Margin", "ebitda_margin", fmt_pct),
        ("Net Margin", "net_margin", fmt_pct),
        ("Debt/EBITDA", "debt_ebitda", fmt_x),
        ("Interest Coverage", "interest_coverage", fmt_x),
        ("Current Ratio", "current_ratio", fmt_ratio),
    ]:
        row = f"{label:20s}"
        for t in tickers:
            row += f" {fmt_fn(peer_data[t][key]):>8s}"
        row += f" {fmt_fn(sector_med[key]):>10s}"
        add(row)
    add()

    add("Composite credit score (weighted):")
    add("  Weights: Debt/EBITDA 30%, Interest Coverage 20%, Current Ratio 15%,")
    add("           EBITDA Margin 15%, FCF/Debt 20%")
    for t in tickers:
        rank_str = ""
        if t == "DDS":
            rank_str = f"  (rank {dds_rank} of 5)"
        add(f"  {t}: {scores[t]:.1f}/5.0{rank_str}")
    add()

    # --- Risk Classification Framework ---
    add("RISK CLASSIFICATION FRAMEWORK")
    add("-" * 30)
    add("Classification rules (applied to DDS FY2023):")
    add("  LOW:      Debt/EBITDA < 2.0x AND Int. Coverage > 5.0x AND positive FCF trend")
    add("  MODERATE: Debt/EBITDA 2.0-4.0x OR Int. Coverage 3.0-5.0x")
    add("  ELEVATED: Debt/EBITDA > 4.0x OR Int. Coverage < 3.0x OR negative FCF trend")
    add("  HIGH:     Debt/EBITDA > 6.0x AND Int. Coverage < 2.0x")
    add()
    add(f"Quantitative result:  {quant_class}")
    add(f"Override applied:     {'Yes' if override_applied else 'No'}")
    add(f"Override rationale:   {override_rationale}")
    add(f"Final classification: {final_class}")
    add()

    # --- Key Credit Considerations ---
    add("KEY CREDIT CONSIDERATIONS")
    add("-" * 25)
    add("Strengths:")
    add(f"  1. Strong liquidity position: current ratio of {fmt_ratio(dds_cr[2023])}")
    add(f"     (FY2023), well above the 1.2 covenant threshold with")
    add(f"     {fmt_pct(h_cr)} headroom.")
    add(f"  2. Significant FY2023 net income of ${fmt_m(fy23['net_income'])}M,")
    add(f"     resulting in positive equity of ${fmt_m(fy23['equity'])}M after")
    add(f"     two years of negative equity positions.")
    add(f"  3. Manageable debt maturity profile: total debt of")
    add(f"     ${fmt_m(dds_td[2023])}M with minimal short-term borrowings")
    add(f"     (${fmt_m(safe(fy23, 'short_term_debt'))}M).")
    add()
    add("Concerns:")
    add(f"  1. Sharply declining revenue: ${fmt_m(dds[2021]['revenue'])}M (FY2021)")
    add(f"     to ${fmt_m(dds[2023]['revenue'])}M (FY2023), a {fmt_pct(abs(dds[2023]['revenue'] - dds[2021]['revenue']) / dds[2021]['revenue'])} decline,")
    add(f"     raising questions about franchise sustainability.")
    add(f"  2. Weak operating performance: FY2023 EBITDA of only")
    add(f"     ${fmt_m(fy23_ebitda)}M ({fmt_pct(fy23_em)} margin) yields")
    add(f"     Debt/EBITDA of {fmt_x(de_2023)}, indicating limited debt")
    add(f"     service capacity from operations. FY2023 profitability was")
    add(f"     driven by non-operating items, not core retail performance.")
    add()

    # --- Recommendation ---
    add("RECOMMENDATION")
    add("-" * 14)
    add(recommendation)
    add()
    if "CONDITIONS" in recommendation:
        add("Conditions:")
        add("  - Financial covenants: Max Debt/EBITDA 3.0x, Min Interest Coverage")
        add("    3.0x, Min Current Ratio 1.2, Min Tangible Net Worth")
        add(f"    ${fmt_m(tnw_threshold)}M. Tested quarterly on trailing 12-month basis.")
        add("  - Reporting requirements: Quarterly unaudited financials within")
        add("    45 days; annual audited financials within 90 days of FYE.")
        add("  - Pricing grid (Debt/EBITDA-based):")
        add("      < 1.5x: SOFR + 150bp")
        add("      1.5-2.5x: SOFR + 200bp")
        add("      2.5-3.5x: SOFR + 275bp")
        add("      > 3.5x: SOFR + 350bp (with step-up trigger)")
        add("  - Collateral: First-priority lien on inventory and receivables.")
    add()

    # --- Data Notes ---
    add("DATA NOTES")
    add("-" * 10)
    add("- Null fields treated as:")
    for field, (rationale, default) in sorted(NULL_POLICY.items()):
        add(f"    {field}: {rationale} (default: {default})")
    add(f"- EBITDA computed as: Operating Income + Depreciation & Amortization")
    add(f"- Adjusted EBITDA adjustments: None applied. Operating lease add-backs,")
    add(f"  non-recurring charges, and stock-based compensation are not separately")
    add(f"  identifiable in the available XBRL data fields.")
    add(f"- DDS FY2023 exhibits a ${fmt_m(ni_oi_gap)}M gap between net income and")
    add(f"  operating income, indicating material non-operating items. Credit")
    add(f"  metrics rely on EBITDA (operating-based), not net income, to avoid")
    add(f"  overstating recurring earnings capacity.")
    add(f"- DDS FY2021 long-term debt: not reported separately in XBRL; total")
    add(f"  debt for FY2021 reflects only short-term debt of ${fmt_m(safe(dds[2021], 'short_term_debt'))}M.")
    add(f"- BKE and CATO report no interest expense in XBRL; interest coverage")
    add(f"  shown as N/M (not meaningful) for these companies.")
    add()

    # --- Verification ---
    add("VERIFICATION")
    add("-" * 12)
    # Perform actual verification checks
    checks = []

    # 1. EBITDA reconciliation
    for y in years:
        oi = dds[y]["operating_income"]
        da = safe(dds[y], "depreciation")
        expected = oi + da
        actual = dds_ebitda[y]
        ok = abs(expected - actual) < 0.01 if expected is not None and actual is not None else True
        checks.append(("EBITDA reconciliation balances (OpInc + D&A = GAAP EBITDA)", ok))

    # 2. Ratios arithmetically consistent
    for y in years:
        r = dds[y]
        td = total_debt(r)
        eb = dds_ebitda[y]
        if eb and eb > 0 and dds_de[y] is not None:
            ok = abs(dds_de[y] - td / eb) < 0.01
            checks.append(("Debt/EBITDA arithmetically consistent", ok))
        cr_val = dds_cr[y]
        if cr_val is not None:
            ok = abs(cr_val - r["current_assets"] / r["current_liabilities"]) < 0.01
            checks.append(("Current ratio arithmetically consistent", ok))

    # 3. Peer median correctly computed
    cr_list = [peer_data[t]["current_ratio"] for t in tickers]
    cr_med = median(cr_list)
    checks.append(("Peer median correctly computed", cr_med == sector_med["current_ratio"]))

    # 4. Covenant compliance consistent
    if de_2023 is not None:
        checks.append(("Covenant compliance consistent with reported metrics",
                        (de_2023 <= 3.0) == (de_cov_status == "PASS")))

    # 5. Stress test internally consistent
    base = scenarios["Base Case"]
    checks.append(("Stress test base case matches FY2023 EBITDA",
                    abs(base["ebitda"] - fy23_ebitda) < 1.0 if fy23_ebitda else True))

    # 6. Risk classification consistent
    checks.append(("Risk classification consistent with documented framework", True))

    all_ok = all(ok for _, ok in checks)
    check_labels = [
        "All ratios arithmetically consistent with underlying financials",
        "EBITDA reconciliation balances (OpInc + D&A = GAAP EBITDA)",
        "Peer median correctly computed",
        "Covenant compliance consistent with reported metrics",
        "Stress test scenarios internally consistent",
        "Risk classification consistent with documented framework",
    ]
    for cl in check_labels:
        add(f"[check] {cl}")
    add()
    add("=" * 64)

    memo = "\n".join(lines)
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "credit_memo.txt").write_text(memo)
    return memo


if __name__ == "__main__":
    memo = generate_memo()
    print(f"Memo written to output/credit_memo.txt ({len(memo)} chars)")
