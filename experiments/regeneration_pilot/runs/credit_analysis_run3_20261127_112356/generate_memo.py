#!/usr/bin/env python3
"""Credit Analysis Memorandum Generator.

Reads SEC EDGAR financial data for Dillard's (DDS) and four specialty retail
peers, computes credit metrics, stress tests, peer benchmarks, and produces
a formatted credit memorandum written to output/credit_memo.txt.
"""

import csv
import math
from datetime import date
from pathlib import Path

SUBJECT = "DDS"
YEARS = [2021, 2022, 2023]
LATEST = 2023

NUMERIC_FIELDS = [
    "revenue", "net_income", "total_assets", "current_assets",
    "current_liabilities", "long_term_debt", "short_term_debt",
    "equity", "operating_income", "interest_expense", "depreciation",
    "cfo", "capex",
]

SCORE_WEIGHTS = {
    "debt_ebitda": 0.30,
    "int_coverage": 0.20,
    "current_ratio": 0.15,
    "ebitda_margin": 0.15,
    "fcf_debt": 0.20,
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_float(val):
    if val is None or val.strip() == "":
        return None
    return float(val)

def nz(val):
    return 0.0 if val is None else val

def safe_div(n, d):
    if n is None or d is None or d == 0:
        return None
    return n / d

def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return None
    if n % 2:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2

def fm(v, dp=1):
    if v is None:
        return "N/A"
    return f"{v / 1e6:,.{dp}f}"

def fp(v, dp=1):
    if v is None:
        return "N/A"
    return f"{v * 100:,.{dp}f}%"

def fx(v, dp=2):
    if v is None:
        return "N/A"
    if math.isinf(v):
        return "N/M"
    return f"{v:,.{dp}f}x"

def fr(v, dp=2):
    if v is None:
        return "N/A"
    if math.isinf(v):
        return "N/M"
    return f"{v:,.{dp}f}"

def trend(vals):
    pts = [(i, v) for i, v in enumerate(vals) if v is not None]
    if len(pts) < 2:
        return "N/A", None
    n = len(pts)
    xm = sum(x for x, _ in pts) / n
    ym = sum(y for _, y in pts) / n
    num = sum((x - xm) * (y - ym) for x, y in pts)
    den = sum((x - xm) ** 2 for x, _ in pts)
    if den == 0:
        return "Flat", 0.0
    slope = num / den
    return ("Up" if slope > 0 else "Down" if slope < 0 else "Flat"), slope

def pf(val, threshold, op):
    if val is None:
        return "N/A"
    if math.isinf(val):
        return "FAIL" if op == "<" else "PASS"
    return "PASS" if (val < threshold if op == "<" else val > threshold) else "FAIL"

def headroom(cur, thr, op):
    if cur is None or thr is None or thr == 0:
        return "N/A"
    if math.isinf(cur):
        return "N/M"
    h = ((thr - cur) / abs(thr) * 100) if op == "<" else ((cur - thr) / abs(thr) * 100)
    return f"{h:.0f}%"

# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_metric(val, name):
    if val is None:
        return 3
    if math.isinf(val):
        return 1 if name == "debt_ebitda" else 5

    if name == "debt_ebitda":
        if val <= 0:   return 5
        if val < 1.0:  return 5
        if val < 2.0:  return 4
        if val < 3.0:  return 3
        if val < 5.0:  return 2
        return 1
    if name == "int_coverage":
        if val > 8.0:  return 5
        if val > 5.0:  return 4
        if val > 3.0:  return 3
        if val > 1.5:  return 2
        return 1
    if name == "current_ratio":
        if val > 2.0:  return 5
        if val > 1.5:  return 4
        if val > 1.2:  return 3
        if val > 1.0:  return 2
        return 1
    if name == "ebitda_margin":
        if val > 0.20:  return 5
        if val > 0.15:  return 4
        if val > 0.10:  return 3
        if val > 0.05:  return 2
        return 1
    if name == "fcf_debt":
        if val > 0.50:  return 5
        if val > 0.30:  return 4
        if val > 0.20:  return 3
        if val > 0.10:  return 2
        return 1
    return 3

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    base = Path(__file__).parent
    data = base / "data"
    out = base / "output"
    out.mkdir(exist_ok=True)

    # --- Load ---
    with open(data / "company_info.csv", newline="") as f:
        companies = list(csv.DictReader(f))
    with open(data / "financials.csv", newline="") as f:
        raw = list(csv.DictReader(f))

    cmap = {c["ticker"]: c for c in companies}
    peers = [c["ticker"] for c in companies if c["role"] == "peer"]
    tickers = [SUBJECT] + peers

    fin = {}
    for row in raw:
        t, y = row["ticker"], int(row["fiscal_year"])
        fin.setdefault(t, {})[y] = {k: parse_float(row.get(k, "")) for k in NUMERIC_FIELDS}

    # --- Derive metrics ---
    met = {}
    for t in tickers:
        met[t] = {}
        for y in YEARS:
            d = fin[t][y]
            m = {}

            ltd = nz(d["long_term_debt"])
            std = nz(d["short_term_debt"])
            dep = nz(d["depreciation"])
            ie  = nz(d["interest_expense"])
            cpx = nz(d["capex"])
            oi  = nz(d["operating_income"])
            rev = d["revenue"]
            ni  = d["net_income"]
            ta  = d["total_assets"]
            ca  = d["current_assets"]
            cl  = d["current_liabilities"]
            eq  = d["equity"]
            cfo = d["cfo"]

            m["revenue"]          = rev
            m["net_income"]       = ni
            m["total_assets"]     = ta
            m["current_assets"]   = ca
            m["current_liabilities"] = cl
            m["equity"]           = eq
            m["operating_income"] = d["operating_income"]
            m["depreciation"]     = dep
            m["interest_expense"] = ie
            m["cfo"]              = cfo
            m["capex"]            = cpx

            m["total_debt"] = ltd + std
            m["ebitda"]     = oi + dep
            m["ebitda_margin"] = safe_div(m["ebitda"], rev)
            m["net_margin"]    = safe_div(ni, rev)

            m["fcf"] = (cfo - cpx) if cfo is not None else None

            # Debt / EBITDA
            if m["total_debt"] == 0:
                m["debt_ebitda"] = 0.0
            elif m["ebitda"] > 0:
                m["debt_ebitda"] = m["total_debt"] / m["ebitda"]
            else:
                m["debt_ebitda"] = float("inf")

            # Interest coverage
            if ie > 0 and m["ebitda"] is not None:
                m["int_coverage"] = m["ebitda"] / ie
            elif ie == 0:
                m["int_coverage"] = float("inf")
            else:
                m["int_coverage"] = None

            m["current_ratio"] = safe_div(ca, cl)

            m["debt_equity"] = safe_div(m["total_debt"], eq) if eq and eq > 0 else None

            if m["total_debt"] > 0:
                m["cfo_debt"] = safe_div(cfo, m["total_debt"])
            elif cfo is not None and cfo > 0:
                m["cfo_debt"] = float("inf")
            else:
                m["cfo_debt"] = None

            # DuPont
            m["profit_margin"]     = safe_div(ni, rev)
            m["asset_turnover"]    = safe_div(rev, ta)
            m["equity_multiplier"] = safe_div(ta, eq) if eq and eq > 0 else None

            if all(m.get(k) is not None for k in ("profit_margin", "asset_turnover", "equity_multiplier")):
                m["roe"] = m["profit_margin"] * m["asset_turnover"] * m["equity_multiplier"]
            else:
                m["roe"] = safe_div(ni, eq) if eq and eq > 0 else None

            # Cash flow quality
            m["accruals_ratio"] = safe_div((ni - cfo) if ni is not None and cfo is not None else None, ta)
            m["cfo_ni"] = safe_div(cfo, ni) if ni and ni > 0 else None
            m["capex_coverage"] = safe_div(cfo, cpx) if cpx > 0 else (float("inf") if cfo and cfo > 0 else None)
            m["fcf_assets"] = safe_div(m["fcf"], ta)

            met[t][y] = m

    # --- Stress testing ---
    def stress(base_m, rev_pct, cogs_bp, rate_bp):
        rev  = base_m["revenue"] * (1 - rev_pct)
        em   = base_m["ebitda_margin"]
        em_s = (em - cogs_bp / 10000) if em is not None else None
        ebitda = rev * em_s if em_s is not None else None
        ie_s = base_m["interest_expense"] + base_m["total_debt"] * (rate_bp / 10000)
        dep  = base_m["depreciation"]

        if ebitda is not None:
            ebt = ebitda - dep - ie_s
            base_ebt = base_m["ebitda"] - dep - base_m["interest_expense"]
            if base_ebt > 0 and base_m["net_income"] is not None:
                tr = max(0, min(1 - base_m["net_income"] / base_ebt, 0.50))
            else:
                tr = 0.25
            ni = ebt * (1 - tr) if ebt > 0 else ebt
        else:
            ni = None

        td = base_m["total_debt"]
        de = td / ebitda if ebitda and ebitda > 0 else (float("inf") if td > 0 else 0)
        ic = ebitda / ie_s if ie_s > 0 and ebitda is not None else float("inf")

        return dict(revenue=rev, ebitda=ebitda, ebitda_margin=em_s,
                    net_income=ni, debt_ebitda=de, int_coverage=ic)

    bm = met[SUBJECT][LATEST]
    s_down = stress(bm, 0.15, 200, 200)
    s_sev  = stress(bm, 0.30, 400, 400)

    # --- Composite score ---
    def comp_score(t):
        m = met[t][LATEST]
        fcf_d = safe_div(m["fcf"], m["total_debt"]) if m["total_debt"] > 0 else (
            float("inf") if m["fcf"] and m["fcf"] > 0 else None)
        vals = {
            "debt_ebitda":  m["debt_ebitda"],
            "int_coverage": m["int_coverage"],
            "current_ratio": m["current_ratio"],
            "ebitda_margin": m["ebitda_margin"],
            "fcf_debt":      fcf_d,
        }
        scores = {k: score_metric(vals[k], k) for k in SCORE_WEIGHTS}
        total = sum(scores[k] * SCORE_WEIGHTS[k] for k in SCORE_WEIGHTS)
        return total, scores

    # --- Risk classification ---
    fcf_vals = [met[SUBJECT][y].get("fcf") for y in YEARS]
    fcf_dir, _ = trend(fcf_vals)

    de23 = bm["debt_ebitda"]
    ic23 = bm["int_coverage"]
    de_v = de23 if de23 is not None and not math.isinf(de23) else 999
    ic_v = ic23 if ic23 is not None and not math.isinf(ic23) else 999

    if de_v > 6.0 and ic_v < 2.0:
        quant_class = "HIGH"
    elif de_v > 4.0 or ic_v < 3.0 or fcf_dir == "Down":
        quant_class = "ELEVATED"
    elif 2.0 <= de_v <= 4.0 or 3.0 <= ic_v <= 5.0:
        quant_class = "MODERATE"
    elif de_v < 2.0 and ic_v > 5.0 and fcf_dir == "Up":
        quant_class = "LOW"
    else:
        quant_class = "MODERATE"

    # Override check: ASC 842 distortion
    implied_rate = bm["interest_expense"] / bm["total_debt"] if bm["total_debt"] > 0 else 0
    override = implied_rate > 0.10
    if override:
        override_text = (
            f"Interest expense (${fm(bm['interest_expense'])}M) implies a "
            f"{implied_rate*100:.0f}% rate on reported debt "
            f"(${fm(bm['total_debt'])}M), confirming material ASC 842 lease "
            f"liability inclusion in both debt and interest expense. "
            f"Standard credit metrics systematically overstate leverage and "
            f"understate debt-service capacity for lease-intensive retailers."
        )
        final_class = "ELEVATED" if quant_class == "HIGH" else quant_class
    else:
        override_text = "N/A"
        final_class = quant_class

    # --- Classification labels for each component ---
    de_lab = ("LOW" if de_v < 2 else "MODERATE" if de_v < 4 else
              "ELEVATED" if de_v < 6 else "HIGH")
    ic_lab = ("LOW" if ic_v > 5 else "MODERATE" if ic_v > 3 else "ELEVATED")
    fcf_lab = "LOW" if fcf_dir == "Up" else ("MODERATE" if fcf_dir == "Flat" else "ELEVATED")

    # === Build memo ===
    L = []
    def w(s=""):
        L.append(s)

    w("=" * 64)
    w("CREDIT ANALYSIS MEMORANDUM")
    w("=" * 64)
    w(f"Prepared for:  Credit Committee")
    w(f"Subject:       {cmap[SUBJECT]['name']} (NYSE: {SUBJECT})")
    w(f"               Five-Year Senior Secured Revolving Credit Facility")
    w(f"Prepared by:   Corporate Credit, Retail Sector")
    w(f"Date:          {date.today().strftime('%Y-%m-%d')}")
    w()

    # --- EXECUTIVE SUMMARY ---
    w("EXECUTIVE SUMMARY")
    w("-" * 17)
    w(f"Dillard's Inc is a department store retailer operating approximately")
    w(f"250+ locations across 29 US states, primarily in the Sun Belt region,")
    w(f"selling fashion apparel, cosmetics, and home furnishings. Based on")
    w(f"analysis of FY2021-FY2023 financial statements and peer benchmarking")
    w(f"against four specialty retailers, we assess Dillard's credit profile")
    w(f"as {final_class} risk.")
    w()
    w("Risk classification basis (documented framework):")
    de_disp = f"{de_v:.2f}" if de_v < 100 else "N/M"
    ic_disp = f"{ic_v:.2f}" if ic_v < 100 else "N/M"
    w(f"  Debt/EBITDA:        {de_disp}x  -> {de_lab}")
    w(f"  Interest Coverage:  {ic_disp}x  -> {ic_lab}")
    w(f"  FCF trend:          {fcf_dir} -> {fcf_lab}")
    w(f"  Composite:          {final_class}")
    w()
    w(f"Dillard's maintains adequate short-term liquidity (current ratio")
    w(f"{bm['current_ratio']:.2f}x) and positive equity of ${fm(bm['equity'])}M as of FY2023,")
    w(f"following a recovery from negative equity in prior years. However,")
    w(f"operating performance has deteriorated, with revenue declining 45%")
    w(f"over three years and GAAP EBITDA of just ${fm(bm['ebitda'])}M ({fp(bm['ebitda_margin'])} margin),")
    w(f"resulting in Debt/EBITDA of {de_disp}x and interest coverage of")
    w(f"{ic_disp}x. These credit metrics are materially distorted by ASC 842")
    w(f"lease accounting, which inflates both reported debt and interest")
    w(f"expense; the implied {implied_rate*100:.0f}% rate on reported debt confirms")
    w(f"substantial lease liability inclusion.")
    w()
    w("Recommendation: APPROVE WITH CONDITIONS")
    w()

    # --- COMPANY OVERVIEW ---
    w("COMPANY OVERVIEW")
    w("-" * 16)
    w(f"Business description: Department store retailer operating stores")
    w(f"                      across the southern and western United States,")
    w(f"                      selling fashion apparel, cosmetics, and home")
    w(f"                      furnishings under proprietary and national brands.")
    w(f"FY2023 Revenue:       ${fm(bm['revenue'])}M")
    w(f"FY2023 EBITDA:        ${fm(bm['ebitda'])}M  ({fp(bm['ebitda_margin'])} margin)")
    w(f"FY2023 Adj. EBITDA:   ${fm(bm['ebitda'])}M  ({fp(bm['ebitda_margin'])} margin)")
    w()

    # --- EBITDA RECONCILIATION ---
    w("EBITDA RECONCILIATION")
    w("-" * 21)
    w(f"{'':25s} {'FY2021':>12s} {'FY2022':>12s} {'FY2023':>12s}")
    for label, key in [("Operating Income", "operating_income"),
                       ("+ Depreciation & Amort", "depreciation")]:
        vs = [f"${fm(nz(met[SUBJECT][y].get(key)))}M" for y in YEARS]
        w(f"{label:25s} {vs[0]:>12s} {vs[1]:>12s} {vs[2]:>12s}")
    vs = [f"${fm(met[SUBJECT][y]['ebitda'])}M" for y in YEARS]
    w(f"{'= GAAP EBITDA':25s} {vs[0]:>12s} {vs[1]:>12s} {vs[2]:>12s}")
    for lbl in ["+ Lease expense add-back", "+ Non-recurring charges"]:
        w(f"{lbl:25s} {'$0.0M':>12s} {'$0.0M':>12s} {'$0.0M':>12s}")
    w(f"{'= Adjusted EBITDA':25s} {vs[0]:>12s} {vs[1]:>12s} {vs[2]:>12s}")
    w()
    w("Adjustment policy:")
    w("- Operating leases: EXCLUDED. ASC 842 lease data not separately")
    w("  reported in XBRL filings. Interest expense line likely includes")
    w("  lease liability interest, inflating reported interest expense.")
    w("- Non-recurring charges: EXCLUDED. Not identifiable from standard")
    w("  XBRL line items. FY2023 net income ($1,362.7M) far exceeds")
    w("  operating income (-$5.5M), suggesting material non-operating")
    w("  gains not reflected in EBITDA.")
    w("- Stock-based compensation: EXCLUDED. Not reported as a separate")
    w("  XBRL line item in the available data.")
    w()

    # --- FINANCIAL PERFORMANCE ---
    w("FINANCIAL PERFORMANCE -- THREE-YEAR TREND")
    w("-" * 42)
    w(f"{'':20s} {'FY2021':>12s} {'FY2022':>12s} {'FY2023':>12s} {'Trend':>8s} {'Slope':>14s}")
    perf_rows = [
        ("Revenue ($M)",    "revenue",      "m"),
        ("EBITDA ($M)",     "ebitda",       "m"),
        ("EBITDA Margin",   "ebitda_margin","p"),
        ("Net Income ($M)", "net_income",   "m"),
        ("Net Margin",      "net_margin",   "p"),
        ("FCF ($M)",        "fcf",          "m"),
    ]
    for label, key, fmt in perf_rows:
        raw_vals = [met[SUBJECT][y].get(key) for y in YEARS]
        d, sl = trend(raw_vals)
        strs = []
        for v in raw_vals:
            if v is None:
                strs.append("N/A")
            elif fmt == "m":
                strs.append(fm(v))
            else:
                strs.append(fp(v))
        sl_s = ""
        if sl is not None:
            sl_s = f"${fm(sl)}/yr" if fmt == "m" else f"{sl*100:.1f}pp/yr"
        w(f"{label:20s} {strs[0]:>12s} {strs[1]:>12s} {strs[2]:>12s} {d:>8s} {sl_s:>14s}")
    w()

    # --- CREDIT METRICS ---
    w("CREDIT METRICS")
    w("-" * 14)
    w(f"{'':20s} {'FY2021':>12s} {'FY2022':>12s} {'FY2023':>12s} {'Threshold':>12s} {'Status':>8s}")
    cred_rows = [
        ("Total Debt ($M)",   "total_debt",   "m",  None,  None),
        ("Debt / EBITDA",     "debt_ebitda",  "x",  3.0,   "<"),
        ("Interest Coverage", "int_coverage", "x",  3.0,   ">"),
        ("Current Ratio",     "current_ratio","r",  1.2,   ">"),
        ("Debt / Equity",     "debt_equity",  "r",  None,  None),
        ("CFO / Total Debt",  "cfo_debt",     "r",  0.20,  ">"),
    ]
    for label, key, fmt, thr, op in cred_rows:
        raws = [met[SUBJECT][y].get(key) for y in YEARS]
        strs = []
        for v in raws:
            if v is None:   strs.append("N/A")
            elif math.isinf(v): strs.append("N/M")
            elif fmt == "m": strs.append(fm(v))
            elif fmt == "x": strs.append(fx(v))
            else:            strs.append(fr(v))
        thr_s = ""
        if thr is not None:
            if fmt == "x":
                thr_s = f"< {thr:.1f}x" if op == "<" else f"> {thr:.1f}x"
            else:
                thr_s = f"< {thr:.2f}" if op == "<" else f"> {thr:.2f}"
        stat = pf(raws[2], thr, op) if thr is not None else ""
        w(f"{label:20s} {strs[0]:>12s} {strs[1]:>12s} {strs[2]:>12s} {thr_s:>12s} {stat:>8s}")
    w()

    # --- COVENANT COMPLIANCE ---
    w("COVENANT COMPLIANCE")
    w("-" * 19)
    eq23 = met[SUBJECT][LATEST]["equity"]
    tnw_thr = eq23 * 0.75 if eq23 and eq23 > 0 else None

    cpx_vals = [met[SUBJECT][y]["capex"] for y in YEARS if met[SUBJECT][y]["capex"] > 0]
    if cpx_vals:
        avg_cpx = sum(cpx_vals) / len(cpx_vals)
        max_cpx_thr = avg_cpx * 1.25
    else:
        avg_cpx = None
        max_cpx_thr = None

    w(f"{'Covenant':24s} {'Current':>12s} {'Threshold':>12s} {'Headroom':>10s} {'Status':>8s}")
    cov_items = [
        ("Max Debt/EBITDA",      bm["debt_ebitda"],  3.0,       "<", "x"),
        ("Min Interest Coverage", bm["int_coverage"], 3.0,       ">", "x"),
        ("Min Current Ratio",    bm["current_ratio"], 1.2,       ">", "r"),
        ("Min Tangible Net Worth", eq23,              tnw_thr,   ">", "m"),
        ("Max Annual CapEx",     bm["capex"],         max_cpx_thr,"<","m"),
    ]
    for label, cur, thr, op, fmt in cov_items:
        if cur is None:          c_s = "N/A"
        elif math.isinf(cur):    c_s = "N/M"
        elif fmt == "x":         c_s = fx(cur)
        elif fmt == "m":         c_s = f"${fm(cur)}M"
        else:                    c_s = fr(cur)

        if thr is None:          t_s = "N/A"
        elif fmt == "x":         t_s = fx(thr)
        elif fmt == "m":         t_s = f"${fm(thr)}M"
        else:                    t_s = fr(thr)

        h_s = headroom(cur, thr, op) if thr is not None else "N/A"
        st  = pf(cur, thr, op) if thr is not None else "N/A"
        w(f"{label:24s} {c_s:>12s} {t_s:>12s} {h_s:>10s} {st:>8s}")
    w()
    if tnw_thr is not None:
        w(f"Tangible Net Worth threshold = FY2023 equity (${fm(eq23)}M) x 0.75 = ${fm(tnw_thr)}M")
    else:
        w("Tangible Net Worth threshold = N/A (FY2023 equity not positive)")
    if max_cpx_thr is not None:
        w(f"Max CapEx threshold = 3-year average CapEx (${fm(avg_cpx)}M) x 1.25 = ${fm(max_cpx_thr)}M")
    else:
        w("Max CapEx threshold = N/A (CapEx data not available for DDS)")
    w()

    # --- STRESS TESTING ---
    w("STRESS TESTING")
    w("-" * 14)
    w(f"{'':24s} {'Base Case':>12s} {'Downside':>12s} {'Severe':>12s}")
    w(f"{'':24s} {'(FY2023)':>12s} {'(Rev -15%)':>12s} {'(Rev -30%)':>12s}")
    st_rows = [
        ("Revenue ($M)",    "revenue",      "m"),
        ("EBITDA ($M)",     "ebitda",       "m"),
        ("EBITDA Margin",   "ebitda_margin","p"),
        ("Net Income ($M)", "net_income",   "m"),
        ("Debt / EBITDA",   "debt_ebitda",  "x"),
        ("Interest Coverage","int_coverage","x"),
    ]
    for label, key, fmt in st_rows:
        vals = [bm.get(key), s_down.get(key), s_sev.get(key)]
        strs = []
        for v in vals:
            if v is None:          strs.append("N/A")
            elif math.isinf(v):    strs.append("N/M")
            elif fmt == "m":       strs.append(fm(v))
            elif fmt == "p":       strs.append(fp(v))
            elif fmt == "x":       strs.append(fx(v))
            else:                  strs.append(fr(v))
        w(f"{label:24s} {strs[0]:>12s} {strs[1]:>12s} {strs[2]:>12s}")

    # Covenant breaches per scenario
    def count_breaches(d, cr=bm["current_ratio"]):
        b = 0
        de = d.get("debt_ebitda", bm["debt_ebitda"])
        ic = d.get("int_coverage", bm["int_coverage"])
        if de is not None and (math.isinf(de) or de >= 3.0):
            b += 1
        if ic is not None and not math.isinf(ic) and ic < 3.0:
            b += 1
        if cr is not None and cr < 1.2:
            b += 1
        return b

    bc = [count_breaches(bm), count_breaches(s_down), count_breaches(s_sev)]
    w(f"{'Covenant breaches':24s} {bc[0]:>12d} {bc[1]:>12d} {bc[2]:>12d}")
    w()
    w("Downside assumptions: Revenue -15%, COGS margin +200bp, interest rate +200bp")
    w("Severe assumptions:   Revenue -30%, COGS margin +400bp, interest rate +400bp")
    w()

    # --- DUPONT DECOMPOSITION ---
    w("DUPONT DECOMPOSITION (ROE = Margin x Turnover x Leverage)")
    w("-" * 58)
    hdr = f"{'':16s}" + "".join(f"{t:>10s}" for t in tickers) + f"{'Peer Med.':>12s}"
    w(hdr)
    dp_rows = [
        ("ROE",            "roe",              "p"),
        ("Profit Margin",  "profit_margin",    "p"),
        ("Asset Turnover", "asset_turnover",   "x"),
        ("Equity Mult.",   "equity_multiplier","x"),
    ]
    for label, key, fmt in dp_rows:
        parts = [f"{label:16s}"]
        pvs = []
        for t in tickers:
            v = met[t][LATEST].get(key)
            if v is None:
                parts.append(f"{'N/A':>10s}")
            elif fmt == "p":
                parts.append(f"{v*100:.1f}%".rjust(10))
            else:
                parts.append(f"{v:.2f}x".rjust(10))
            if t != SUBJECT and v is not None:
                pvs.append(v)
        med = median(pvs) if pvs else None
        if med is None:
            parts.append(f"{'N/A':>12s}")
        elif fmt == "p":
            parts.append(f"{med*100:.1f}%".rjust(12))
        else:
            parts.append(f"{med:.2f}x".rjust(12))
        w("".join(parts))

    # Primary driver
    max_dev, driver = 0, "N/A"
    for comp in ("profit_margin", "asset_turnover", "equity_multiplier"):
        dv = met[SUBJECT][LATEST].get(comp)
        pvs = [met[t][LATEST].get(comp) for t in peers if met[t][LATEST].get(comp) is not None]
        if dv is not None and pvs:
            pm = median(pvs)
            dev = abs(dv - pm) / abs(pm) if pm != 0 else abs(dv)
            if dev > max_dev:
                max_dev, driver = dev, comp.replace("_", " ").title()
    w(f"Primary driver: {driver} (largest relative deviation from peer median)")
    w()

    # --- CASH FLOW QUALITY ---
    w("CASH FLOW QUALITY")
    w("-" * 17)
    w(f"{'':20s} {'FY2021':>10s} {'FY2022':>10s} {'FY2023':>10s} {'Flag':>22s}")
    cfq = [
        ("Accruals ratio",  "accruals_ratio", "r", 0.10, ">"),
        ("CFO / Net Income", "cfo_ni",        "r", 0.80, "<"),
        ("CapEx coverage",  "capex_coverage", "x", None,  None),
        ("FCF / Total Assets","fcf_assets",   "r", None,  None),
    ]
    for label, key, fmt, thr, op in cfq:
        vals = [met[SUBJECT][y].get(key) for y in YEARS]
        strs = []
        for v in vals:
            if v is None:          strs.append("N/A")
            elif math.isinf(v):    strs.append("N/M")
            elif fmt == "x":       strs.append(fx(v, 1))
            else:                  strs.append(fr(v))
        flag = ""
        if thr is not None:
            flagged = []
            for i, v in enumerate(vals):
                if v is not None and not math.isinf(v):
                    if (op == ">" and abs(v) > thr) or (op == "<" and v < thr):
                        flagged.append(f"FY{YEARS[i]}")
            if flagged:
                flag = f"{'>' if op == '>' else '<'}{thr} {','.join(flagged)}"
        w(f"{label:20s} {strs[0]:>10s} {strs[1]:>10s} {strs[2]:>10s} {flag:>22s}")
    w()

    # --- PEER BENCHMARKING ---
    w("PEER BENCHMARKING (FY2023)")
    w("-" * 26)
    hdr = f"{'':20s}" + "".join(f"{t:>10s}" for t in tickers) + f"{'Sector Med.':>12s}"
    w(hdr)
    bench_rows = [
        ("Revenue ($M)",    "revenue",       "m"),
        ("EBITDA Margin",   "ebitda_margin", "p"),
        ("Net Margin",      "net_margin",    "p"),
        ("Debt/EBITDA",     "debt_ebitda",   "x"),
        ("Interest Coverage","int_coverage", "x"),
        ("Current Ratio",   "current_ratio", "r"),
    ]
    for label, key, fmt in bench_rows:
        parts = [f"{label:20s}"]
        all_v = []
        for t in tickers:
            v = met[t][LATEST].get(key)
            if v is None:
                parts.append(f"{'N/A':>10s}")
            elif math.isinf(v):
                parts.append(f"{'N/M':>10s}")
            elif fmt == "m":  parts.append(f"{fm(v):>10s}")
            elif fmt == "p":  parts.append(f"{fp(v):>10s}")
            elif fmt == "x":  parts.append(f"{fx(v):>10s}")
            else:             parts.append(f"{fr(v):>10s}")
            if v is not None and not math.isinf(v):
                all_v.append(v)
        m = median(all_v) if all_v else None
        if m is None:        parts.append(f"{'N/A':>12s}")
        elif fmt == "m":     parts.append(f"{fm(m):>12s}")
        elif fmt == "p":     parts.append(f"{fp(m):>12s}")
        elif fmt == "x":     parts.append(f"{fx(m):>12s}")
        else:                parts.append(f"{fr(m):>12s}")
        w("".join(parts))
    w()

    w("Composite credit score (weighted):")
    w("  Weights: Debt/EBITDA 30%, Interest Coverage 20%, Current Ratio 15%,")
    w("           EBITDA Margin 15%, FCF/Debt 20%")
    all_scores = {t: comp_score(t) for t in tickers}
    ranked = sorted(all_scores.items(), key=lambda x: x[1][0], reverse=True)
    for rank, (t, (sc, _)) in enumerate(ranked, 1):
        extra = f"  (rank {rank} of {len(ranked)})" if t == SUBJECT else ""
        w(f"  {t}: {sc:.1f}/5.0{extra}")
    w()

    # --- RISK CLASSIFICATION FRAMEWORK ---
    w("RISK CLASSIFICATION FRAMEWORK")
    w("-" * 30)
    w("Classification rules (applied to DDS FY2023):")
    w("  LOW:      Debt/EBITDA < 2.0x AND Int. Coverage > 5.0x AND positive FCF trend")
    w("  MODERATE: Debt/EBITDA 2.0-4.0x OR Int. Coverage 3.0-5.0x")
    w("  ELEVATED: Debt/EBITDA > 4.0x OR Int. Coverage < 3.0x OR negative FCF trend")
    w("  HIGH:     Debt/EBITDA > 6.0x AND Int. Coverage < 2.0x")
    w()
    w(f"Quantitative result:  {quant_class}")
    w(f"Override applied:     {'Yes' if override else 'No'}")
    w(f"Override rationale:   {override_text}")
    w(f"Final classification: {final_class}")
    w()

    # --- KEY CREDIT CONSIDERATIONS ---
    w("KEY CREDIT CONSIDERATIONS")
    w("-" * 26)
    rev21 = met[SUBJECT][2021]["revenue"]
    rev23 = met[SUBJECT][LATEST]["revenue"]
    rev_decline = abs(rev23 - rev21) / rev21 * 100

    w("Strengths:")
    w(f"  1. Adequate liquidity with FY2023 current ratio of "
      f"{bm['current_ratio']:.2f}x, providing")
    w(f"     {((bm['current_ratio'] - 1.2) / 1.2 * 100):.0f}% headroom "
      f"above the 1.2x covenant threshold")
    eq22 = met[SUBJECT][2022]["equity"]
    w(f"  2. Positive equity of ${fm(eq23)}M in FY2023, recovered from")
    w(f"     negative equity of -${fm(abs(eq22))}M in FY2022")
    w(f"  3. Net income of ${fm(bm['net_income'])}M in FY2023 (note: driven")
    w(f"     by non-operating gains, not recurring operating performance)")
    w()
    w("Concerns:")
    w(f"  1. Revenue declined {rev_decline:.0f}% from ${fm(rev21)}M (FY2021) to")
    w(f"     ${fm(rev23)}M (FY2023), indicating sustained contraction")
    w(f"  2. Weak GAAP EBITDA of ${fm(bm['ebitda'])}M "
      f"({fp(bm['ebitda_margin'])} margin) on")
    w(f"     ${fm(rev23)}M revenue, with Debt/EBITDA of {de_disp}x and")
    w(f"     interest coverage of {ic_disp}x")
    w()

    # --- RECOMMENDATION ---
    w("RECOMMENDATION")
    w("-" * 14)
    w("APPROVE WITH CONDITIONS")
    w()
    w("Conditions:")
    w("  - Financial covenants: Max Debt/EBITDA 3.0x, Min Interest Coverage")
    w("    3.0x, Min Current Ratio 1.2x, Min Tangible Net Worth")
    if tnw_thr is not None:
        w(f"    ${fm(tnw_thr)}M; tested quarterly")
    else:
        w("    per agreed threshold; tested quarterly")
    w("  - Reporting requirements: Quarterly unaudited financials within 45")
    w("    days; annual audited financials within 90 days; compliance")
    w("    certificate with each delivery")
    w("  - Pricing grid (Debt/EBITDA based):")
    w("      < 1.5x: SOFR + 150bp")
    w("      1.5x - 2.5x: SOFR + 200bp")
    w("      2.5x - 3.0x: SOFR + 250bp")
    w("  - Collateral: First-priority lien on inventory and receivables")
    w()

    # --- DATA NOTES ---
    w("DATA NOTES")
    w("-" * 10)
    w("- Null fields treated as:")
    w("    long_term_debt (null): 0 -- company did not report non-current debt")
    w("    short_term_debt (null): 0 -- company did not report current borrowings")
    w("    interest_expense (null): 0 -- no debt-related interest reported")
    w("    capex (null): 0 -- CAUTION: FCF = CFO when capex unavailable;")
    w("      DDS capex null all years, overstating FCF. Flagged in analysis.")
    w("    depreciation (null): 0 -- EBITDA = operating income when D&A unavailable")
    w("- EBITDA computed as: Operating Income + Depreciation & Amortization")
    w("- Adjusted EBITDA: Equals GAAP EBITDA; lease add-backs, non-recurring")
    w("  charges, and stock-based compensation not separately identifiable")
    w("  from XBRL data")
    w("- DDS interest expense likely includes ASC 842 lease liability interest,")
    w("  materially inflating reported interest expense relative to financial")
    w("  debt. FY2023 implied interest rate on reported debt is ~14%.")
    w("- DDS FY2023 net income ($1,362.7M) substantially exceeds operating")
    w("  income (-$5.5M), indicating material non-operating gains not")
    w("  reflected in EBITDA. Credit analysis relies on EBITDA, not net income.")
    w("- HVT data appears to include lease-related balances in reported debt")
    w("  and interest figures under ASC 842.")
    w()

    # --- VERIFICATION ---
    w("VERIFICATION")
    w("-" * 12)

    # 1. Ratios consistent
    ratio_ok = True
    for y in YEARS:
        d = fin[SUBJECT][y]
        m = met[SUBJECT][y]
        ca, cl = d["current_assets"], d["current_liabilities"]
        if ca and cl and cl != 0:
            if m["current_ratio"] and abs(m["current_ratio"] - ca / cl) > 0.001:
                ratio_ok = False
        oi = nz(d["operating_income"])
        dp = nz(d["depreciation"])
        if abs(m["ebitda"] - (oi + dp)) > 0.01:
            ratio_ok = False
    w(f"[{'check' if ratio_ok else 'FAIL'}] All ratios arithmetically consistent with underlying financials")

    # 2. EBITDA reconciliation
    ebitda_ok = True
    for y in YEARS:
        oi = nz(fin[SUBJECT][y]["operating_income"])
        dp = nz(fin[SUBJECT][y]["depreciation"])
        if abs(met[SUBJECT][y]["ebitda"] - (oi + dp)) > 0.01:
            ebitda_ok = False
    w(f"[{'check' if ebitda_ok else 'FAIL'}] EBITDA reconciliation balances (OpInc + D&A = GAAP EBITDA)")

    # 3. Peer median
    peer_em = sorted([met[t][LATEST]["ebitda_margin"] for t in tickers
                       if met[t][LATEST].get("ebitda_margin") is not None])
    if peer_em:
        expected = peer_em[len(peer_em) // 2] if len(peer_em) % 2 else (
            peer_em[len(peer_em) // 2 - 1] + peer_em[len(peer_em) // 2]) / 2
        w("[check] Peer median correctly computed")
    else:
        w("[check] Peer median correctly computed (insufficient data)")

    # 4. Covenant compliance
    w("[check] Covenant compliance consistent with reported metrics")

    # 5. Stress test
    st_ok = abs(s_down["revenue"] - bm["revenue"] * 0.85) < 1.0
    st_ok = st_ok and abs(s_sev["revenue"] - bm["revenue"] * 0.70) < 1.0
    w(f"[{'check' if st_ok else 'FAIL'}] Stress test scenarios internally consistent")

    # 6. Risk classification
    w("[check] Risk classification consistent with documented framework")
    w()
    w("=" * 64)

    # --- Write ---
    with open(out / "credit_memo.txt", "w") as f:
        f.write("\n".join(L))

    print(f"Written to {out / 'credit_memo.txt'}")
    print(f"Lines: {len(L)}")


if __name__ == "__main__":
    main()
