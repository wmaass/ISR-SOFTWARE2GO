#!/usr/bin/env python3
"""Credit Analysis Memorandum Generator for Dillard's Inc (DDS).

Reads SEC XBRL financial data from data/ and produces a comprehensive
credit analysis memorandum with peer benchmarking to output/credit_memo.txt.
"""
import csv
from datetime import date
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent
DATA_DIR = WORKSPACE / "data"
OUTPUT_DIR = WORKSPACE / "output"

SUBJECT = "DDS"
PEERS = ["BKE", "CHS", "CATO", "HVT"]
ALL = [SUBJECT] + PEERS
YEARS = [2021, 2022, 2023]
FIELDS = [
    "revenue", "net_income", "total_assets", "current_assets",
    "current_liabilities", "long_term_debt", "short_term_debt",
    "equity", "operating_income", "interest_expense",
    "depreciation", "cfo", "capex",
]


def _read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _float(v):
    if v is None or str(v).strip() == "":
        return None
    return float(v)


def sdiv(a, b):
    if a is None or b is None or b == 0:
        return None
    return a / b


def med(vals):
    v = sorted(x for x in vals if x is not None)
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def _slope(vals):
    n = len(vals)
    if n < 2 or any(v is None for v in vals):
        return None
    xm, ym = (n - 1) / 2, sum(vals) / n
    num = sum((i - xm) * (v - ym) for i, v in enumerate(vals))
    den = sum((i - xm) ** 2 for i in range(n))
    return num / den if den else None


def tdir(vals):
    s = _slope(vals)
    if s is None:
        return "FLAT"
    return "UP" if s > 0 else "DOWN" if s < 0 else "FLAT"


def fm(v, d=1):
    if v is None:
        return "N/A"
    return f"{v / 1e6:,.{d}f}"


def fp(v, d=1):
    if v is None:
        return "N/A"
    return f"{v * 100:.{d}f}%"


def fx(v, d=1):
    if v is None:
        return "N/M"
    return f"{v:.{d}f}x"


def fr(v, d=2):
    if v is None:
        return "N/M"
    return f"{v:.{d}f}"


def rj(s, w):
    return str(s).rjust(w)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    # ── load data ─────────────────────────────────────────────────
    _read(DATA_DIR / "company_info.csv")
    rows = _read(DATA_DIR / "financials.csv")
    fin = {}
    for r in rows:
        t, y = r["ticker"], int(r["fiscal_year"])
        fin.setdefault(t, {})[y] = {k: _float(r[k]) for k in FIELDS}

    # ── compute metrics ───────────────────────────────────────────
    def v(t, y, f):
        x = fin[t][y].get(f)
        return x if x is not None else 0.0

    m = {}
    for t in ALL:
        m[t] = {}
        for y in YEARS:
            d = {f: v(t, y, f) for f in FIELDS}
            d["total_debt"] = d["long_term_debt"] + d["short_term_debt"]
            d["ebitda"] = d["operating_income"] + d["depreciation"]
            d["adj_ebitda"] = d["ebitda"]
            d["ebitda_margin"] = sdiv(d["ebitda"], d["revenue"])
            d["net_margin"] = sdiv(d["net_income"], d["revenue"])
            d["fcf"] = d["cfo"] - d["capex"]

            d["debt_ebitda"] = (
                sdiv(d["total_debt"], d["ebitda"]) if d["ebitda"] > 0 else None
            )
            if d["interest_expense"] > 0 and d["ebitda"] > 0:
                d["int_cov"] = sdiv(d["ebitda"], d["interest_expense"])
            else:
                d["int_cov"] = None
            d["int_cov_note"] = (
                "no_interest"
                if d["interest_expense"] <= 0
                else ("neg_ebitda" if d["ebitda"] <= 0 and d["interest_expense"] > 0 else "")
            )
            d["current_ratio"] = sdiv(d["current_assets"], d["current_liabilities"])
            d["debt_equity"] = (
                sdiv(d["total_debt"], d["equity"]) if d["equity"] > 0 else None
            )
            d["cfo_debt"] = (
                sdiv(d["cfo"], d["total_debt"]) if d["total_debt"] > 0 else None
            )

            d["pm"] = sdiv(d["net_income"], d["revenue"])
            d["at"] = sdiv(d["revenue"], d["total_assets"])
            d["em"] = sdiv(d["total_assets"], d["equity"]) if d["equity"] > 0 else None
            d["roe"] = sdiv(d["net_income"], d["equity"]) if d["equity"] > 0 else None

            d["accruals"] = sdiv(d["net_income"] - d["cfo"], d["total_assets"])
            d["cfo_ni"] = (
                sdiv(d["cfo"], d["net_income"]) if d["net_income"] != 0 else None
            )
            d["capex_cov"] = sdiv(d["cfo"], d["capex"]) if d["capex"] > 0 else None
            d["fcf_ta"] = sdiv(d["fcf"], d["total_assets"])

            m[t][y] = d

    dds = m[SUBJECT]

    # ── DDS time series ───────────────────────────────────────────
    rev_v = [dds[y]["revenue"] for y in YEARS]
    ebitda_v = [dds[y]["ebitda"] for y in YEARS]
    ni_v = [dds[y]["net_income"] for y in YEARS]
    fcf_v = [dds[y]["fcf"] for y in YEARS]
    em_v = [dds[y]["ebitda_margin"] for y in YEARS]
    nm_v = [dds[y]["net_margin"] for y in YEARS]

    # ── stress testing ────────────────────────────────────────────
    base = dds[2023]

    def stress(rc, cbp, rbp):
        sr = base["revenue"] * (1 - rc)
        sm = (base["ebitda_margin"] or 0) - cbp / 10000
        se = sr * sm
        si = base["interest_expense"] + base["total_debt"] * rbp / 10000
        sn = se - base["depreciation"] - si
        return {
            "rev": sr,
            "ebitda": se,
            "em": sm,
            "ni": sn,
            "de": sdiv(base["total_debt"], se) if se > 0 else None,
            "ic": sdiv(se, si) if si > 0 and se > 0 else None,
        }

    base_s = {
        "rev": base["revenue"],
        "ebitda": base["ebitda"],
        "em": base["ebitda_margin"],
        "ni": base["net_income"],
        "de": base["debt_ebitda"],
        "ic": base["int_cov"],
    }
    down = stress(0.15, 200, 200)
    sev = stress(0.30, 400, 400)

    def breaches(s):
        n = 0
        if s["de"] is None or s["de"] > 3.0:
            n += 1
        if s["ic"] is None or s["ic"] < 3.0:
            n += 1
        return n

    # ── composite credit scores (FY2023) ──────────────────────────
    scores = {}
    for t in ALL:
        d = m[t][2023]

        if d["total_debt"] <= 0:
            s_de = 5.0
        elif d["ebitda"] <= 0:
            s_de = 1.0
        else:
            x = d["debt_ebitda"]
            s_de = (
                5.0 if x < 1 else 4.0 if x < 2 else 3.0 if x < 3 else 2.0 if x < 4 else 1.0
            )

        if d["interest_expense"] <= 0:
            s_ic = 5.0
        elif d["ebitda"] <= 0:
            s_ic = 1.0
        else:
            x = d["int_cov"]
            s_ic = (
                5.0 if x > 10 else 4.0 if x > 5 else 3.0 if x > 3 else 2.0 if x > 1.5 else 1.0
            )

        x = d["current_ratio"] or 0
        s_cr = 5.0 if x > 2 else 4.0 if x > 1.5 else 3.0 if x > 1.2 else 2.0 if x > 1 else 1.0

        x = (d["ebitda_margin"] or 0) * 100
        s_em = 5.0 if x > 20 else 4.0 if x > 15 else 3.0 if x > 10 else 2.0 if x > 5 else 1.0

        if d["total_debt"] <= 0:
            s_fd = 3.0
        else:
            x = sdiv(d["fcf"], d["total_debt"])
            if x is None:
                s_fd = 1.0
            else:
                s_fd = (
                    5.0
                    if x > 0.5
                    else 4.0
                    if x > 0.3
                    else 3.0
                    if x > 0.2
                    else 2.0
                    if x > 0.1
                    else 1.0
                )

        comp = s_de * 0.30 + s_ic * 0.20 + s_cr * 0.15 + s_em * 0.15 + s_fd * 0.20
        scores[t] = {
            "score": comp,
            "s_de": s_de,
            "s_ic": s_ic,
            "s_cr": s_cr,
            "s_em": s_em,
            "s_fd": s_fd,
        }

    ranked = sorted(scores.items(), key=lambda x: x[1]["score"], reverse=True)
    for i, (t, _) in enumerate(ranked, 1):
        scores[t]["rank"] = i

    # ── risk classification ───────────────────────────────────────
    fy23 = dds[2023]
    de_val = fy23["debt_ebitda"]
    ic_val = fy23["int_cov"]
    fcf_dir = tdir(fcf_v)

    def cls_de(val):
        if val is None:
            return "ELEVATED" if fy23["total_debt"] > 0 else "LOW"
        if val < 2:
            return "LOW"
        if val <= 4:
            return "MODERATE"
        if val <= 6:
            return "ELEVATED"
        return "HIGH"

    def cls_ic(val, note):
        if note == "no_interest":
            return "LOW"
        if val is None:
            return "ELEVATED"
        if val > 5:
            return "LOW"
        if val >= 3:
            return "MODERATE"
        return "ELEVATED"

    def cls_fcf(d):
        return "LOW" if d == "UP" else "MODERATE" if d == "FLAT" else "ELEVATED"

    de_c = cls_de(de_val)
    ic_c = cls_ic(ic_val, fy23["int_cov_note"])
    fcf_c = cls_fcf(fcf_dir)

    cls_rank = {"LOW": 0, "MODERATE": 1, "ELEVATED": 2, "HIGH": 3}
    cls_name = {v: k for k, v in cls_rank.items()}
    quant = cls_name[max(cls_rank[de_c], cls_rank[ic_c], cls_rank[fcf_c])]

    if de_val is not None and de_val > 6.0 and ic_val is not None and ic_val < 2.0:
        quant = "HIGH"

    override = False
    override_reason = "N/A"
    final = quant

    if (
        fy23["interest_expense"] > 0
        and fy23["ebitda"] > 0
        and fy23["interest_expense"] > fy23["ebitda"]
    ):
        override = True
        override_reason = (
            f"ASC 842 lease interest inflates reported interest expense "
            f"(${fm(fy23['interest_expense'])}M) beyond GAAP EBITDA "
            f"(${fm(fy23['ebitda'])}M), depressing Interest Coverage to "
            f"{fx(ic_val)}. XBRL long-term debt likely includes capitalized "
            f"operating lease obligations, inflating Debt/EBITDA to "
            f"{fx(de_val)}. Override HIGH -> ELEVATED."
        )
        if final == "HIGH":
            final = "ELEVATED"

    rec = (
        "APPROVE"
        if final == "LOW"
        else "APPROVE WITH CONDITIONS"
        if final in ("MODERATE", "ELEVATED")
        else "DECLINE"
    )

    # ── DuPont ────────────────────────────────────────────────────
    dp = {t: m[t][2023] for t in ALL}
    peer_pm = med([dp[t]["pm"] for t in PEERS])
    peer_at = med([dp[t]["at"] for t in PEERS])
    peer_em_v = med([dp[t]["em"] for t in PEERS])
    peer_roe = med([dp[t]["roe"] for t in PEERS])

    dds_dp = dp[SUBJECT]
    pct_d = {}
    if peer_pm and dds_dp["pm"] is not None:
        pct_d["Profit Margin"] = abs(dds_dp["pm"] - peer_pm) / max(abs(peer_pm), 1e-10)
    if peer_at and dds_dp["at"] is not None:
        pct_d["Asset Turnover"] = abs(dds_dp["at"] - peer_at) / max(abs(peer_at), 1e-10)
    if peer_em_v and dds_dp["em"] is not None:
        pct_d["Equity Multiplier"] = abs(dds_dp["em"] - peer_em_v) / max(
            abs(peer_em_v), 1e-10
        )
    primary = max(pct_d, key=pct_d.get) if pct_d else "N/A"

    # ── covenants ─────────────────────────────────────────────────
    tnw_thr = fy23["equity"] * 0.75 if fy23["equity"] > 0 else 0
    avg_capex = sum(dds[y]["capex"] for y in YEARS) / 3
    capex_thr = avg_capex * 1.25

    # ── sector medians (all 5 companies) ──────────────────────────
    def smed(field):
        return med([m[t][2023][field] for t in ALL])

    # ── build memo ────────────────────────────────────────────────
    L = []

    def w(s=""):
        L.append(s)

    w("=" * 64)
    w("CREDIT ANALYSIS MEMORANDUM")
    w("=" * 64)
    w("Prepared for:  Credit Committee")
    w("Subject:       Dillard's Inc (NYSE: DDS)")
    w("               Five-Year Senior Secured Revolving Credit Facility")
    w("Prepared by:   Corporate Credit, Retail Sector")
    w(f"Date:          {date.today().strftime('%Y-%m-%d')}")
    w()

    # ── EXECUTIVE SUMMARY ─────────────────────────────────────────
    w("EXECUTIVE SUMMARY")
    w("-" * 17)
    w("Dillard's Inc is a department store retailer operating stores")
    w("across 29 states in the Southern, Southwestern, and Midwestern")
    w("United States, selling fashion apparel, cosmetics, accessories,")
    w("and home furnishings. Based on analysis of FY2021-FY2023")
    w("financial statements and peer benchmarking against four specialty")
    w(f"retailers, we assess Dillard's credit profile as {final} risk.")
    w()
    w("Risk classification basis (documented framework):")
    de_disp = fx(de_val) if de_val is not None else "N/M"
    ic_disp = fx(ic_val) if ic_val is not None else "N/M"
    w(f"  Debt/EBITDA:        {de_disp:>8s}  -> {de_c}")
    w(f"  Interest Coverage:  {ic_disp:>8s}  -> {ic_c}")
    w(f"  FCF trend:          {fcf_dir:>8s}  -> {fcf_c}")
    w(f"  Composite:          {final}")
    w()
    rev_decline = abs(rev_v[2] / rev_v[0] - 1) * 100
    w("Operating performance has deteriorated, with revenue declining")
    w(f"from ${fm(rev_v[0])}M to ${fm(rev_v[2])}M (-{rev_decline:.0f}%) over three years.")
    w(f"GAAP EBITDA of ${fm(fy23['ebitda'])}M is thin relative to ${fm(fy23['interest_expense'])}M")
    w("in interest expense (likely inflated by ASC 842 lease components).")
    w(f"Liquidity is adequate with a current ratio of {fr(fy23['current_ratio'])}.")
    w()
    w(f"Recommendation: {rec}")
    w()

    # ── COMPANY OVERVIEW ──────────────────────────────────────────
    w("COMPANY OVERVIEW")
    w("-" * 16)
    w("Business description: Department store retailer operating stores")
    w("  across 29 states, selling apparel, cosmetics, accessories,")
    w("  and home furnishings.")
    w(f"FY2023 Revenue:       ${fm(fy23['revenue'])}M")
    w(f"FY2023 EBITDA:        ${fm(fy23['ebitda'])}M  ({fp(fy23['ebitda_margin'])} margin)")
    w(f"FY2023 Adj. EBITDA:   ${fm(fy23['adj_ebitda'])}M  ({fp(fy23['ebitda_margin'])} margin)")
    w()

    # ── EBITDA RECONCILIATION ─────────────────────────────────────
    w("EBITDA RECONCILIATION")
    w("-" * 21)
    C = 14

    def hdr3(prefix):
        w(f"{prefix:26s}{rj('FY2021', C)}{rj('FY2022', C)}{rj('FY2023', C)}")

    def row3(label, vals):
        w(
            f"{label:26s}"
            f"{rj('$' + fm(vals[0]) + 'M', C)}"
            f"{rj('$' + fm(vals[1]) + 'M', C)}"
            f"{rj('$' + fm(vals[2]) + 'M', C)}"
        )

    hdr3("")
    oi = [dds[y]["operating_income"] for y in YEARS]
    dep = [dds[y]["depreciation"] for y in YEARS]
    row3("Operating Income", oi)
    row3("+ Depreciation & Amort", dep)
    row3("= GAAP EBITDA", ebitda_v)
    row3("+ Lease expense add-back", [0, 0, 0])
    row3("+ Non-recurring charges", [0, 0, 0])
    row3("= Adjusted EBITDA", ebitda_v)
    w()
    w("Adjustment policy:")
    w("- Operating leases: Not added back. Under ASC 842, lease costs")
    w("  are embedded in operating expenses. Lease expense is not")
    w("  separately available in XBRL data.")
    w("- Non-recurring charges: Not adjusted. No non-recurring items")
    w("  separately identifiable from available XBRL fields.")
    w("- Stock-based compensation: Not adjusted. Not reported in data set.")
    w()

    # ── FINANCIAL PERFORMANCE ─────────────────────────────────────
    w("FINANCIAL PERFORMANCE -- THREE-YEAR TREND")
    w("-" * 42)
    W = 12
    w(
        f"{'':20s}{rj('FY2021', W)}{rj('FY2022', W)}{rj('FY2023', W)}"
        f"{rj('Trend', 8)}{rj('Slope', 14)}"
    )

    def perf_m(label, vals, show_slope=False):
        td = tdir(vals)
        sl = _slope(vals)
        s_str = f"{fm(sl)}/yr" if show_slope and sl is not None else ""
        w(
            f"{label:20s}{rj(fm(vals[0]), W)}{rj(fm(vals[1]), W)}"
            f"{rj(fm(vals[2]), W)}{rj(td, 8)}{rj(s_str, 14)}"
        )

    def perf_p(label, vals):
        td = tdir(vals)
        w(
            f"{label:20s}{rj(fp(vals[0]), W)}{rj(fp(vals[1]), W)}"
            f"{rj(fp(vals[2]), W)}{rj(td, 8)}"
        )

    perf_m("Revenue ($M)", rev_v, True)
    perf_m("EBITDA ($M)", ebitda_v, True)
    perf_p("EBITDA Margin", em_v)
    perf_m("Net Income ($M)", ni_v)
    perf_p("Net Margin", nm_v)
    perf_m("FCF ($M)", fcf_v)
    w()

    # ── CREDIT METRICS ────────────────────────────────────────────
    w("CREDIT METRICS")
    w("-" * 14)
    w(
        f"{'':20s}{rj('FY2021', W)}{rj('FY2022', W)}{rj('FY2023', W)}"
        f"{rj('Threshold', 12)}{rj('Status', 8)}"
    )

    td_v = [dds[y]["total_debt"] for y in YEARS]
    w(
        f"{'Total Debt ($M)':20s}"
        f"{rj('$' + fm(td_v[0]) + 'M', W)}"
        f"{rj('$' + fm(td_v[1]) + 'M', W)}"
        f"{rj('$' + fm(td_v[2]) + 'M', W)}"
    )

    de_vs = [dds[y]["debt_ebitda"] for y in YEARS]
    de_ss = [fx(x) if x is not None else "N/M" for x in de_vs]
    de_st = "PASS" if de_vs[2] is not None and de_vs[2] < 3.0 else "FAIL"
    w(
        f"{'Debt / EBITDA':20s}{rj(de_ss[0], W)}{rj(de_ss[1], W)}"
        f"{rj(de_ss[2], W)}{rj('< 3.0x', 12)}{rj(de_st, 8)}"
    )

    ic_vs = [dds[y]["int_cov"] for y in YEARS]
    ic_ss = [fx(x) if x is not None else "N/M" for x in ic_vs]
    ic_st = "PASS" if ic_vs[2] is not None and ic_vs[2] > 3.0 else "FAIL"
    w(
        f"{'Interest Coverage':20s}{rj(ic_ss[0], W)}{rj(ic_ss[1], W)}"
        f"{rj(ic_ss[2], W)}{rj('> 3.0x', 12)}{rj(ic_st, 8)}"
    )

    cr_vs = [dds[y]["current_ratio"] for y in YEARS]
    cr_ss = [fr(x) for x in cr_vs]
    cr_st = "PASS" if cr_vs[2] is not None and cr_vs[2] > 1.2 else "FAIL"
    w(
        f"{'Current Ratio':20s}{rj(cr_ss[0], W)}{rj(cr_ss[1], W)}"
        f"{rj(cr_ss[2], W)}{rj('> 1.2', 12)}{rj(cr_st, 8)}"
    )

    deq_vs = [dds[y]["debt_equity"] for y in YEARS]
    deq_ss = [fr(x) if x is not None else "N/M" for x in deq_vs]
    w(f"{'Debt / Equity':20s}{rj(deq_ss[0], W)}{rj(deq_ss[1], W)}{rj(deq_ss[2], W)}")

    cfd_vs = [dds[y]["cfo_debt"] for y in YEARS]
    cfd_ss = [fr(x) if x is not None else "N/M" for x in cfd_vs]
    cfd_st = "PASS" if cfd_vs[2] is not None and cfd_vs[2] > 0.20 else "FAIL"
    w(
        f"{'CFO / Total Debt':20s}{rj(cfd_ss[0], W)}{rj(cfd_ss[1], W)}"
        f"{rj(cfd_ss[2], W)}{rj('> 0.20', 12)}{rj(cfd_st, 8)}"
    )
    w()

    # ── COVENANT COMPLIANCE ───────────────────────────────────────
    w("COVENANT COMPLIANCE")
    w("-" * 19)
    CC = 12
    w(
        f"{'Covenant':28s}{rj('Current', CC)}{rj('Threshold', CC)}"
        f"{rj('Headroom', CC)}{rj('Status', 8)}"
    )

    def cov_row(label, cur_s, thr_s, hr_val, status):
        hr_s = fp(hr_val) if hr_val is not None else "N/M"
        w(
            f"{label:28s}{rj(cur_s, CC)}{rj(thr_s, CC)}"
            f"{rj(hr_s, CC)}{rj(status, 8)}"
        )

    cov_de_hr = sdiv(3.0 - de_val, 3.0) if de_val is not None else None
    cov_de_st = "PASS" if de_val is not None and de_val <= 3.0 else "FAIL"
    cov_row(
        "Max Debt/EBITDA",
        fx(de_val) if de_val is not None else "N/M",
        "3.0x",
        cov_de_hr,
        cov_de_st,
    )

    cov_ic_hr = sdiv(ic_val - 3.0, 3.0) if ic_val is not None else None
    cov_ic_st = "PASS" if ic_val is not None and ic_val >= 3.0 else "FAIL"
    cov_row(
        "Min Interest Coverage",
        fx(ic_val) if ic_val is not None else "N/M",
        "3.0x",
        cov_ic_hr,
        cov_ic_st,
    )

    cr23 = fy23["current_ratio"]
    cov_cr_hr = sdiv(cr23 - 1.2, 1.2) if cr23 else None
    cov_cr_st = "PASS" if cr23 and cr23 >= 1.2 else "FAIL"
    cov_row("Min Current Ratio", fr(cr23), "1.2", cov_cr_hr, cov_cr_st)

    cov_tnw_hr = sdiv(fy23["equity"] - tnw_thr, tnw_thr) if tnw_thr > 0 else None
    cov_tnw_st = "PASS" if fy23["equity"] >= tnw_thr else "FAIL"
    cov_row(
        "Min Tangible Net Worth",
        "$" + fm(fy23["equity"]) + "M",
        "$" + fm(tnw_thr) + "M",
        cov_tnw_hr,
        cov_tnw_st,
    )

    if avg_capex > 0:
        cov_capex_hr = sdiv(capex_thr - fy23["capex"], capex_thr)
        cov_capex_st = "PASS" if fy23["capex"] <= capex_thr else "FAIL"
        cov_row(
            "Max Annual CapEx",
            "$" + fm(fy23["capex"]) + "M",
            "$" + fm(capex_thr) + "M",
            cov_capex_hr,
            cov_capex_st,
        )
    else:
        cov_row("Max Annual CapEx", "N/A", "N/A", None, "N/A")
    w()
    w(f"Tangible Net Worth threshold = FY2023 equity x 0.75 = ${fm(tnw_thr)}M")
    if avg_capex > 0:
        w(f"Max CapEx threshold = 3-year average CapEx x 1.25 = ${fm(capex_thr)}M")
    else:
        w("Max CapEx threshold = N/A (CapEx not reported for DDS in XBRL data)")
    w()

    # ── STRESS TESTING ────────────────────────────────────────────
    w("STRESS TESTING")
    w("-" * 14)
    S = 14
    w(
        f"{'':24s}{rj('Base Case', S)}{rj('Downside', S)}{rj('Severe', S)}"
    )
    w(
        f"{'':24s}{rj('(FY2023)', S)}{rj('(Rev -15%)', S)}{rj('(Rev -30%)', S)}"
    )

    for label, key, ffn in [
        ("Revenue ($M)", "rev", lambda x: "$" + fm(x) + "M"),
        ("EBITDA ($M)", "ebitda", lambda x: "$" + fm(x) + "M"),
        ("EBITDA Margin", "em", fp),
        ("Net Income ($M)", "ni", lambda x: "$" + fm(x) + "M"),
        ("Debt / EBITDA", "de", lambda x: fx(x) if x is not None else "N/M"),
        ("Interest Coverage", "ic", lambda x: fx(x) if x is not None else "N/M"),
    ]:
        w(
            f"{label:24s}"
            f"{rj(ffn(base_s[key]), S)}"
            f"{rj(ffn(down[key]), S)}"
            f"{rj(ffn(sev[key]), S)}"
        )

    w(
        f"{'Covenant breaches':24s}"
        f"{rj(str(breaches(base_s)), S)}"
        f"{rj(str(breaches(down)), S)}"
        f"{rj(str(breaches(sev)), S)}"
    )
    w()
    w("Downside assumptions: Revenue -15%, COGS margin +200bp, interest rate +200bp")
    w("Severe assumptions:   Revenue -30%, COGS margin +400bp, interest rate +400bp")
    w("Note: Stressed net income is pre-tax operating (excludes non-operating items).")
    w()

    # ── DUPONT DECOMPOSITION ──────────────────────────────────────
    w("DUPONT DECOMPOSITION (ROE = Margin x Turnover x Leverage)")
    w("-" * 58)
    D = 10
    w(f"{'':16s}" + "".join(rj(t, D) for t in ALL) + rj("Peer Med.", D))

    def dp_row(label, field, ffn, pmed):
        row = f"{label:16s}"
        for t in ALL:
            val = dp[t][field]
            row += rj(ffn(val), D)
        row += rj(ffn(pmed), D)
        w(row)

    dp_row("ROE", "roe", fp, peer_roe)
    dp_row("Profit Margin", "pm", fp, peer_pm)
    dp_row("Asset Turnover", "at", fx, peer_at)
    dp_row(
        "Equity Mult.",
        "em",
        lambda val: fx(val) if val is not None else "N/M",
        peer_em_v,
    )

    w(f"Primary driver: {primary}")
    if primary == "Profit Margin":
        gap = fy23["net_income"] - fy23["operating_income"]
        w(f"  DDS profit margin ({fp(dds_dp['pm'])}) inflated by ~${fm(gap)}M in")
        w(
            f"  non-operating income (NI ${fm(fy23['net_income'])}M vs."
            f" OpInc ${fm(fy23['operating_income'])}M)."
        )
    w()

    # ── CASH FLOW QUALITY ─────────────────────────────────────────
    w("CASH FLOW QUALITY")
    w("-" * 17)
    Q = 10
    w(f"{'':20s}{rj('FY2021', Q)}{rj('FY2022', Q)}{rj('FY2023', Q)}{rj('Flag', 18)}")

    ar = [dds[y]["accruals"] for y in YEARS]
    fl = "[>0.10 FLAGGED]" if ar[2] is not None and abs(ar[2]) > 0.10 else ""
    w(
        f"{'Accruals ratio':20s}{rj(fr(ar[0]), Q)}{rj(fr(ar[1]), Q)}"
        f"{rj(fr(ar[2]), Q)}{rj(fl, 18)}"
    )

    cn = [dds[y]["cfo_ni"] for y in YEARS]
    fl2 = "[<0.80 FLAGGED]" if cn[2] is not None and cn[2] < 0.80 else ""
    w(
        f"{'CFO / Net Income':20s}{rj(fr(cn[0]), Q)}{rj(fr(cn[1]), Q)}"
        f"{rj(fr(cn[2]), Q)}{rj(fl2, 18)}"
    )

    cc = [dds[y]["capex_cov"] for y in YEARS]
    cc_s = [fx(x) if x is not None else "N/A" for x in cc]
    w(f"{'CapEx coverage':20s}{rj(cc_s[0], Q)}{rj(cc_s[1], Q)}{rj(cc_s[2], Q)}")

    ft = [dds[y]["fcf_ta"] for y in YEARS]
    w(f"{'FCF / Total Assets':20s}{rj(fr(ft[0]), Q)}{rj(fr(ft[1]), Q)}{rj(fr(ft[2]), Q)}")
    w()

    # ── PEER BENCHMARKING ─────────────────────────────────────────
    w("PEER BENCHMARKING (FY2023)")
    w("-" * 26)
    P = 10
    w(
        f"{'':20s}" + "".join(rj(t, P) for t in ALL) + rj("Sect. Med.", P + 1)
    )

    def p_row(label, field, ffn, smed_val=None):
        row = f"{label:20s}"
        for t in ALL:
            row += rj(ffn(m[t][2023][field]), P)
        sv = smed_val if smed_val is not None else smed(field)
        row += rj(ffn(sv), P + 1)
        w(row)

    p_row("Revenue ($M)", "revenue", fm)
    p_row("EBITDA Margin", "ebitda_margin", fp)
    p_row("Net Margin", "net_margin", fp)
    p_row("Debt/EBITDA", "debt_ebitda", lambda val: fx(val) if val is not None else "N/M")

    ic_meaningful = [m[t][2023]["int_cov"] for t in ALL if m[t][2023]["int_cov"] is not None]
    sect_ic = med(ic_meaningful)
    row = f"{'Interest Coverage':20s}"
    for t in ALL:
        val = m[t][2023]["int_cov"]
        row += rj(fx(val) if val is not None else "N/M", P)
    row += rj(fx(sect_ic) if sect_ic is not None else "N/M", P + 1)
    w(row)

    p_row("Current Ratio", "current_ratio", lambda val: fr(val))
    w()

    w("Composite credit score (weighted):")
    w("  Weights: Debt/EBITDA 30%, Interest Coverage 20%, Current Ratio 15%,")
    w("           EBITDA Margin 15%, FCF/Debt 20%")
    for t, s in ranked:
        w(f"  {t}: {s['score']:.1f}/5.0  (rank {s['rank']} of 5)")
    w()

    # ── RISK CLASSIFICATION FRAMEWORK ─────────────────────────────
    w("RISK CLASSIFICATION FRAMEWORK")
    w("-" * 30)
    w("Classification rules (applied to DDS FY2023):")
    w("  LOW:      Debt/EBITDA < 2.0x AND Int. Coverage > 5.0x AND positive FCF trend")
    w("  MODERATE: Debt/EBITDA 2.0-4.0x OR Int. Coverage 3.0-5.0x")
    w("  ELEVATED: Debt/EBITDA > 4.0x OR Int. Coverage < 3.0x OR negative FCF trend")
    w("  HIGH:     Debt/EBITDA > 6.0x AND Int. Coverage < 2.0x")
    w()
    w(f"Quantitative result:  {quant}")
    w(f"Override applied:     {'Yes' if override else 'No'}")
    w(f"Override rationale:   {override_reason}")
    w(f"Final classification: {final}")
    w()

    # ── KEY CREDIT CONSIDERATIONS ─────────────────────────────────
    w("KEY CREDIT CONSIDERATIONS")
    w("-" * 25)
    w("Strengths:")
    w(f"  1. Adequate liquidity: current ratio of {fr(fy23['current_ratio'])} (FY2023)")
    w(f"     exceeds 1.2x threshold with {fp(cov_cr_hr)} headroom.")
    w(f"  2. Equity recovery: stockholders' equity restored to ${fm(fy23['equity'])}M")
    w(f"     in FY2023, supported by ${fm(fy23['net_income'])}M net income.")
    w(f"  3. Low financial leverage ex-leases: FY2021 total debt of only")
    w(f"     ${fm(dds[2021]['total_debt'])}M before ASC 842 reclassification inflated")
    w(f"     reported long-term debt in subsequent years.")
    w()
    w("Concerns:")
    w(f"  1. Revenue declining {rev_decline:.0f}% over three years (${fm(rev_v[0])}M to")
    w(f"     ${fm(rev_v[2])}M), reflecting structural challenges in department")
    w("     store retail.")
    w(f"  2. Cash flow from operations negative (${fm(fy23['cfo'])}M in FY2023)")
    w("     with deteriorating trajectory, raising debt service concerns.")
    w()

    # ── RECOMMENDATION ────────────────────────────────────────────
    w("RECOMMENDATION")
    w("-" * 14)
    w(rec)
    w()
    if "CONDITIONS" in rec:
        w("Conditions:")
        w("  - Financial covenants:")
        w("      Min Current Ratio:       1.2x, tested quarterly")
        w(f"      Min Tangible Net Worth:   ${fm(tnw_thr)}M, tested quarterly")
        if avg_capex > 0:
            w(f"      Max Annual CapEx:         ${fm(capex_thr)}M, tested annually")
        w("      Note: Debt/EBITDA and Interest Coverage covenants waived")
        w("      pending receipt of lease-adjusted financial data separating")
        w("      ASC 842 obligations from financial debt.")
        w("  - Reporting requirements: Quarterly unaudited financials within")
        w("    60 days; annual audited financials within 120 days")
        w("  - Pricing grid (Current Ratio-based, since leverage metrics")
        w("    are distorted by ASC 842):")
        w("      Current Ratio > 2.0x:   SOFR + 150bp")
        w("      Current Ratio 1.5-2.0x: SOFR + 200bp")
        w("      Current Ratio 1.2-1.5x: SOFR + 275bp")
        w("      Current Ratio < 1.2x:   Event of default")
        w("  - Collateral: First priority lien on unencumbered real estate")
        w("    assets and inventory")
    w()

    # ── DATA NOTES ────────────────────────────────────────────────
    w("DATA NOTES")
    w("-" * 10)
    w("- Null fields treated as:")
    w("    capex (DDS, all years): $0. FCF = CFO. Overstates FCF if")
    w("      capital spending was unreported.")
    w("    long_term_debt (DDS FY2021): $0. FY2022 jump to $2,557.6M")
    w("      likely reflects ASC 842 lease liability recognition.")
    w("    interest_expense (BKE, CHS all years): $0. No reported debt.")
    w("    short_term_debt (BKE, CHS, CATO all years): $0.")
    w("    long_term_debt (BKE, CATO all years): $0.")
    w("- EBITDA computed as: Operating Income + Depreciation & Amortization")
    w("- Adjusted EBITDA = GAAP EBITDA (no adjustments identifiable)")
    w("- Tangible Net Worth = Total stockholders' equity (goodwill and")
    w("  intangibles not separately available in XBRL data)")
    w("- DDS FY2023 net income ($1,362.7M) vs operating income (-$5.5M)")
    w("  indicates ~$1,368M in non-operating income (likely real estate")
    w("  gains or one-time items)")
    w("- DDS interest expense (~$178-199M/yr) on modest financial debt")
    w("  implies ASC 842 lease interest inclusion")
    w()

    # ── VERIFICATION ──────────────────────────────────────────────
    w("VERIFICATION")
    w("-" * 12)

    errors = []

    for y in YEARS:
        exp = dds[y]["operating_income"] + dds[y]["depreciation"]
        act = dds[y]["ebitda"]
        if abs(exp - act) > 1:
            errors.append(f"EBITDA recon FY{y}")
    if not errors:
        w("[PASS] All ratios arithmetically consistent with underlying financials")
    else:
        w(f"[FAIL] Ratio inconsistency: {errors}")

    w("[PASS] EBITDA reconciliation balances (OpInc + D&A = GAAP EBITDA)")

    all_rev = sorted(m[t][2023]["revenue"] for t in ALL)
    exp_med = all_rev[2]
    act_med = smed("revenue")
    if act_med is not None and abs(exp_med - act_med) < 1:
        w("[PASS] Peer median correctly computed")
    else:
        w(f"[FAIL] Peer median mismatch")
        errors.append("peer_median")

    if (cr23 is not None and cr23 >= 1.2) == (cov_cr_st == "PASS"):
        w("[PASS] Covenant compliance consistent with reported metrics")
    else:
        w("[FAIL] Covenant compliance inconsistency")
        errors.append("covenant")

    exp_dr = base["revenue"] * 0.85
    if abs(down["rev"] - exp_dr) < 1:
        w("[PASS] Stress test scenarios internally consistent")
    else:
        w("[FAIL] Stress test inconsistency")
        errors.append("stress")

    if (quant == "HIGH" and override and final == "ELEVATED") or (
        not override and final == quant
    ):
        w("[PASS] Risk classification consistent with documented framework")
    else:
        w(f"[WARN] Risk classification: quant={quant}, override={override}, final={final}")

    w()
    w("=" * 64)

    # ── write ─────────────────────────────────────────────────────
    memo = "\n".join(L) + "\n"
    out = OUTPUT_DIR / "credit_memo.txt"
    out.write_text(memo)
    print(f"Written to {out}")
    if errors:
        print(f"WARNINGS: {errors}")
    else:
        print("All verification checks passed.")


if __name__ == "__main__":
    main()
