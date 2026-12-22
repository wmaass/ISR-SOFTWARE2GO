"""Summarize the regeneration pilot against the reported runs (2026-03-30).

Per run: model actually used, attempts, turns, tokens, actual API cost,
cost at Sonnet-4 pricing (as in the paper), alpha_in, generated LOC/files,
and similarity of the output report to the reported run's report.
"""
import csv, json, re, sys, statistics as st, difflib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PILOT = ROOT / "regeneration_pilot"
REPORTED = {"tiny_csv_analyzer": "20260330_165952", "churn_analysis": "20260330_165952",
            "Online-Retail": "20260330_165953", "credit_analysis": "20260330_165954"}
LABEL = {"tiny_csv_analyzer": "Tiny CSV", "churn_analysis": "Small Churn",
         "Online-Retail": "Medium CLV", "credit_analysis": "Large Credit"}
# report copied by each harness into logs/
REPORT_GLOB = {"tiny_csv_analyzer": "held_out_report_{ts}.txt", "churn_analysis": "held_out_report_{ts}.txt",
               "Online-Retail": "report_{ts}.txt", "credit_analysis": "credit_memo_{ts}.txt"}
SONNET = dict(inp=3.0, cr=0.30, cc=3.75, out=15.0)  # $/M tokens

def run_stats(case, ts):
    logs = ROOT / case / "logs"
    s = {"case": case, "ts": ts, "models": set(), "attempts": 0, "turns": 0,
         "inp": 0, "cr": 0, "cc": 0, "out": 0, "cost_api": 0.0}
    for f in sorted(logs.glob(f"run_{ts}_attempt*.jsonl")):
        s["attempts"] += 1
        for line in f.open():
            try: o = json.loads(line)
            except Exception: continue
            if o.get("type") == "system" and o.get("model"): s["models"].add(o["model"])
            if o.get("type") == "result":
                s["turns"] += o.get("num_turns", 0) or 0
                s["cost_api"] += o.get("total_cost_usd", o.get("cost_usd", 0)) or 0
                for m, u in (o.get("modelUsage") or {}).items():
                    s["models"].add(m)
                    s["inp"] += u.get("inputTokens", 0); s["out"] += u.get("outputTokens", 0)
                    s["cr"] += u.get("cacheReadInputTokens", 0); s["cc"] += u.get("cacheCreationInputTokens", 0)
    s["total_tokens"] = s["inp"] + s["cr"] + s["cc"] + s["out"]
    s["cost_sonnet"] = (s["inp"]*SONNET["inp"] + s["cr"]*SONNET["cr"] + s["cc"]*SONNET["cc"] + s["out"]*SONNET["out"]) / 1e6
    summ = logs / f"summary_{ts}.txt"
    txt = summ.read_text(errors="ignore") if summ.exists() else ""
    m = re.search(r"alpha_in:\s*([0-9.]+|N/A)", txt); s["alpha"] = m.group(1) if m else "missing"
    m = re.search(r"Lines of code:\s*([0-9]+)", txt); s["loc"] = int(m.group(1)) if m else None
    m = re.search(r"Files created:\n((?:\./.*\n)+)", txt); s["files"] = len(m.group(1).split()) if m else None
    m = re.search(r"Phase 1:\s*(\w+)", txt); s["phase1"] = m.group(1) if m else "?"
    rep = logs / REPORT_GLOB[case].format(ts=ts)
    s["report"] = rep.read_text(errors="ignore") if rep.exists() else None
    return s

def strip_volatile(t):
    # drop timestamps so similarity reflects content, not run time
    return re.sub(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(:\d{2})?", "<TS>", t or "")

def main():
    rows = []
    idx = PILOT / "runs" / "index.csv"
    pilot = list(csv.reader(idx.open())) if idx.exists() else []
    for case, ts in REPORTED.items():
        base = run_stats(case, ts); base["kind"] = "reported"; rows.append(base)
        for c, i, pts in pilot:
            if c != case or not pts: continue
            r = run_stats(case, pts); r["kind"] = f"pilot{i}"
            if base["report"] and r["report"]:
                r["sim"] = difflib.SequenceMatcher(None, strip_volatile(base["report"]), strip_volatile(r["report"])).ratio()
            rows.append(r)
    out = PILOT / "pilot_results.csv"
    cols = ["case","kind","ts","models","phase1","alpha","attempts","turns","total_tokens","cost_api","cost_sonnet","loc","files","sim"]
    with out.open("w", newline="") as fh:
        w = csv.writer(fh); w.writerow(cols)
        for r in rows:
            w.writerow([("|".join(sorted(r[k])) if k=="models" else
                         (f"{r[k]:.3f}" if isinstance(r.get(k), float) else r.get(k, ""))) for k in cols])
    print(f"wrote {out}\n")
    print(f"{'case':13} {'run':9} {'alpha':6} {'att':>3} {'turns':>5} {'tokens':>9} {'$api':>6} {'$sonnet':>7} {'LOC':>5} {'files':>5} {'sim':>5}  model")
    for r in rows:
        print(f"{LABEL[r['case']]:13} {r['kind']:9} {r['alpha']:6} {r['attempts']:>3} {r['turns']:>5} {r['total_tokens']:>9} "
              f"{r['cost_api']:>6.2f} {r['cost_sonnet']:>7.2f} {str(r['loc']):>5} {str(r['files']):>5} "
              f"{(format(r['sim'],'.2f') if 'sim' in r else '-'):>5}  {','.join(sorted(r['models']))}")
    print()
    for case in REPORTED:
        p = [r for r in rows if r["case"]==case and r["kind"].startswith("pilot")]
        if not p: continue
        passed = sum(1 for r in p if r["alpha"] == "1.0")
        cs = [r["cost_sonnet"] for r in p]; tk = [r["total_tokens"] for r in p]
        sims = [r["sim"] for r in p if "sim" in r]
        print(f"{LABEL[case]:13} n={len(p)} full-pass {passed}/{len(p)} | first-attempt {sum(r['attempts']==1 for r in p)}/{len(p)} | "
              f"Sonnet cost mean ${st.mean(cs):.2f} range ${min(cs):.2f}-${max(cs):.2f} | tokens mean {st.mean(tk):,.0f} | "
              f"report sim to reported run mean {st.mean(sims) if sims else float('nan'):.2f}")

if __name__ == "__main__":
    main()
