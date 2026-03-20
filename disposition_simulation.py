"""
Monte Carlo Simulation for the STI Disposition Calculus.

Generates three publication-quality figures:
  1. Sensitivity plot: archive probability vs. reuse probability (with 95% CI)
  2. Heatmap: disposition regions in (regeneration cost, reuse probability) space
  3. SW vs. PRD comparison: archive probability curves showing asymmetry

All figures are saved as PDF for direct LaTeX inclusion.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy import stats

# ── Global plot style (Times-compatible, publication quality) ─────────────
rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "text.usetex": False,
})

SEED = 42
N_MC = 10_000          # Monte Carlo draws per parameter point
T_HORIZON = 12.0       # planning horizon (months)

# ═════════════════════════════════════════════════════════════════════════
# TOKEN-BASED COST MODEL
# ═════════════════════════════════════════════════════════════════════════

# Historical token pricing for frontier-capability models ($/1M tokens)
# Sources: OpenAI pricing page, Anthropic pricing page, Google AI pricing page
TOKEN_PRICING_HISTORY = [
    {"year": 2023.25, "model": "GPT-4",          "input": 30.0,  "output": 60.0},
    {"year": 2023.83, "model": "GPT-4 Turbo",    "input": 10.0,  "output": 30.0},
    {"year": 2024.42, "model": "GPT-4o",          "input":  5.0,  "output": 15.0},
    {"year": 2025.0,  "model": "Claude 3.5",      "input":  3.0,  "output": 15.0},
    {"year": 2025.25, "model": "GPT-4.1",         "input":  2.0,  "output":  8.0},
    {"year": 2025.5,  "model": "Claude Sonnet 4",  "input":  3.0,  "output": 15.0},
    {"year": 2026.0,  "model": "Gemini 2.5 Pro",   "input":  1.25, "output": 10.0},
]

# Domain synthesis profiles (token counts estimated from typical code sizes)
# Conversion: ~1 LOC ≈ 15-20 output tokens (code + comments + structure)
DOMAIN_TOKEN_PROFILES = {
    "Enterprise Financial": {
        "loc_range": (5000, 15000),
        "output_tokens": 200_000,
        "input_tokens": 400_000,
        "attempts": 4,
        "success_rate_2025": 0.30,
        "success_rate_annual_improvement": 0.15,
        "synthesis_frequency": 4,      # quarterly
    },
    "Scientific Computing": {
        "loc_range": (500, 2000),
        "output_tokens": 25_000,
        "input_tokens": 75_000,
        "attempts": 2,
        "success_rate_2025": 0.60,
        "success_rate_annual_improvement": 0.10,
        "synthesis_frequency": 12,     # monthly
    },
    "Business Analytics": {
        "loc_range": (300, 1000),
        "output_tokens": 12_000,
        "input_tokens": 50_000,
        "attempts": 2,
        "success_rate_2025": 0.70,
        "success_rate_annual_improvement": 0.08,
        "synthesis_frequency": 24,     # bi-weekly
    },
    "Personal Productivity": {
        "loc_range": (100, 500),
        "output_tokens": 5_000,
        "input_tokens": 20_000,
        "attempts": 1,
        "success_rate_2025": 0.90,
        "success_rate_annual_improvement": 0.03,
        "synthesis_frequency": 52,     # weekly
    },
}

# Developer hourly rates (loaded cost, $/hr) — stable, growing ~3.5%/year
DEVELOPER_RATES = {
    "Enterprise Financial": 175,
    "Scientific Computing":  100,
    "Business Analytics":    125,
    "Personal Productivity":  75,
}
DEV_SALARY_GROWTH = 0.035  # 3.5% annual growth

# Adaptation effort in developer hours per adaptation event
ADAPTATION_HOURS = {
    "Enterprise Financial": 160,   # ~1 person-month (complex consolidation logic)
    "Scientific Computing":   40,   # ~1 person-week
    "Business Analytics":     60,   # ~1.5 person-weeks
    "Personal Productivity":   8,   # ~1 person-day
}

# Make vs. Buy annual costs ($)
MAKE_ANNUAL_COST = {
    "Enterprise Financial": 3_500_000,
    "Scientific Computing":   225_000,
    "Business Analytics":     350_000,
    "Personal Productivity":   25_000,
}

BUY_ANNUAL_COST = {
    "Enterprise Financial": 1_200_000,
    "Scientific Computing":    35_000,
    "Business Analytics":     125_000,
    "Personal Productivity":      300,
}
BUY_PRICE_GROWTH = 0.05  # 5% annual vendor price increase


def fit_token_price_decline():
    """Fit exponential decay to historical token pricing, return half-life and fit params."""
    years = np.array([d["year"] for d in TOKEN_PRICING_HISTORY])
    # Use geometric mean of input+output as representative price
    prices = np.array([np.sqrt(d["input"] * d["output"]) for d in TOKEN_PRICING_HISTORY])
    # Fit log(price) = a - b*year  →  price = exp(a) * exp(-b*year)
    t = years - years[0]
    log_prices = np.log(prices)
    slope, intercept, r_value, p_value, std_err = stats.linregress(t, log_prices)
    decay_rate = -slope  # positive value
    half_life = np.log(2) / decay_rate
    return decay_rate, half_life, intercept, years[0], r_value**2


def token_price_at_year(year, decay_rate, intercept, year_0):
    """Return (input_price, output_price) per 1M tokens at a given year."""
    # Use the fitted geometric mean, then split into input/output
    # Typical ratio: output ~3x input for frontier models
    t = year - year_0
    geo_mean = np.exp(intercept - decay_rate * t)
    input_price = geo_mean / np.sqrt(3.0)   # input ≈ geo_mean / sqrt(ratio)
    output_price = geo_mean * np.sqrt(3.0)  # output ≈ geo_mean * sqrt(ratio)
    return max(input_price, 0.01), max(output_price, 0.01)


def synthesis_cost_at_year(domain_name, year, decay_rate, intercept, year_0):
    """Compute $ cost of one synthesis event for a domain at a given year."""
    d = DOMAIN_TOKEN_PROFILES[domain_name]
    p_in, p_out = token_price_at_year(year, decay_rate, intercept, year_0)
    # Token cost (per 1M tokens → per token)
    token_cost = (d["input_tokens"] * p_in + d["output_tokens"] * p_out) / 1_000_000
    # Adjust for attempts and success rate
    years_from_2025 = year - 2025.0
    success_rate = min(d["success_rate_2025"] + d["success_rate_annual_improvement"] * years_from_2025, 0.95)
    effective_cost = token_cost * d["attempts"] / success_rate
    return effective_cost


def adaptation_cost_at_year(domain_name, year):
    """Compute $ cost of one adaptation event (developer hours) at a given year."""
    hours = ADAPTATION_HOURS[domain_name]
    rate = DEVELOPER_RATES[domain_name] * (1 + DEV_SALARY_GROWTH) ** (year - 2025.0)
    # Weight by drift probability (how likely adaptation is needed)
    d = DOMAINS[domain_name.replace(" ", "\n")]
    drift = d["drift"]
    t_reuse = 6.0  # months
    drift_prob = 1.0 - np.exp(-drift * t_reuse)
    return drift_prob * hours * rate


# ── Helpers ──────────────────────────────────────────────────────────────

def reuse_probability_curve(t, lam):
    """Exponential reuse-probability density: p(S,t) = lam * exp(-lam*t)."""
    return lam * np.exp(-lam * t)


def expected_archive_value(c_r, c_s, lam, v_t, T, rng, n=N_MC):
    """
    Monte Carlo estimate of net archive value:
        V = integral_0^T  p(S,t)*[c_r + v_t]  dt  -  integral_0^T c_s dt

    Parameters are drawn from log-normal distributions around their nominal
    values (CV ~20%) to model real-world uncertainty.
    """
    cv = 0.20  # coefficient of variation

    # Draw noisy parameters
    c_r_draws = rng.lognormal(np.log(c_r) - 0.5 * cv**2, cv, n)
    c_s_draws = rng.lognormal(np.log(c_s) - 0.5 * cv**2, cv, n)
    v_t_draws = rng.lognormal(np.log(v_t) - 0.5 * cv**2, cv, n)
    lam_draws = rng.lognormal(np.log(lam) - 0.5 * cv**2, cv, n)

    # Analytical integral of exponential reuse curve
    # ∫₀ᵀ λe^{-λt}(c_r+v_t)dt = (c_r+v_t)(1 - e^{-λT})
    benefit = (c_r_draws + v_t_draws) * (1.0 - np.exp(-lam_draws * T))
    cost = c_s_draws * T

    net_value = benefit - cost
    archive_decision = (net_value > 0).astype(float)
    return archive_decision, net_value


def bootstrap_ci(data, n_boot=2000, ci=0.95, rng=None):
    """Bootstrap confidence interval for the mean."""
    if rng is None:
        rng = np.random.default_rng(SEED)
    means = np.array([
        np.mean(rng.choice(data, size=len(data), replace=True))
        for _ in range(n_boot)
    ])
    alpha = (1 - ci) / 2
    return np.percentile(means, 100 * alpha), np.percentile(means, 100 * (1 - alpha))


# ═════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Sensitivity: Archive probability vs. reuse probability
# ═════════════════════════════════════════════════════════════════════════

def figure_sensitivity():
    rng = np.random.default_rng(SEED)

    # λ values map to mean reuse probabilities P(reuse in T) = 1 - e^{-λT}
    lam_vals = np.linspace(0.01, 0.60, 40)
    mean_reuse_prob = 1.0 - np.exp(-lam_vals * T_HORIZON)

    # Moderate drift and adaptation cost (realistic baseline)
    drift_rate = 0.15
    c_a_base = 12.0

    # Three cost regimes
    regimes = [
        {"label": "Low regen cost",    "c_r": 5.0,  "c_s": 0.5, "v_t": 1.0, "ls": "--"},
        {"label": "Medium regen cost", "c_r": 15.0, "c_s": 0.5, "v_t": 2.0, "ls": "-"},
        {"label": "High regen cost",   "c_r": 40.0, "c_s": 0.5, "v_t": 4.0, "ls": "-."},
    ]

    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    colors = ["#4878CF", "#6ACC65", "#D65F5F"]

    for reg, col in zip(regimes, colors):
        probs, lo, hi = [], [], []
        for lam in lam_vals:
            decisions, _ = expected_archive_value_with_drift(
                reg["c_r"], reg["c_s"], lam, reg["v_t"],
                c_a_base, drift_rate, T_HORIZON, rng
            )
            p = np.mean(decisions)
            ci_lo, ci_hi = bootstrap_ci(decisions, rng=rng)
            probs.append(p)
            lo.append(ci_lo)
            hi.append(ci_hi)

        probs, lo, hi = np.array(probs), np.array(lo), np.array(hi)
        ax.plot(mean_reuse_prob, probs, label=reg["label"],
                color=col, linewidth=1.5, linestyle=reg["ls"])
        ax.fill_between(mean_reuse_prob, lo, hi, color=col, alpha=0.12)

    ax.set_xlabel("Reuse probability within planning horizon")
    ax.set_ylabel("Archive probability")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1.05)
    ax.axhline(0.5, color="gray", linewidth=0.5, linestyle=":")
    ax.legend(loc="lower right", framealpha=0.9)
    ax.grid(True, alpha=0.2, linewidth=0.5)
    ax.set_title(f"With drift ($\\gamma = {drift_rate}$, $c_a = {c_a_base:.0f}$)",
                 fontsize=9, fontstyle="italic")

    fig.savefig("fig_disposition_sensitivity.pdf")
    plt.close(fig)
    print("  -> fig_disposition_sensitivity.pdf")


# ═════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Heatmap: Disposition regions
# ═════════════════════════════════════════════════════════════════════════

def figure_heatmap():
    rng = np.random.default_rng(SEED)

    n_grid = 35
    c_r_range = np.linspace(2.0, 50.0, n_grid)
    lam_range = np.linspace(0.01, 0.55, n_grid)

    c_s = 0.5
    v_t = 2.0
    drift_rate = 0.15
    c_a_base = 12.0

    archive_prob = np.zeros((n_grid, n_grid))

    for i, lam in enumerate(lam_range):
        for j, c_r in enumerate(c_r_range):
            decisions, _ = expected_archive_value_with_drift(
                c_r, c_s, lam, v_t, c_a_base, drift_rate, T_HORIZON, rng
            )
            archive_prob[i, j] = np.mean(decisions)

    # Convert λ axis to reuse probability
    reuse_prob_range = 1.0 - np.exp(-lam_range * T_HORIZON)

    fig, ax = plt.subplots(figsize=(5.0, 3.5))
    im = ax.contourf(
        c_r_range, reuse_prob_range, archive_prob,
        levels=np.linspace(0, 1, 11),
        cmap="RdYlGn"
    )
    # Add contour line at 0.5 (decision boundary)
    cs = ax.contour(
        c_r_range, reuse_prob_range, archive_prob,
        levels=[0.5], colors="black", linewidths=1.2, linestyles="--"
    )
    ax.clabel(cs, fmt="0.5", fontsize=7)

    cbar = fig.colorbar(im, ax=ax, shrink=0.9)
    cbar.set_label("Archive probability")

    ax.set_xlabel("Regeneration cost (from archived PRD)")
    ax.set_ylabel("Reuse probability within horizon")
    ax.set_title(f"Disposition regions with drift ($\\gamma = {drift_rate}$, $c_a = {c_a_base:.0f}$)",
                 fontsize=9, fontweight="bold")

    # Annotate regions
    ax.text(8, 0.15, "DISCARD", fontsize=9, fontweight="bold",
            color="white", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.3", fc="#D65F5F", ec="none", alpha=0.85))
    ax.text(42, 0.88, "ARCHIVE", fontsize=9, fontweight="bold",
            color="white", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.3", fc="#4DAF4A", ec="none", alpha=0.85))

    fig.savefig("fig_disposition_heatmap.pdf")
    plt.close(fig)
    print("  -> fig_disposition_heatmap.pdf")


# ═════════════════════════════════════════════════════════════════════════
# FIGURE 3 — SW vs. PRD disposition comparison
# ═════════════════════════════════════════════════════════════════════════

def figure_sw_vs_prd():
    rng = np.random.default_rng(SEED)

    lam_vals = np.linspace(0.01, 0.55, 40)
    mean_reuse_prob = 1.0 - np.exp(-lam_vals * T_HORIZON)

    # Software: higher storage, higher regen, moderate drift, substantial adaptation cost
    sw_params  = {"c_r": 15.0, "c_s": 1.0,  "v_t": 2.0, "c_a": 15.0, "drift": 0.20,
                  "label": "Software artifact"}
    # PRD: low storage, low regen, very low drift (domain-stable), cheap adaptation
    prd_params = {"c_r": 8.0,  "c_s": 0.05, "v_t": 1.5, "c_a": 2.0,  "drift": 0.03,
                  "label": "PRD artifact"}

    fig, ax = plt.subplots(figsize=(5.0, 3.2))

    for params, color, ls in [
        (sw_params,  "#D65F5F", "-"),
        (prd_params, "#4878CF", "-"),
    ]:
        probs, lo, hi = [], [], []
        for lam in lam_vals:
            decisions, _ = expected_archive_value_with_drift(
                params["c_r"], params["c_s"], lam, params["v_t"],
                params["c_a"], params["drift"], T_HORIZON, rng
            )
            p = np.mean(decisions)
            ci_lo, ci_hi = bootstrap_ci(decisions, rng=rng)
            probs.append(p)
            lo.append(ci_lo)
            hi.append(ci_hi)

        probs, lo, hi = np.array(probs), np.array(lo), np.array(hi)
        ax.plot(mean_reuse_prob, probs, label=params["label"],
                color=color, linewidth=1.8, linestyle=ls)
        ax.fill_between(mean_reuse_prob, lo, hi, color=color, alpha=0.12)

    # Annotate the asymmetry
    ax.annotate(
        "PRD: low drift, cheap adaptation\n→ archive almost always rational",
        xy=(0.15, 0.95), xytext=(0.42, 0.72),
        fontsize=7, ha="center",
        arrowprops=dict(arrowstyle="->", color="#4878CF", lw=1.0),
        color="#4878CF",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#4878CF", alpha=0.8)
    )
    ax.annotate(
        "SW: drift + adaptation cost\n→ archive rarely rational",
        xy=(0.82, 0.28), xytext=(0.55, 0.15),
        fontsize=7, ha="center",
        arrowprops=dict(arrowstyle="->", color="#D65F5F", lw=1.0),
        color="#D65F5F",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#D65F5F", alpha=0.8)
    )

    ax.set_xlabel("Reuse probability within planning horizon")
    ax.set_ylabel("Archive probability")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1.05)
    ax.axhline(0.5, color="gray", linewidth=0.5, linestyle=":")
    ax.legend(loc="center right", framealpha=0.9)
    ax.grid(True, alpha=0.2, linewidth=0.5)

    fig.savefig("fig_disposition_sw_vs_prd.pdf")
    plt.close(fig)
    print("  -> fig_disposition_sw_vs_prd.pdf")


# ═════════════════════════════════════════════════════════════════════════
# FIGURE 4 — Adaptation crossover: reuse+adapt vs. regenerate from scratch
# ═════════════════════════════════════════════════════════════════════════

def expected_archive_value_with_drift(c_r, c_s, lam, v_t, c_a_base, drift_rate, T, rng, n=N_MC):
    """
    Extended disposition model with adaptation cost.

    When reusing archived software at time t:
      - With prob (1 - d(t)): requirements unchanged, direct reuse saves c_r + v_t
      - With prob d(t): requirements changed, adaptation costs c_a(t)

    Drift rate d(t) = 1 - exp(-drift_rate * t)  (saturating toward 1)
    Adaptation cost c_a(t) = c_a_base * exp(drift_rate * t)  (exponential: compounding complexity)

    Net value of archiving:
      V = ∫₀ᵀ p(S,t) · [(1-d(t))·(c_r+v_t) - d(t)·c_a(t)] dt  -  ∫₀ᵀ c_s dt
    """
    cv = 0.20

    c_r_draws = rng.lognormal(np.log(c_r) - 0.5*cv**2, cv, n)
    c_s_draws = rng.lognormal(np.log(c_s) - 0.5*cv**2, cv, n)
    v_t_draws = rng.lognormal(np.log(v_t) - 0.5*cv**2, cv, n)
    lam_draws = rng.lognormal(np.log(lam) - 0.5*cv**2, cv, n)
    c_a_draws = rng.lognormal(np.log(c_a_base) - 0.5*cv**2, cv, n)
    dr_draws  = rng.lognormal(np.log(drift_rate) - 0.5*cv**2, cv, n)

    # Numerical integration over [0, T] with 200 steps
    n_steps = 200
    dt = T / n_steps
    t_vals = np.linspace(dt/2, T - dt/2, n_steps)  # midpoints

    benefit = np.zeros(n)
    for t in t_vals:
        p_t = lam_draws * np.exp(-lam_draws * t)           # reuse probability density
        d_t = 1.0 - np.exp(-dr_draws * t)                  # drift probability
        c_a_t = c_a_draws * np.exp(dr_draws * t)           # adaptation cost at time t
        # Net benefit at time t: saved regen cost when no drift, minus adaptation cost when drift
        step_value = p_t * ((1.0 - d_t) * (c_r_draws + v_t_draws) - d_t * c_a_t)
        benefit += step_value * dt

    cost = c_s_draws * T
    net_value = benefit - cost
    archive_decision = (net_value > 0).astype(float)
    return archive_decision, net_value


def figure_adaptation_crossover():
    """
    Shows archive probability vs. drift rate for different adaptation cost levels.
    Reveals the crossover where adaptation makes archiving irrational.
    Also compares against fresh regeneration from PRD (drift-immune).
    """
    rng = np.random.default_rng(SEED)

    # Fixed moderate reuse probability (λ=0.25 → ~95% chance of reuse in 12 months)
    lam = 0.25
    c_r = 15.0   # regeneration cost from PRD
    c_s = 0.5    # storage cost
    v_t = 2.0    # time-value premium

    drift_rates = np.linspace(0.02, 1.2, 45)

    # Three adaptation cost regimes
    regimes = [
        {"label": r"Low adapt. cost ($c_a = 5$)",    "c_a": 5.0,  "ls": "--",  "color": "#4878CF"},
        {"label": r"Medium adapt. cost ($c_a = 15$)", "c_a": 15.0, "ls": "-",   "color": "#6ACC65"},
        {"label": r"High adapt. cost ($c_a = 30$)",   "c_a": 30.0, "ls": "-.",  "color": "#D65F5F"},
    ]

    fig, ax = plt.subplots(figsize=(5.5, 3.5))

    for reg in regimes:
        probs, lo, hi = [], [], []
        for dr in drift_rates:
            decisions, _ = expected_archive_value_with_drift(
                c_r, c_s, lam, v_t, reg["c_a"], dr, T_HORIZON, rng
            )
            p = np.mean(decisions)
            ci_lo, ci_hi = bootstrap_ci(decisions, rng=rng)
            probs.append(p)
            lo.append(ci_lo)
            hi.append(ci_hi)

        probs, lo, hi = np.array(probs), np.array(lo), np.array(hi)
        ax.plot(drift_rates, probs, label=reg["label"],
                color=reg["color"], linewidth=1.5, linestyle=reg["ls"])
        ax.fill_between(drift_rates, lo, hi, color=reg["color"], alpha=0.12)

    # Reference line: regenerate-from-PRD strategy (always available, drift-immune)
    # Archive probability for "always regenerate" = 0 by definition (you discard SW)
    # So we show where archive drops below 0.5 as the crossover
    ax.axhline(0.5, color="gray", linewidth=0.5, linestyle=":")

    # Annotate the crossover zone
    ax.annotate(
        "Adaptation crossover:\narchiving becomes\nirrational",
        xy=(0.45, 0.48), xytext=(0.75, 0.65),
        fontsize=7.5, ha="center",
        arrowprops=dict(arrowstyle="->", color="black", lw=0.8),
        color="black",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.9)
    )

    # Annotate the regeneration-from-PRD alternative
    ax.fill_between([0.02, 1.2], [0, 0], [0.15, 0.15],
                    color="#2ca02c", alpha=0.06)
    ax.text(0.9, 0.07, "Regenerate from PRD\n(drift-immune)", fontsize=7,
            ha="center", va="center", color="#2ca02c", fontstyle="italic")

    ax.set_xlabel("Requirements drift rate")
    ax.set_ylabel("Archive probability")
    ax.set_xlim(0.02, 1.2)
    ax.set_ylim(-0.02, 1.05)
    ax.legend(loc="upper left", framealpha=0.95, fontsize=7.5)
    ax.grid(True, alpha=0.2, linewidth=0.5)

    fig.savefig("fig_adaptation_crossover.pdf")
    plt.close(fig)
    print("  -> fig_adaptation_crossover.pdf")


# ═════════════════════════════════════════════════════════════════════════
# FIGURE 5 — Reuse cost comparison: adapt archived SW vs. regenerate
# ═════════════════════════════════════════════════════════════════════════

def figure_cost_comparison():
    """
    Shows expected per-reuse cost for three strategies across drift rate:
      1. Regenerate from scratch (full pipeline, constant cost)
      2. Regenerate from archived PRD (cheaper, constant cost)
      3. Reuse archived software with adaptation (cost rises with drift)
    Reveals the sweet spot where adaptation becomes more expensive than regeneration.
    """
    rng = np.random.default_rng(SEED)

    drift_rates = np.linspace(0.02, 1.5, 60)
    cv = 0.20
    n = N_MC

    # Cost parameters
    c_scratch = 40.0     # cost of full pipeline from scratch (I → PRD → S)
    c_from_prd = 15.0    # cost of regeneration from archived PRD
    c_a_base = 12.0      # base adaptation cost for archived software
    t_reuse = 6.0        # assume reuse at t = 6 months (midpoint of horizon)

    fig, ax = plt.subplots(figsize=(5.5, 3.5))

    # Strategy 1: From scratch (constant)
    scratch_draws = rng.lognormal(np.log(c_scratch) - 0.5*cv**2, cv, n)
    scratch_mean = np.mean(scratch_draws)
    scratch_ci = bootstrap_ci(scratch_draws, rng=rng)
    ax.axhline(scratch_mean, color="#999999", linewidth=1.2, linestyle=":",
               label=f"From scratch ($c_r = {c_scratch:.0f}$)")
    ax.fill_between(drift_rates, scratch_ci[0], scratch_ci[1],
                    color="#999999", alpha=0.08)

    # Strategy 2: Regenerate from PRD (constant, cheaper)
    prd_draws = rng.lognormal(np.log(c_from_prd) - 0.5*cv**2, cv, n)
    prd_mean = np.mean(prd_draws)
    prd_ci = bootstrap_ci(prd_draws, rng=rng)
    ax.axhline(prd_mean, color="#4878CF", linewidth=1.5, linestyle="--",
               label=f"Regenerate from PRD ($c_r' = {c_from_prd:.0f}$)")
    ax.fill_between(drift_rates, prd_ci[0], prd_ci[1],
                    color="#4878CF", alpha=0.08)

    # Strategy 3: Adapt archived software (cost rises with drift)
    adapt_means, adapt_lo, adapt_hi = [], [], []
    for dr in drift_rates:
        dr_draws = rng.lognormal(np.log(dr) - 0.5*cv**2, cv, n)
        c_a_draws = rng.lognormal(np.log(c_a_base) - 0.5*cv**2, cv, n)
        d_t = 1.0 - np.exp(-dr_draws * t_reuse)
        # Expected cost: (1-d)*0 + d*c_a(t), where 0 = direct reuse (free)
        # But if adaptation is needed, the cost is c_a * (1 + dr*t)
        c_a_t = c_a_draws * np.exp(dr_draws * t_reuse)
        expected_cost = d_t * c_a_t  # only pay adaptation cost when drift has occurred
        m = np.mean(expected_cost)
        ci_lo, ci_hi = bootstrap_ci(expected_cost, rng=rng)
        adapt_means.append(m)
        adapt_lo.append(ci_lo)
        adapt_hi.append(ci_hi)

    adapt_means = np.array(adapt_means)
    adapt_lo = np.array(adapt_lo)
    adapt_hi = np.array(adapt_hi)

    ax.plot(drift_rates, adapt_means,
            color="#D65F5F", linewidth=1.8, linestyle="-",
            label=f"Adapt archived SW ($c_a = {c_a_base:.0f}$)")
    ax.fill_between(drift_rates, adapt_lo, adapt_hi,
                    color="#D65F5F", alpha=0.12)

    # Find and mark crossover with "regenerate from PRD"
    cross_idx = np.argmin(np.abs(adapt_means - prd_mean))
    cross_dr = drift_rates[cross_idx]
    ax.axvline(cross_dr, color="#D65F5F", linewidth=0.8, linestyle=":",
               alpha=0.6)
    ax.annotate(
        f"Crossover\n(drift = {cross_dr:.2f})",
        xy=(cross_dr, prd_mean), xytext=(cross_dr + 0.3, prd_mean + 8),
        fontsize=7.5, ha="center",
        arrowprops=dict(arrowstyle="->", color="#D65F5F", lw=1.0),
        color="#D65F5F",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#D65F5F", alpha=0.8)
    )

    # Shade the regions
    ax.fill_betweenx([0, max(c_scratch*1.1, max(adapt_means)*1.1)],
                     0.02, cross_dr,
                     color="#4DAF4A", alpha=0.04)
    ax.fill_betweenx([0, max(c_scratch*1.1, max(adapt_means)*1.1)],
                     cross_dr, 1.5,
                     color="#D65F5F", alpha=0.04)
    ax.text(cross_dr/2 + 0.01, 3, "Reuse\nfavored", fontsize=7,
            ha="center", color="#4DAF4A", fontstyle="italic")
    ax.text(cross_dr + (1.5-cross_dr)/2, 3, "Regeneration\nfavored", fontsize=7,
            ha="center", color="#D65F5F", fontstyle="italic")

    ax.set_xlabel("Requirements drift rate")
    ax.set_ylabel("Expected cost per reuse event")
    ax.set_xlim(0.02, 1.5)
    ax.set_ylim(0, c_scratch * 2.5)  # cap at 2.5x from-scratch (costs above are irrelevant)
    ax.legend(loc="upper left", framealpha=0.9, fontsize=7.5)
    ax.grid(True, alpha=0.2, linewidth=0.5)

    fig.savefig("fig_cost_comparison.pdf")
    plt.close(fig)
    print("  -> fig_cost_comparison.pdf")


# ═════════════════════════════════════════════════════════════════════════
# DOMAIN-SPECIFIC PROFILES
# ═════════════════════════════════════════════════════════════════════════

# Realistic cost parameters grounded in domain characteristics.
# Costs are in normalized units (1 unit ≈ cost of a simple script synthesis).
#
# Rationale for each domain:
#
# ENTERPRISE FINANCIAL REPORTING
#   - Regeneration cost HIGH: IFRS consolidation requires multi-source connectors
#     (subsidiary ledgers, ECB API, intercompany data lake), complex regulatory logic
#     (IAS 21, IFRS 10, IAS 36, IFRS 16), human feedback interfaces, XBRL tagging.
#   - Reuse probability HIGH: quarterly reporting cycle (λ=0.33 → ~98% in 12 months).
#   - Drift rate HIGH: IFRS standards update annually, new subsidiaries, changing
#     materiality thresholds, evolving data schemas across subsidiaries.
#   - Adaptation cost HIGH: understanding consolidation logic and regulatory mappings
#     in archived code is costly; changes cascade across intercompany elimination rules.
#
# SCIENTIFIC COMPUTING (RNA-seq)
#   - Regeneration cost MEDIUM: standard bioinformatics pipeline (DESeq2, normalization,
#     volcano plot), but requires correct statistical methodology.
#   - Reuse probability MEDIUM: similar experiments recur within a lab, but each dataset
#     has different parameters (λ=0.15 → ~83% in 12 months).
#   - Drift rate LOW: DESeq2 methodology is stable; bioinformatics tools evolve slowly.
#   - Adaptation cost MEDIUM: understanding statistical model assumptions and parameters
#     requires domain expertise, but pipelines are relatively modular.
#
# BUSINESS ANALYTICS (Churn analysis)
#   - Regeneration cost LOW-MEDIUM: standard ML pipeline (feature engineering,
#     classification model, visualization), well-understood patterns.
#   - Reuse probability LOW: ad-hoc analytical questions change each quarter;
#     the specific churn question rarely repeats exactly (λ=0.06 → ~51% in 12 months).
#   - Drift rate HIGH: business metrics, CRM schemas, benchmark sources, and
#     the specific question being asked all evolve rapidly.
#   - Adaptation cost MEDIUM: understanding feature engineering decisions and
#     model assumptions in archived code requires analyst time.
#
# PERSONAL PRODUCTIVITY (Meeting notes → status report)
#   - Regeneration cost LOW: simple NLP extraction, classification, formatting.
#   - Reuse probability HIGH if recurring (λ=0.50 → ~99.7% in 12 months for weekly).
#   - Drift rate LOW: personal document formats and workstream taxonomies are stable.
#   - Adaptation cost LOW: simple code, easy to understand and modify.

DOMAINS = {
    "Enterprise\nFinancial": {
        "c_r_scratch": 50.0,    # full pipeline from intent (complex regulatory system)
        "c_r_prd":     30.0,    # from PRD (still need multi-source connectors)
        "c_s":          1.5,    # storage (large codebase + data connectors)
        "v_t":          5.0,    # time value (quarterly deadline pressure)
        "c_a":         25.0,    # adaptation (understanding consolidation logic)
        "drift":        0.35,   # high (IFRS updates, new subsidiaries)
        "lam":          0.33,   # quarterly cycle
        "color":       "#D65F5F",
    },
    "Scientific\nComputing": {
        "c_r_scratch": 25.0,    # standard bioinformatics pipeline
        "c_r_prd":     12.0,    # from PRD
        "c_s":          0.5,    # moderate codebase
        "v_t":          2.0,    # moderate time pressure
        "c_a":         10.0,    # understanding statistical model choices
        "drift":        0.08,   # low (methods stable)
        "lam":          0.15,   # moderate recurrence
        "color":       "#4878CF",
    },
    "Business\nAnalytics": {
        "c_r_scratch": 18.0,    # standard ML pipeline
        "c_r_prd":      8.0,    # from PRD
        "c_s":          0.3,    # small codebase
        "v_t":          1.5,    # moderate time pressure
        "c_a":         10.0,    # understanding feature engineering
        "drift":        0.45,   # high (questions change, schemas evolve)
        "lam":          0.06,   # low recurrence (ad-hoc questions)
        "color":       "#6ACC65",
    },
    "Personal\nProductivity": {
        "c_r_scratch":  6.0,    # simple NLP + formatting
        "c_r_prd":      3.0,    # from PRD
        "c_s":          0.1,    # tiny codebase
        "v_t":          0.5,    # low time pressure
        "c_a":          2.0,    # simple code, easy to modify
        "drift":        0.05,   # very low (stable personal workflows)
        "lam":          0.50,   # high recurrence (weekly)
        "color":       "#FF9F43",
    },
}


def figure_domain_cost_comparison():
    """
    For each domain: expected cost of adapt-archived-SW vs. regenerate-from-PRD
    across drift rates, with vertical line marking the domain's actual drift rate.
    Four-panel figure.
    """
    rng = np.random.default_rng(SEED)
    cv = 0.20
    n = N_MC
    drift_rates = np.linspace(0.02, 0.8, 50)
    t_reuse = 6.0  # midpoint of horizon

    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.0), sharex=True, sharey=False)
    axes = axes.flatten()

    for ax, (name, d) in zip(axes, DOMAINS.items()):
        # Strategy 1: From scratch (constant)
        scratch_draws = rng.lognormal(np.log(d["c_r_scratch"]) - 0.5*cv**2, cv, n)
        scratch_mean = np.mean(scratch_draws)
        ax.axhline(scratch_mean, color="#999999", linewidth=1.0, linestyle=":",
                   label="From scratch")

        # Strategy 2: Regenerate from PRD (constant)
        prd_draws = rng.lognormal(np.log(d["c_r_prd"]) - 0.5*cv**2, cv, n)
        prd_mean = np.mean(prd_draws)
        ax.axhline(prd_mean, color="#4878CF", linewidth=1.2, linestyle="--",
                   label="From PRD")

        # Strategy 3: Adapt archived SW (grows with drift)
        adapt_means = []
        for dr in drift_rates:
            dr_draws = rng.lognormal(np.log(max(dr, 0.01)) - 0.5*cv**2, cv, n)
            c_a_draws = rng.lognormal(np.log(d["c_a"]) - 0.5*cv**2, cv, n)
            d_t = 1.0 - np.exp(-dr_draws * t_reuse)
            c_a_t = c_a_draws * np.exp(dr_draws * t_reuse)
            expected_cost = d_t * c_a_t
            adapt_means.append(np.mean(expected_cost))

        adapt_means = np.array(adapt_means)
        ax.plot(drift_rates, adapt_means, color=d["color"], linewidth=1.8,
                label="Adapt archived SW")

        # Mark this domain's actual drift rate
        ax.axvline(d["drift"], color=d["color"], linewidth=1.2, linestyle=":",
                   alpha=0.7)

        # Find adaptation cost at domain's drift rate
        idx = np.argmin(np.abs(drift_rates - d["drift"]))
        adapt_at_drift = adapt_means[idx]

        # Determine and annotate the rational strategy
        y_cap = scratch_mean * 1.8  # cap y-axis
        if adapt_at_drift < prd_mean:
            verdict = "Reuse viable"
            verdict_color = "#4DAF4A"
        else:
            verdict = "Regenerate"
            verdict_color = "#D65F5F"

        # Place annotation within chart bounds
        arrow_y = min(adapt_at_drift, prd_mean, y_cap * 0.6)
        text_y = min(scratch_mean * 0.75, y_cap * 0.7)
        ax.annotate(
            f"$\\gamma = {d['drift']:.2f}$\n{verdict}",
            xy=(d["drift"], arrow_y),
            xytext=(d["drift"] + 0.15, text_y),
            fontsize=7, ha="center",
            arrowprops=dict(arrowstyle="->", color=verdict_color, lw=0.8),
            color=verdict_color,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=verdict_color, alpha=0.85)
        )

        # Clip adaptation curve at y_cap for readability
        adapt_clipped = np.clip(adapt_means, 0, y_cap)
        # Redraw clipped version over original
        ax.plot(drift_rates, adapt_clipped, color=d["color"], linewidth=1.8)

        ax.set_title(name.replace("\n", " "), fontsize=9, fontweight="bold")
        ax.set_ylim(0, y_cap)
        ax.grid(True, alpha=0.15, linewidth=0.5)

    axes[2].set_xlabel("Requirements drift rate", fontsize=9)
    axes[3].set_xlabel("Requirements drift rate", fontsize=9)
    axes[0].set_ylabel("Expected cost\nper reuse event", fontsize=8)
    axes[2].set_ylabel("Expected cost\nper reuse event", fontsize=8)

    # Shared legend at bottom
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7.5,
               framealpha=0.9, bbox_to_anchor=(0.5, -0.02))

    fig.subplots_adjust(left=0.10, right=0.97, top=0.93, bottom=0.15, hspace=0.4, wspace=0.3)
    fig.savefig("fig_domain_cost_comparison.pdf")
    plt.close(fig)
    print("  -> fig_domain_cost_comparison.pdf")


def figure_domain_archive_probability():
    """
    Archive probability vs. reuse probability for all four domains on one plot,
    each with its domain-specific drift and adaptation cost.
    Vertical markers show each domain's actual reuse probability.
    """
    rng = np.random.default_rng(SEED)

    lam_vals = np.linspace(0.01, 0.60, 40)
    mean_reuse_prob = 1.0 - np.exp(-lam_vals * T_HORIZON)

    fig, ax = plt.subplots(figsize=(5.5, 3.5))

    for name, d in DOMAINS.items():
        probs = []
        for lam in lam_vals:
            decisions, _ = expected_archive_value_with_drift(
                d["c_r_prd"], d["c_s"], lam, d["v_t"],
                d["c_a"], d["drift"], T_HORIZON, rng
            )
            probs.append(np.mean(decisions))

        probs = np.array(probs)
        label = name.replace("\n", " ")
        ax.plot(mean_reuse_prob, probs, label=label,
                color=d["color"], linewidth=1.8)

        # Mark actual operating point
        actual_reuse = 1.0 - np.exp(-d["lam"] * T_HORIZON)
        idx = np.argmin(np.abs(mean_reuse_prob - actual_reuse))
        actual_archive = probs[idx]
        ax.plot(actual_reuse, actual_archive, 'o', color=d["color"],
                markersize=7, markeredgecolor="white", markeredgewidth=1.2,
                zorder=5)

    ax.axhline(0.5, color="gray", linewidth=0.5, linestyle=":")
    ax.set_xlabel("Reuse probability within planning horizon")
    ax.set_ylabel("Archive probability")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1.05)
    ax.legend(loc="upper left", framealpha=0.95, fontsize=7.5)
    ax.grid(True, alpha=0.2, linewidth=0.5)

    # Add annotation for the dots
    ax.text(0.97, 0.97, "● = domain operating point",
            transform=ax.transAxes, fontsize=7, ha="right", va="top",
            fontstyle="italic", color="gray")

    fig.savefig("fig_domain_archive_prob.pdf")
    plt.close(fig)
    print("  -> fig_domain_archive_prob.pdf")


# ═════════════════════════════════════════════════════════════════════════
# FIGURE — Declining synthesis cost: when does each domain flip?
# ═════════════════════════════════════════════════════════════════════════

def figure_declining_synthesis():
    """
    Models declining AI synthesis costs over time (2025-2035).
    For each domain, shows:
      - Adaptation cost at domain's drift rate (constant or growing)
      - Regeneration-from-PRD cost (declining with AI progress)
    The crossover year where regeneration becomes cheaper than adaptation
    is the year STI becomes the dominant strategy for that domain.

    AI cost decline modeled as exponential decay with half-life of ~3 years,
    consistent with observed compute cost trends and AI capability improvements.
    """
    rng = np.random.default_rng(SEED)
    cv = 0.20
    n = N_MC

    years = np.arange(2025, 2036)
    t_reuse = 6.0  # months into each year when reuse occurs

    # AI synthesis cost decline: exponential decay
    # Half-life ~3 years: by 2028 costs are 50% of 2025, by 2031 ~25%, by 2034 ~12.5%
    half_life = 3.0
    decay_rate = np.log(2) / half_life

    fig, ax = plt.subplots(figsize=(6.0, 4.0))

    crossover_years = {}

    for name, d in DOMAINS.items():
        label = name.replace("\n", " ")
        adapt_costs = []
        regen_costs = []

        for i, year in enumerate(years):
            t_from_start = year - 2025  # years since baseline

            # Regeneration cost declines with AI progress
            cost_multiplier = np.exp(-decay_rate * t_from_start)
            c_r_prd_now = d["c_r_prd"] * cost_multiplier
            regen_draws = rng.lognormal(
                np.log(max(c_r_prd_now, 0.1)) - 0.5*cv**2, cv, n
            )
            regen_costs.append(np.mean(regen_draws))

            # Adaptation cost at domain's drift rate (NOT declining — legacy code
            # understanding doesn't benefit from AI synthesis improvements)
            dr_draws = rng.lognormal(
                np.log(d["drift"]) - 0.5*cv**2, cv, n
            )
            c_a_draws = rng.lognormal(
                np.log(d["c_a"]) - 0.5*cv**2, cv, n
            )
            d_t = 1.0 - np.exp(-dr_draws * t_reuse)
            c_a_t = c_a_draws * np.exp(dr_draws * t_reuse)
            expected_adapt = np.mean(d_t * c_a_t)
            adapt_costs.append(expected_adapt)

        adapt_costs = np.array(adapt_costs)
        regen_costs = np.array(regen_costs)

        # Plot adaptation cost (constant-ish line for each domain)
        ax.plot(years, adapt_costs, color=d["color"], linewidth=1.8,
                linestyle="-", label=f"{label} (adapt)")
        # Plot declining regen cost
        ax.plot(years, regen_costs, color=d["color"], linewidth=1.2,
                linestyle="--", alpha=0.7)

        # Find crossover year (where regen drops below adapt)
        # If adapt is already below regen at 2025, mark as "already STI"
        if adapt_costs[0] > regen_costs[0]:
            # Regen is already cheaper — crossover was before 2025
            crossover_years[label] = "< 2025"
        else:
            # Find where regen drops below adapt
            crossed = np.where(regen_costs < adapt_costs)[0]
            if len(crossed) > 0:
                cy = years[crossed[0]]
                crossover_years[label] = str(cy)
                ax.plot(cy, regen_costs[crossed[0]], 'o', color=d["color"],
                        markersize=8, markeredgecolor="white", markeredgewidth=1.5,
                        zorder=5)
                ax.annotate(f"{cy}", xy=(cy, regen_costs[crossed[0]]),
                            xytext=(cy + 0.5, regen_costs[crossed[0]] + 1.5),
                            fontsize=7.5, color=d["color"], fontweight="bold")
            else:
                crossover_years[label] = "> 2035"

    # Add legend entries for line styles
    from matplotlib.lines import Line2D
    custom_lines = [
        Line2D([0], [0], color="gray", linewidth=1.5, linestyle="-"),
        Line2D([0], [0], color="gray", linewidth=1.2, linestyle="--", alpha=0.7),
    ]
    # Domain legend
    domain_lines = [Line2D([0], [0], color=d["color"], linewidth=1.8)
                    for d in DOMAINS.values()]
    domain_labels = [n.replace("\n", " ") for n in DOMAINS.keys()]

    leg1 = ax.legend(custom_lines, ["Adapt archived SW", "Regenerate from PRD"],
                     loc="upper right", fontsize=7.5, framealpha=0.95,
                     title="Strategy", title_fontsize=8)
    leg2 = ax.legend(domain_lines, domain_labels,
                     loc="center right", fontsize=7.5, framealpha=0.95,
                     title="Domain", title_fontsize=8)
    ax.add_artist(leg1)

    ax.set_xlabel("Year")
    ax.set_ylabel("Expected cost per reuse event")
    ax.set_xlim(2025, 2035)
    ax.set_ylim(0, max(d["c_r_prd"] for d in DOMAINS.values()) * 1.5)
    ax.grid(True, alpha=0.2, linewidth=0.5)
    ax.set_title("AI synthesis cost decline: when does regeneration\n"
                 "become cheaper than adaptation?",
                 fontsize=9, fontweight="bold")

    # Print crossover summary
    print("    Crossover years:", crossover_years)

    fig.savefig("fig_declining_synthesis.pdf")
    plt.close(fig)
    print("  -> fig_declining_synthesis.pdf")


# ═════════════════════════════════════════════════════════════════════════
# TOKEN-BASED FIGURES
# ═════════════════════════════════════════════════════════════════════════

def figure_token_cost_trajectory():
    """
    Historical token pricing on log-scale with fitted exponential decay
    and projection to 2030. Shows both input and output prices.
    """
    decay_rate, half_life, intercept, year_0, r_sq = fit_token_price_decline()

    years_hist = np.array([d["year"] for d in TOKEN_PRICING_HISTORY])
    input_hist = np.array([d["input"] for d in TOKEN_PRICING_HISTORY])
    output_hist = np.array([d["output"] for d in TOKEN_PRICING_HISTORY])

    # Projection
    years_proj = np.linspace(year_0, 2030, 100)
    input_proj = []
    output_proj = []
    for y in years_proj:
        p_in, p_out = token_price_at_year(y, decay_rate, intercept, year_0)
        input_proj.append(p_in)
        output_proj.append(p_out)

    fig, ax = plt.subplots(figsize=(5.5, 3.5))

    # Historical data points
    ax.scatter(years_hist, output_hist, color="#D65F5F", marker="o", s=40,
               zorder=5, label="Output price (observed)")
    ax.scatter(years_hist, input_hist, color="#4878CF", marker="s", s=40,
               zorder=5, label="Input price (observed)")

    # Fitted projections
    ax.plot(years_proj, output_proj, color="#D65F5F", linewidth=1.2,
            linestyle="--", alpha=0.7, label=f"Output (fit, $t_{{1/2}}$={half_life:.1f}yr)")
    ax.plot(years_proj, input_proj, color="#4878CF", linewidth=1.2,
            linestyle="--", alpha=0.7, label=f"Input (fit, $t_{{1/2}}$={half_life:.1f}yr)")

    # Vertical line at "now"
    ax.axvline(2026.0, color="gray", linewidth=0.5, linestyle=":", alpha=0.5)
    ax.text(2026.05, ax.get_ylim()[1] * 0.7, "2026", fontsize=7, color="gray")

    ax.set_yscale("log")
    ax.set_xlabel("Year")
    ax.set_ylabel("Price per 1M tokens (\\$)")
    ax.set_xlim(2023, 2030)
    ax.legend(loc="upper right", fontsize=7, framealpha=0.95)
    ax.grid(True, alpha=0.2, linewidth=0.5, which="both")

    # Annotation
    ax.text(0.03, 0.05,
            f"Half-life: {half_life:.1f} years\n$R^2$ = {r_sq:.3f}",
            transform=ax.transAxes, fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.9))

    fig.savefig("fig_token_trajectory.pdf")
    plt.close(fig)
    print(f"  -> fig_token_trajectory.pdf  (half-life={half_life:.2f}yr, R²={r_sq:.3f})")


def figure_generation_vs_reuse():
    """
    Four-panel: per-use cost of generation (tokens, declining) vs.
    adaptation (developer hours, stable/growing) for each domain.
    Shows the crossover year per domain.
    """
    decay_rate, half_life, intercept, year_0, _ = fit_token_price_decline()

    years = np.linspace(2025, 2032, 50)

    # Map DOMAIN_TOKEN_PROFILES keys to DOMAINS keys
    domain_map = {
        "Enterprise Financial": "Enterprise\nFinancial",
        "Scientific Computing": "Scientific\nComputing",
        "Business Analytics": "Business\nAnalytics",
        "Personal Productivity": "Personal\nProductivity",
    }

    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.0))
    axes = axes.flatten()

    for ax, (token_name, domains_key) in zip(axes, domain_map.items()):
        d = DOMAINS[domains_key]

        gen_costs = [synthesis_cost_at_year(token_name, y, decay_rate, intercept, year_0)
                     for y in years]
        adapt_costs = [adaptation_cost_at_year(token_name, y) for y in years]

        gen_costs = np.array(gen_costs)
        adapt_costs = np.array(adapt_costs)

        ax.plot(years, gen_costs, color="#4878CF", linewidth=1.8,
                label="Generate (tokens)")
        ax.plot(years, adapt_costs, color="#D65F5F", linewidth=1.8,
                label="Adapt (dev hours)")

        # Find crossover
        cross_mask = gen_costs < adapt_costs
        if cross_mask.any() and not cross_mask[0]:
            cross_idx = np.argmax(cross_mask)
            cross_year = years[cross_idx]
            ax.axvline(cross_year, color="gray", linewidth=0.8, linestyle=":", alpha=0.5)
            ax.annotate(f"{cross_year:.0f}",
                        xy=(cross_year, gen_costs[cross_idx]),
                        xytext=(cross_year + 0.8, gen_costs[cross_idx] * 1.5),
                        fontsize=7.5, fontweight="bold", color="#4DAF4A",
                        arrowprops=dict(arrowstyle="->", color="#4DAF4A", lw=0.8),
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#4DAF4A", alpha=0.85))
        elif cross_mask[0]:
            ax.text(0.5, 0.85, "Generate already\ncheaper", transform=ax.transAxes,
                    fontsize=7, ha="center", color="#4DAF4A", fontstyle="italic")

        ax.set_title(token_name, fontsize=9, fontweight="bold")
        ax.set_yscale("log")
        all_vals = np.concatenate([gen_costs[gen_costs > 0], adapt_costs[adapt_costs > 0]])
        ax.set_ylim(max(min(all_vals) * 0.3, 0.1), max(all_vals) * 3)
        ax.grid(True, alpha=0.15, linewidth=0.5, which="both")

        # Add ratio annotation
        ratio = adapt_costs[0] / max(gen_costs[0], 0.01)
        ax.text(0.97, 0.05, f"Ratio: {ratio:.0f}×",
                transform=ax.transAxes, fontsize=7, ha="right", va="bottom",
                color="gray", fontstyle="italic")

    axes[2].set_xlabel("Year", fontsize=9)
    axes[3].set_xlabel("Year", fontsize=9)
    axes[0].set_ylabel("Cost per use (\\$)", fontsize=8)
    axes[2].set_ylabel("Cost per use (\\$)", fontsize=8)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=7.5,
               framealpha=0.9, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.93, bottom=0.15,
                        hspace=0.4, wspace=0.3)

    fig.savefig("fig_gen_vs_reuse.pdf")
    plt.close(fig)
    print("  -> fig_gen_vs_reuse.pdf")


def figure_make_buy_generate():
    """
    Four-panel: annual cost of Make vs. Buy vs. Generate for each domain,
    2025-2035. Generate cost declines; Make and Buy grow.
    """
    decay_rate, half_life, intercept, year_0, _ = fit_token_price_decline()

    years = np.linspace(2025, 2035, 60)

    domain_map = {
        "Enterprise Financial": "Enterprise\nFinancial",
        "Scientific Computing": "Scientific\nComputing",
        "Business Analytics": "Business\nAnalytics",
        "Personal Productivity": "Personal\nProductivity",
    }

    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.5))
    axes = axes.flatten()

    for ax, (token_name, domains_key) in zip(axes, domain_map.items()):
        d_token = DOMAIN_TOKEN_PROFILES[token_name]

        # Make: grows with salaries
        make_base = MAKE_ANNUAL_COST[token_name]
        make_costs = [make_base * (1 + DEV_SALARY_GROWTH) ** (y - 2025) for y in years]

        # Buy: grows with vendor price increases
        buy_base = BUY_ANNUAL_COST[token_name]
        buy_costs = [buy_base * (1 + BUY_PRICE_GROWTH) ** (y - 2025) for y in years]

        # Generate: synthesis cost × frequency per year, declining
        gen_costs = [synthesis_cost_at_year(token_name, y, decay_rate, intercept, year_0)
                     * d_token["synthesis_frequency"] for y in years]

        make_costs = np.array(make_costs)
        buy_costs = np.array(buy_costs)
        gen_costs = np.array(gen_costs)

        ax.plot(years, make_costs, color="#D65F5F", linewidth=1.5,
                linestyle="-.", label="Make (dev team)")
        ax.plot(years, buy_costs, color="#FF9F43", linewidth=1.5,
                linestyle="--", label="Buy (license)")
        ax.plot(years, gen_costs, color="#4878CF", linewidth=1.8,
                linestyle="-", label="Generate (STI)")

        # Shade where Generate is cheapest
        gen_cheapest = (gen_costs < buy_costs) & (gen_costs < make_costs)
        if gen_cheapest.any():
            ax.fill_between(years, 0, ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 1,
                            where=gen_cheapest, alpha=0.06, color="#4878CF")

        # Find crossover with Buy
        cross_buy = np.where(gen_costs < buy_costs)[0]
        if len(cross_buy) > 0 and cross_buy[0] > 0:
            cy = years[cross_buy[0]]
            ax.annotate(f"Gen < Buy\n{cy:.0f}",
                        xy=(cy, buy_costs[cross_buy[0]]),
                        xytext=(cy + 1.5, buy_costs[cross_buy[0]] * 1.3),
                        fontsize=6.5, color="#4878CF",
                        arrowprops=dict(arrowstyle="->", color="#4878CF", lw=0.7),
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#4878CF", alpha=0.8))

        ax.set_title(token_name, fontsize=9, fontweight="bold")
        ax.set_yscale("log")
        all_vals = np.concatenate([make_costs, buy_costs, gen_costs[gen_costs > 0]])
        ax.set_ylim(max(min(all_vals) * 0.3, 1), max(all_vals) * 3)
        ax.grid(True, alpha=0.15, linewidth=0.5, which="both")

    axes[2].set_xlabel("Year", fontsize=9)
    axes[3].set_xlabel("Year", fontsize=9)
    axes[0].set_ylabel("Annual cost (\\$)", fontsize=8)
    axes[2].set_ylabel("Annual cost (\\$)", fontsize=8)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7.5,
               framealpha=0.9, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(left=0.12, right=0.97, top=0.93, bottom=0.15,
                        hspace=0.4, wspace=0.35)

    fig.savefig("fig_make_buy_generate.pdf")
    plt.close(fig)
    print("  -> fig_make_buy_generate.pdf")


# ═════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Running disposition calculus Monte Carlo simulation...")
    print(f"  N_MC = {N_MC:,}  |  T = {T_HORIZON} months  |  seed = {SEED}")
    print()
    figure_sensitivity()
    figure_heatmap()
    figure_sw_vs_prd()
    figure_adaptation_crossover()
    figure_cost_comparison()
    figure_domain_archive_probability()
    figure_domain_cost_comparison()
    figure_declining_synthesis()
    print()
    print("  --- Token-based figures ---")
    figure_token_cost_trajectory()
    figure_generation_vs_reuse()
    figure_make_buy_generate()
    print()
    print("Done. All figures saved as PDF.")
