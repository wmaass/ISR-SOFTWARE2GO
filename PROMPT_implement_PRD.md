# Implementation Prompt for PRD_central_thesis.md v2.0

Use this prompt in a fresh Claude Code session to implement the PRD changes.

---

## Context

You are working on an academic paper (`software2go.tex`) for Information Systems Research (ISR) that proposes the "Software-to-Intent" (STI) paradigm — software synthesized on demand from human intent, used, and discarded. The paper has a Monte Carlo simulation (`disposition_simulation.py`) that generates PDF figures included in the LaTeX paper.

The paper's central economic thesis — that declining AI synthesis costs make durable software economically irrational — is currently treated as an unquantified assumption rather than a demonstrated trajectory. The PRD at `PRD_central_thesis.md` specifies how to fix this.

## Your Task

Implement `PRD_central_thesis.md` in the following order. Read the full PRD first, then execute each phase. After each phase, recompile the PDF (`pdflatex` + `bibtex` if needed) and verify the output compiles cleanly.

## Phase 1: Token-Based Cost Model and Empirical Trajectory (PRD 3.1 + 3.5)

### 1a. Add token pricing data and domain profiles to `disposition_simulation.py`

Add these data structures to the simulation file:

```python
# Historical token pricing for frontier-capability models ($/1M tokens)
TOKEN_PRICING_HISTORY = [
    {"year": 2023.25, "model": "GPT-4",        "input": 30.0, "output": 60.0},
    {"year": 2023.83, "model": "GPT-4 Turbo",   "input": 10.0, "output": 30.0},
    {"year": 2024.42, "model": "GPT-4o",         "input": 5.0,  "output": 15.0},
    {"year": 2025.0,  "model": "Claude 3.5",     "input": 3.0,  "output": 15.0},
    {"year": 2025.25, "model": "GPT-4.1",        "input": 2.0,  "output": 8.0},
    {"year": 2025.5,  "model": "Claude Sonnet 4", "input": 3.0, "output": 15.0},
    {"year": 2026.0,  "model": "Gemini 2.5 Pro",  "input": 1.25, "output": 10.0},
]

# Domain synthesis profiles (token counts estimated from typical code sizes)
# Conversion: ~1 LOC ≈ 15-20 output tokens (code + comments + structure)
DOMAIN_TOKEN_PROFILES = {
    "Enterprise Financial": {
        "loc_range": (5000, 15000),
        "output_tokens": 200_000,     # ~10K LOC × 20 tokens/LOC
        "input_tokens": 400_000,      # PRD + IFRS rules + schemas + data catalogs
        "attempts": 4,                # complex: multiple inner-cycle iterations
        "success_rate_2025": 0.30,    # current AI capability for complex multi-source systems
        "success_rate_annual_improvement": 0.15,  # +15pp per year
        "synthesis_frequency": 4,     # quarterly
    },
    "Scientific Computing": {
        "loc_range": (500, 2000),
        "output_tokens": 25_000,
        "input_tokens": 75_000,
        "attempts": 2,
        "success_rate_2025": 0.60,
        "success_rate_annual_improvement": 0.10,
        "synthesis_frequency": 12,    # monthly experiments
    },
    "Business Analytics": {
        "loc_range": (300, 1000),
        "output_tokens": 12_000,
        "input_tokens": 50_000,
        "attempts": 2,
        "success_rate_2025": 0.70,
        "success_rate_annual_improvement": 0.08,
        "synthesis_frequency": 24,    # bi-weekly ad-hoc analyses
    },
    "Personal Productivity": {
        "loc_range": (100, 500),
        "output_tokens": 5_000,
        "input_tokens": 20_000,
        "attempts": 1,
        "success_rate_2025": 0.90,
        "success_rate_annual_improvement": 0.03,
        "synthesis_frequency": 52,    # weekly
    },
}

# Developer hourly rates (loaded cost, $/hr) — stable, growing ~3-4%/year
DEVELOPER_RATES = {
    "Enterprise Financial": 175,   # IFRS specialist + senior developer
    "Scientific Computing":  100,   # bioinformatician
    "Business Analytics":    125,   # data scientist
    "Personal Productivity":  75,   # junior developer
}

# Make vs. Buy annual costs ($)
MAKE_ANNUAL_COST = {
    "Enterprise Financial": 3_500_000,   # team of 10-15 specialists
    "Scientific Computing":   225_000,   # 1-2 bioinformaticians
    "Business Analytics":     350_000,   # 2-3 data scientists
    "Personal Productivity":   25_000,   # part-time or manual
}

BUY_ANNUAL_COST = {
    "Enterprise Financial": 1_200_000,   # SAP/Oracle license + maintenance + consulting
    "Scientific Computing":    35_000,   # commercial pipeline licenses
    "Business Analytics":     125_000,   # analytics platform + data tools
    "Personal Productivity":      300,   # productivity app subscriptions
}
```

### 1b. Create new simulation functions

Create these new figure-generating functions in `disposition_simulation.py`:

1. **`figure_token_cost_trajectory()`** → `fig_token_trajectory.pdf`
   - Plot historical token pricing data points (from TOKEN_PRICING_HISTORY) on a log-scale y-axis
   - Fit an exponential decay to derive the empirical half-life
   - Project forward to 2030
   - Show both input and output token prices
   - Add annotation with computed half-life

2. **`figure_generation_vs_reuse()`** → `fig_gen_vs_reuse.pdf`
   - Four-panel figure (one per domain)
   - X-axis: year (2025-2032)
   - Y-axis: cost per use event ($)
   - Line 1 (declining): Generation cost = `(T_in × P_in(year) + T_out × P_out(year)) × attempts / success_rate(year)`
     - Token prices decline per fitted trajectory
     - Success rate improves annually (capped at 0.95)
   - Line 2 (flat/growing): Adaptation cost = `drift_probability × developer_hours × hourly_rate`
     - Developer rates grow 3.5%/year
     - Use domain-specific drift rate and adaptation hours
   - Mark the crossover year for each domain
   - Key insight: generation is in tokens (declining), adaptation is in dev-hours (stable)

3. **`figure_make_buy_generate()`** → `fig_make_buy_generate.pdf`
   - Four-panel figure (one per domain)
   - X-axis: year (2025-2035)
   - Y-axis: annual cost ($), log-scale
   - Three lines per panel:
     - Make (flat, growing ~3.5%/year with salaries)
     - Buy (flat, growing ~5%/year with vendor price increases)
     - Generate (declining: cost_per_synthesis(year) × frequency)
   - Mark crossover years (Generate < Buy, Generate < Make)
   - Shade the region where Generate is cheapest

### 1c. Add Section 2.6 to the paper

Add a new subsection "The Token Economics of Software Synthesis" to Section 2 of `software2go.tex`, BEFORE the Theoretical Gap subsection. This section should:

- Define the synthesis cost formula: `Cost = (T_input × P_input + T_output × P_output) × N_attempts / success_rate`
- Present the token pricing history table (LaTeX table with dates, models, prices)
- State the empirical half-life derived from the data
- Present estimated token profiles per domain (Table)
- Include Figure `fig_token_trajectory.pdf`
- State the key asymmetry: synthesis cost denominated in tokens (declining 50-70%/yr), adaptation cost in developer hours (growing 3-4%/yr)
- Add relevant references to `references.bib`

## Phase 2: Full Generation vs. Reuse + Make vs. Buy vs. Generate (PRD 3.3 + 3.2)

### 2a. Add Section 5.4 to the paper

Add "Token Economics: Full Generation vs. Reuse" as Section 5.4, after the Monte Carlo validation section. This section should:

- Present the two cost functions side by side:
  - Generation: token-denominated, declining
  - Adaptation: developer-hour-denominated, stable/growing
- Include Figure `fig_gen_vs_reuse.pdf`
- State the central insight: "The question of whether to generate or reuse is ultimately a question of whether AI tokens or developer hours are the dominant cost input. As token costs decline and developer costs do not, generation becomes dominant for every domain — the only variable is when."
- Connect to Design Principle 3 (Ephemeral by Default): now grounded in token economics rather than abstract assumption

### 2b. Expand Section 7.1 with Make vs. Buy vs. Generate

Replace or substantially expand the current subsections of Section 7.1 (From CapEx to OpEx, Collapse of Maintenance Industry, Value Migration) with:

- The Make vs. Buy vs. Generate framework
- Table with annual costs per domain across all three strategies
- Include Figure `fig_make_buy_generate.pdf`
- Identify crossover years for each domain × strategy pair
- Discuss implications: which software categories are already past the Generate threshold? Which will cross within 3 years? 5 years?

## Phase 3: Resolve the Paradox + Structural Integration (PRD 3.4 + 3.6)

### 3a. Resolve the "already past the crossover" paradox

Add a paragraph to Section 6.6 (after the crossover finding) explaining why organizations haven't adopted STI despite favorable economics:

1. **Technical capability gap**: success_rate for complex domains is currently ~30%, making effective cost 3.3× the raw token cost
2. **Institutional inertia**: sunk costs, vendor contracts, organizational structures
3. **Trust deficit**: three-cycle evaluation architecture not yet in production

Also add a corresponding paragraph in Section 9 (Discussion, Limitations subsection).

### 3b. Update framing throughout the paper

Make targeted edits to shift the framing from conditional to trajectory-based:

- **Abstract**: Add one sentence quantifying cost decline
- **Introduction (Section 1.2 or 1.3)**: Replace "synthesis is becoming cheap" with specific numbers
- **Design Principle 3**: Add grounding: "At 2025 token prices, generating a 1,000-LOC analytics pipeline costs approximately $X, compared to $Y/year in developer maintenance"
- **Conclusion**: Replace "when the cost of generating software approaches zero" with "At observed token cost decline rates of ~60% per year, the cost of generating software from a PRD will fall below annual maintenance cost for all four domains analyzed by 20XX"

### 3c. Update existing simulation figures

Update `figure_declining_synthesis()` to use token-denominated costs ($ per synthesis) instead of abstract normalized units, grounded in the TOKEN_PRICING_HISTORY data.

## Phase 4: Final Compilation and Verification

1. Run `python3 disposition_simulation.py` — all figures must generate without errors
2. Run `pdflatex` + `bibtex` + `pdflatex` + `pdflatex` — must compile cleanly
3. Verify all new figures appear in the PDF at correct locations
4. Verify all cross-references resolve
5. Check that the paper passes the two success criteria from the PRD:
   - **Test 1**: Abstract + conclusion state the thesis in terms of token costs and decline rates
   - **Test 2**: Section 7 enables a practitioner to estimate their own breakeven

## Important Constraints

- **Do NOT delete existing simulation functions or figures** — add new ones alongside them. The existing normalized-unit analysis remains valid as a theoretical framework; the token-based analysis grounds it empirically.
- **Keep the paper's DSR positioning** — the token economics are evidence motivating the design theory, not the contribution itself. The contribution remains the three-cycle architecture, design principles, and disposition calculus.
- **Use conservative estimates** — when in doubt about token counts or success rates, use the higher (more expensive) estimate. The argument is stronger if it holds under conservative assumptions.
- **All token pricing data must be citable** — use publicly documented pricing pages from OpenAI, Anthropic, and Google. Add appropriate references or footnotes.
- **The paper is already 70 pages** — be concise. The token economics section (2.6) should be ~2 pages. Section 5.4 should be ~2 pages. The expanded Section 7.1 should replace, not supplement, existing text where possible.
- **Do not change the mathematical notation** — keep $I$, $S$, $R$, $\mathrm{PRD}$, etc. as currently defined.
- **Read the current state of the paper before editing** — files may have been modified since this prompt was written.

## Files to Modify

| File | Changes |
|------|---------|
| `disposition_simulation.py` | Add data structures, 3 new figure functions, update `figure_declining_synthesis()` |
| `software2go.tex` | Add Section 2.6, add Section 5.4, expand Section 7.1, update Abstract/Intro/DP3/Conclusion, add paradox discussion |
| `references.bib` | Add references for token pricing sources, BLS salary data, SWE-bench |
