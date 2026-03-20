---
title: "PRD: Strengthening the Central Economic Thesis in Software-to-Intent"
version: 2.0
date: 2026-03-19
status: Draft
change: "v2.0 — Added token-based cost model, Make-vs-Buy-vs-Generate framework, full-generation-vs-reuse analysis"
---

# Product Requirements Document
## Strengthening the Central Economic Thesis: "Declining Synthesis Costs Make Durable Software Economically Irrational"

### 1. Problem Statement

The paper's central thesis — that AI-driven synthesis costs are declining toward zero, making software licensing, maintenance, and reuse economically irrational — is **present but insufficiently grounded**. An audit reveals:

- The thesis is treated as a **conditional assumption** ("when synthesis is cheap") rather than a **demonstrated trajectory**
- No historical data on synthesis cost decline is provided
- **No token-based cost model**: AI synthesis is charged per token (input + output). The paper never quantifies how many tokens different software types require, what this costs at current pricing, or how this compares to licensing or developer costs
- The "already past the crossover" claim for Enterprise Financial and Business Analytics creates a **paradox**: if it's already rational to discard and regenerate, why hasn't the industry adopted STI?
- The licensing/vendor model disruption is stated in one sentence but never modeled as a **Make vs. Buy vs. Generate** decision
- **Full generation vs. reuse is not analyzed**: The paper argues for ephemeral software but never formally compares the cost of generating from scratch each time vs. reusing/adapting archived software using real cost units (tokens, dollars, developer-hours)
- The declining synthesis cost figure sits in Section 8 as an afterthought

The paper reads as "here is an architecture for ephemeral software, which would work IF synthesis becomes cheap" rather than "synthesis IS becoming cheap at measurable rates, and here is what the economics look like in tokens and dollars."

### 2. Objective

Transform the paper so that:
1. The **token-based economics** of AI synthesis are quantified and compared to traditional Make (develop in-house) and Buy (license) alternatives
2. The **full-generation vs. reuse** tradeoff is analyzed with real cost units, not abstract normalized values
3. The **declining cost trajectory** is established empirically with token pricing data
4. Every section traces back to this economic foundation

### 3. Requirements

#### 3.1 Token-Based Cost Model for Software Synthesis (NEW: Core Addition)

**What:** Establish a concrete cost model grounded in how AI coding tools actually charge: per token (input + output), with different rates for different model tiers.

**The model:**

```
Cost_synthesis = (T_input × P_input + T_output × P_output) × N_attempts × (1 / success_rate)
```

Where:
- `T_input` = input tokens per synthesis attempt (context: PRD + knowledge base + data schemas)
- `T_output` = output tokens per synthesis attempt (generated code + tests + configs)
- `P_input`, `P_output` = price per token (input/output, varies by model tier)
- `N_attempts` = number of synthesis attempts (including inner-cycle resynthesis)
- `success_rate` = fraction of attempts that pass the inner cycle evaluation

**Data points to collect/estimate for each domain:**

| Domain | Estimated Output Size | T_output (tokens) | T_input (context) | Attempts | Effective Cost (2025) | Effective Cost (2027) |
|--------|----------------------|-------------------|-------------------|----------|----------------------|----------------------|
| Enterprise Financial (IFRS consolidation) | ~5,000-15,000 LOC | ~100K-300K | ~200K-500K (IFRS rules, schemas, PRD) | 3-5 | $X | $Y |
| Scientific Computing (RNA-seq pipeline) | ~500-2,000 LOC | ~10K-40K | ~50K-100K (methods, schemas) | 2-3 | $X | $Y |
| Business Analytics (churn analysis) | ~300-1,000 LOC | ~5K-20K | ~30K-80K (CRM schema, features) | 2-3 | $X | $Y |
| Personal Productivity (doc processing) | ~100-500 LOC | ~2K-10K | ~10K-30K | 1-2 | $X | $Y |

**Token pricing data (empirical, citable):**

| Date | Model Class | Input $/1M tokens | Output $/1M tokens | Source |
|------|------------|-------------------|---------------------|--------|
| Mar 2023 | GPT-4 (8K) | $30.00 | $60.00 | OpenAI pricing page |
| Nov 2023 | GPT-4 Turbo | $10.00 | $30.00 | OpenAI pricing page |
| May 2024 | GPT-4o | $5.00 | $15.00 | OpenAI pricing page |
| Jan 2025 | Claude 3.5 Sonnet | $3.00 | $15.00 | Anthropic pricing page |
| Mar 2025 | GPT-4.1 | $2.00 | $8.00 | OpenAI pricing page |
| 2025 | Claude Sonnet 4 | $3.00 | $15.00 | Anthropic pricing page |
| 2025 | Claude Opus 4 | $15.00 | $75.00 | Anthropic pricing page |
| 2025 | Gemini 2.5 Pro | $1.25-$10.00 | $10.00-$30.00 | Google pricing page |

**Key metric to derive:** Cost decline rate in $/token for equivalent capability (not just cheaper models, but same-quality output at lower price). This gives the empirical half-life for the simulation.

**Where in paper:** New subsection in Section 2 (Theoretical Foundations): "2.6 The Token Economics of Software Synthesis"

**Acceptance criteria:**
- [ ] Token-based cost formula with all parameters defined
- [ ] Estimated token counts per domain (LOC → tokens conversion)
- [ ] Historical token pricing table with at least 5 data points (2023-2026)
- [ ] Derived cost-per-synthesis for each domain at 2025 prices
- [ ] Computed half-life of synthesis cost decline from empirical pricing data
- [ ] Figure: log-scale cost decline trajectory ($/synthesis by domain, 2023-2030)

#### 3.2 Make vs. Buy vs. Generate Analysis (NEW: Central Economic Comparison)

**What:** For each domain, compare three strategies using real cost units:

1. **Make** (traditional development): Developer team cost per year
   - Based on: team size × loaded salary × development time + annual maintenance (60-80% of dev cost)
   - Data: Bureau of Labor Statistics for developer salaries; Standish Group for project timelines

2. **Buy** (license enterprise software): Annual license + maintenance fees
   - Based on: license cost + 18-22% annual maintenance fee + implementation/customization
   - Data: Gartner for ERP/consolidation tool pricing; vendor published pricing where available

3. **Generate** (STI synthesis): Token cost per synthesis × synthesis frequency
   - Based on: token model from 3.1 × number of times per year the software is needed
   - For recurring tasks: annual_cost = cost_per_synthesis × frequency × (1 + overhead)

**The comparison produces three key outputs:**

1. **Current breakeven table**: At 2025 token prices, for which domains is Generate already cheaper than Make or Buy?
2. **Crossover timeline**: At what year does Generate become cheaper than Buy for each domain? (Using empirical cost decline rate)
3. **The reuse question answered**: Is it cheaper to regenerate fresh each time or to adapt archived software? This is the full-generation vs. reuse analysis, now grounded in token costs.

**Domain-specific Make vs. Buy vs. Generate estimates:**

| Domain | Make (annual) | Buy (annual) | Generate (annual, 2025) | Generate (annual, 2028) |
|--------|--------------|-------------|------------------------|------------------------|
| Enterprise Financial | $2-5M (team of 10-15, ongoing) | $500K-2M (SAP/Oracle license + maintenance + consulting) | $X (quarterly synthesis × 4) | $Y |
| Scientific Computing | $150-300K (1-2 bioinformaticians) | $20-50K (commercial pipeline licenses) | $X (per-experiment synthesis) | $Y |
| Business Analytics | $200-500K (2-3 data scientists) | $50-200K (Tableau/PowerBI + data platform) | $X (ad-hoc synthesis) | $Y |
| Personal Productivity | $0-50K (manual labor or simple tools) | $100-500/yr (productivity apps) | $X (per-task synthesis) | $Y |

**Where in paper:** New subsection in Section 7 (Economic Implications): "7.1.4 Make vs. Buy vs. Generate: A Token-Based Comparison"

**Acceptance criteria:**
- [ ] Three-way cost comparison table for all four domains
- [ ] Current (2025) and projected (2028, 2032) costs for Generate strategy
- [ ] Figure: three-strategy cost comparison over time (2025-2035) showing crossover points
- [ ] Identification of which domains have already crossed which thresholds
- [ ] Connection to disposition calculus: the Generate cost feeds directly into $c_r'(S|\mathrm{PRD})$

#### 3.3 Full Generation vs. Reuse Analysis (NEW: Answers the Core Question)

**What:** The paper argues for ephemeral software but never formally answers: **Is it actually cheaper to generate fresh each time than to reuse and adapt?** This analysis uses the token cost model to answer definitively.

**The comparison:**

**Strategy A — Full Generation (STI default):**
```
Cost_per_use = Cost_synthesis(PRD, current_context)
             = (T_input × P_input + T_output × P_output) × N_attempts / success_rate
```
- Cost is **constant per use** (no accumulated technical debt)
- Cost **declines over time** as token prices fall
- Always uses current PRD, current data schemas, current regulations
- No adaptation cost, no understanding cost, no legacy debt

**Strategy B — Reuse with Adaptation:**
```
Cost_per_use(t) = p_no_drift(t) × 0           # free reuse if nothing changed
               + p_drift(t) × Cost_adaptation(t)  # expensive if things changed
```
Where:
```
Cost_adaptation(t) = T_understand × P_developer    # read & understand archived code
                   + T_modify × P_developer         # make changes
                   + T_test × P_developer            # re-test
```
- `T_understand` = developer hours to understand existing codebase (grows with code size and staleness)
- `P_developer` = loaded developer cost per hour (~$75-200/hr depending on domain)
- Note: adaptation currently requires **human developers** because understanding legacy code intent is harder for AI than generating fresh code from a PRD

**The key asymmetry:** Full generation cost is denominated in **tokens** (cheap, declining). Adaptation cost is denominated in **developer hours** (expensive, stable or increasing). This asymmetry is WHY ephemeral software wins — it substitutes cheap AI tokens for expensive human hours.

**Critical insight for the paper:** The reuse vs. generate question is ultimately about whether **AI tokens** or **developer hours** are the dominant cost input. As long as adaptation requires human understanding of legacy code, and as long as token costs are declining while developer salaries are not, the full-generation strategy becomes dominant over time for every domain. The only question is when.

**Simulation implementation:**
- Add `cost_generation_tokens(domain, year)` function using token model
- Add `cost_adaptation_devhours(domain, drift_rate, t)` function using developer hour model
- Plot both on the same axes for each domain, showing the crossover

**Where in paper:** New subsection in Section 5 (Disposition Calculus): "5.4 Token Economics: Full Generation vs. Reuse"

**Acceptance criteria:**
- [ ] Both cost functions defined with explicit units ($/use)
- [ ] Token-denominated generation cost vs. developer-hour-denominated adaptation cost
- [ ] The asymmetry (tokens declining, dev-hours stable) explicitly identified as the economic engine
- [ ] Figure: per-use cost comparison for each domain over time
- [ ] Connection to DP3 (Ephemeral by Default): grounded in token economics, not abstract assumption

#### 3.4 Resolve the "Already Past the Crossover" Paradox

**What:** The simulation shows Enterprise Financial and Business Analytics are "already past the crossover." But organizations haven't adopted STI. This must be addressed.

**Resolution approach — three barriers beyond economic rationality:**

1. **Technical capability gap**: Current AI can generate scripts (Phase 1) but cannot yet reliably synthesize IFRS consolidation systems with multi-source data orchestration (Phase 2). The token cost is low enough, but the success_rate in the cost formula is too low for complex domains — driving effective cost back up.

2. **Institutional inertia**: Organizations have sunk costs in existing systems, multi-year vendor contracts, and organizational structures (IT departments, vendor relationships) built around durable software. Switching costs are not captured in the per-synthesis cost model.

3. **Trust and governance deficit**: The three-cycle evaluation architecture doesn't yet exist in production. Without verified alignment assurance, regulated industries cannot adopt STI regardless of cost advantage.

**The nuanced answer:** The crossover is real for the *marginal cost of the next synthesis*. But the *total cost of switching* includes dismantling existing infrastructure, renegotiating contracts, retraining staff, and building the evaluation architecture. STI adoption follows an S-curve, not a step function at the crossover point.

**Where in paper:** Section 6.6 (after crossover finding) + Section 9 (Discussion)

**Acceptance criteria:**
- [ ] Three barriers explicitly named and discussed
- [ ] Success_rate acknowledged as a function of AI capability maturity
- [ ] Connection to evolution phases: Phase 1 = high success_rate for simple tasks; Phase 2 = for complex tasks
- [ ] Switching cost acknowledged as distinct from marginal synthesis cost

#### 3.5 Establish the Cost Trajectory Empirically

**What:** Add empirical evidence that AI synthesis costs are declining and quantify the rate using token pricing data.

**Data to incorporate:**

1. **Token pricing history (2023-2026)**: See table in 3.1. Derive empirical half-life.
2. **SWE-bench trajectory**: Success rates 3% → 50%+ in 2 years, implying effective cost decline of ~15x (fewer attempts needed per successful synthesis)
3. **Compound effect**: Token price decline × success rate improvement = total effective cost decline. If tokens are 5x cheaper AND success rate is 5x higher, effective cost is 25x lower.
4. **Developer salary trajectory (flat)**: BLS data showing software developer median salary ~$130K (2023) → ~$140K (2025), growing at ~3-4%/year (inflation). Contrast with token cost declining 50-70%/year.

**Key derived metric:** The **token-to-developer-hour cost ratio** is declining at approximately 60-80% per year. This is the fundamental economic driver of STI.

**Where in paper:** Section 2.6 (new subsection in Theoretical Foundations)

**Acceptance criteria:**
- [ ] Token pricing table with 5+ data points
- [ ] SWE-bench or equivalent benchmark trajectory
- [ ] Computed compound cost decline rate
- [ ] Developer salary comparison (flat vs. declining tokens)
- [ ] Figure: token cost vs. developer hour cost, log-scale, 2023-2030

#### 3.6 Make Cost Decline the Spine of the Argument (Structural Changes)

**What:** Restructure the narrative arc so the token-based cost trajectory drives every section.

**Structural changes:**

| Section | Current State | Required Change |
|---------|--------------|-----------------|
| Abstract | "synthesized on demand" — no cost argument | Add: "At current AI synthesis costs of $X per enterprise application, declining at Y% annually, the economics..." |
| S1 Intro | "synthesis is becoming cheap" (unquantified) | Quantify: "AI synthesis costs have declined from $Z to $W per application in 2 years" |
| S2 Foundations | No cost trajectory | NEW 2.6: Token economics + cost trajectory with empirical data |
| S4 Design Theory | DP3 justified by "when regeneration is cheap" | Ground in token economics: "At current pricing, generating a 1,000-LOC pipeline costs ~$X in tokens vs. $Y in annual license fees" |
| S5 Disposition | Normalized abstract cost units | Connect to token costs: $c_r'$ = token cost of synthesis; $c_a$ = developer hours × hourly rate |
| S5.3 Monte Carlo | Static parameters | Add declining token cost as dynamic parameter |
| S5.4 (NEW) | Does not exist | Full Generation vs. Reuse in token economics |
| S6 Cross-Domain | Normalized costs | Map to actual $/synthesis per domain using token model |
| S7 Economics | One sentence on licensing | Full Make vs. Buy vs. Generate comparison (see 3.2) |
| S8 Evolution | Phases without cost thresholds | Map each phase to token cost level: "Phase 2 becomes viable when synthesis cost drops below $X" |
| S9 Discussion | "when cost approaches zero" | "At observed decline rates, synthesis cost will reach $X by 20YY, at which point..." |
| S10 Conclusion | Conditional framing | "The token-to-developer-hour cost ratio is declining at ~70%/year. The transition from durable to ephemeral software is not a question of whether, but when." |

**Acceptance criteria:**
- [ ] Token costs referenced in abstract, introduction, and conclusion
- [ ] Every cost parameter in the simulation mapped to token cost or developer hour cost
- [ ] Framing shifts from conditional to trajectory-based throughout
- [ ] The conclusion states the thesis in terms of measurable economic quantities

#### 3.7 Update the Simulation Software

**What:** Changes to `disposition_simulation.py` to support token-based analyses.

**New functions/figures:**

| Function | Figure | Description |
|----------|--------|-------------|
| `figure_token_cost_trajectory()` | `fig_token_trajectory.pdf` | Historical token pricing (log-scale, 2023-2030) with projected trajectory |
| `figure_make_buy_generate()` | `fig_make_buy_generate.pdf` | Four-panel: Make vs. Buy vs. Generate annual cost per domain, 2025-2035 |
| `figure_generation_vs_reuse()` | `fig_gen_vs_reuse.pdf` | Per-use cost: token-based generation vs. developer-hour-based adaptation, per domain over time |
| `figure_token_devhour_ratio()` | `fig_token_devhour_ratio.pdf` | The fundamental ratio: AI token cost per unit of work vs. developer hour cost, showing exponential divergence |
| Update `figure_declining_synthesis()` | `fig_declining_synthesis.pdf` | Ground in token costs instead of abstract units |

**New data structures:**
```python
TOKEN_PRICING = {
    2023.0: {"input": 30.0, "output": 60.0},  # GPT-4 launch
    2023.9: {"input": 10.0, "output": 30.0},  # GPT-4 Turbo
    2024.5: {"input": 5.0,  "output": 15.0},  # GPT-4o
    2025.0: {"input": 3.0,  "output": 15.0},  # Claude 3.5 Sonnet
    2025.3: {"input": 2.0,  "output": 8.0},   # GPT-4.1
}

DOMAIN_TOKEN_PROFILES = {
    "Enterprise Financial": {"output_tokens": 200_000, "input_tokens": 400_000, "attempts": 4, "success_rate": 0.3},
    "Scientific Computing":  {"output_tokens": 25_000,  "input_tokens": 75_000,  "attempts": 2, "success_rate": 0.6},
    "Business Analytics":    {"output_tokens": 12_000,  "input_tokens": 50_000,  "attempts": 2, "success_rate": 0.7},
    "Personal Productivity": {"output_tokens": 5_000,   "input_tokens": 20_000,  "attempts": 1, "success_rate": 0.9},
}

DEVELOPER_HOURLY_RATE = {
    "Enterprise Financial": 175,  # IFRS specialist + developer
    "Scientific Computing":  100,  # bioinformatician
    "Business Analytics":    125,  # data scientist
    "Personal Productivity":  75,  # junior developer
}
```

**Acceptance criteria:**
- [ ] Token pricing data embedded in simulation
- [ ] Domain token profiles with LOC → token conversion
- [ ] At least 3 new figures grounded in token/dollar costs
- [ ] All figures regenerate without errors
- [ ] LaTeX compiles cleanly

### 4. Non-Requirements (Explicitly Out of Scope)

- **Empirical validation**: The paper remains conceptual/design science. No experiments or field studies.
- **Specific vendor comparisons**: We model cost categories (license, maintenance, synthesis), not SAP vs. Oracle vs. specific products.
- **Implementation prototype**: No working STI system is required.
- **Revenue forecasting or market sizing**: We model breakeven thresholds, not adoption curves or market share projections.

### 5. Priority Order

1. **3.1 (Token cost model)** — Foundation for everything else; establishes the cost unit
2. **3.5 (Empirical trajectory)** — Grounds the declining cost claim in data
3. **3.3 (Full generation vs. reuse)** — Answers the paper's core question in real units
4. **3.2 (Make vs. Buy vs. Generate)** — Most provocative comparison; highest practitioner impact
5. **3.4 (Resolve paradox)** — Short but essential for reviewer credibility
6. **3.6 (Structural spine)** — Editorial integration across all sections
7. **3.7 (Simulation updates)** — Technical implementation

### 6. Success Criteria

The revised paper should pass two tests:

**Test 1 (Reviewer):** A reviewer reading the abstract and conclusion should understand: *"AI synthesis costs $X per application in tokens today, declining at Y%/year. At this rate, generating software from a PRD becomes cheaper than licensing by 20XX and cheaper than in-house development by 20YY. The paper provides the design theory and disposition calculus governing this transition."*

**Test 2 (Practitioner):** A CIO reading Section 7 should be able to estimate: *"For my organization's software portfolio, at what token price point does STI become cheaper than our current license spend / dev team cost? When will that price point be reached?"*

Currently, neither test is passed.

### 7. The Central Argument in One Paragraph

Software synthesis cost is denominated in AI tokens; software adaptation cost is denominated in developer hours. Token costs are declining at 50-70% per year (empirically observed, 2023-2026). Developer salaries are growing at 3-4% per year. This divergence means that for any given software task, there exists a crossover year after which generating fresh software from a validated PRD in tokens is cheaper than paying developers to understand, adapt, and maintain existing software. The crossover year depends on task complexity (token count), domain drift rate (how often requirements change), and adaptation difficulty (how many developer hours per adaptation). Our disposition calculus formalizes this crossover; our Monte Carlo simulation identifies the crossover year for four representative domains; and our design theory (three-cycle architecture, PRD as durable specification) provides the governance framework that makes ephemeral, token-generated software trustworthy enough to replace licensed and maintained software in production.

### 8. Risk Assessment

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Token pricing data becomes outdated quickly | High | Low | Frame as "at observed rates" with sensitivity analysis; trajectory matters more than point estimates |
| Token counts per domain are estimates | High | Medium | Provide ranges (low/medium/high LOC estimates); show results are robust across range |
| Reviewers challenge token-to-LOC conversion | Medium | Medium | Cite empirical studies on LLM token efficiency; use conservative estimates |
| Success rate estimates for complex domains are low (Enterprise = 0.3) | Medium | High | This is actually the honest finding: STI is economically rational today only for simple domains; complex domains cross over as success_rate improves |
| Paper becomes too long | High | Medium | The token analysis can REPLACE much of the abstract normalized-unit simulation; compress Sections 5.3.2-5.3.4 |
| ISR reviewers unfamiliar with token pricing | Medium | Low | Brief explanatory paragraph; the $/application comparison is intuitive even without token details |
| "Already past crossover" paradox still unconvincing | Medium | High | Success_rate in cost formula resolves it: effective cost = token_cost / success_rate. At success_rate = 0.3, effective cost is 3.3x the token cost |
