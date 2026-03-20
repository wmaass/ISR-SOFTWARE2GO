# Ephemeral Software: A Design Theory for Intent-Driven Synthesis and Disposition

Research paper submitted to *Information Systems Research* (ISR), Paper Type: Design Science Research.

## Abstract

We propose the **Ephemeral Software** paradigm, in which software is synthesized on demand from human intent, produces results, and is then discarded or archived. Users express what they want to accomplish, not what software to build. Autonomous agent systems interpret the intent, formalize it as a Product Requirements Document (PRD), synthesize software from the PRD, execute the computation, deliver results, and dispose of the software artifact.

The paradigm is governed by **three nested evaluation cycles**:
- **Outer (intent) cycle** — evaluates extracted intent against the original expression
- **Intermediate (PRD) cycle** — re-extracts intents from the PRD and evaluates them against the original expression
- **Inner (software) cycle** — evaluates synthesized software behavior against the PRD

We develop a conceptual architecture grounded in design science research, identify eight design principles, formalize a disposition calculus, and demonstrate generality across four domains (enterprise systems, scientific computing, data analysis, personal productivity). The analysis is grounded in token economics: AI synthesis costs are already 450x to 7,000x cheaper than developer-hour-based software adaptation.

## Repository Structure

| File | Description |
|------|-------------|
| `software2go.tex` | Main paper (LaTeX) |
| `references.bib` | Bibliography |
| `disposition_simulation.py` | Monte Carlo simulation and figure generation |
| `fig_*.pdf` | Pre-generated figures (11 figures) |
| `ephemeral_software.tex` | Earlier draft |
| `*_backup_pre_token_economics.*` | Backup files from before token economics revision |
| `PRD_central_thesis.md` | Central thesis notes |
| `PROMPT_implement_PRD.md` | Implementation prompt notes |

## Building the PDF

Requires a LaTeX distribution with `pdflatex` and `bibtex` (e.g., TeX Live, TinyTeX).

```bash
pdflatex software2go.tex
bibtex software2go
pdflatex software2go.tex
pdflatex software2go.tex
```

## Regenerating Figures

Requires Python 3 with `numpy`, `matplotlib`, and `scipy`.

```bash
python disposition_simulation.py
```

This regenerates all `fig_*.pdf` files from the simulation parameters defined in the script.
