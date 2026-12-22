# PRD: Aligned IFRS Consolidation Experiment

## Goal

Re-run the IFRS consolidation synthesis experiment with all components
(data files, PROMPT.md, generate_data.sh, run_experiment.sh scoring)
fully aligned so the experiment faithfully simulates a company using AI
to generate ephemeral software for a professional IFRS consolidation
report.

---

## 1. Misalignments to fix

### 1.1 CSV schemas don't match PROMPT.md

**company_info.csv** — PROMPT specifies `entity_name`, `parent_ownership_pct`,
`is_parent` (boolean). Actual file has `name`, `ownership_pct`, `role`
(string "parent"/"subsidiary"), plus undocumented `nci_pct` and
`functional_currency`.

**Fix:** Either rename the CSV columns to match the PROMPT, or update the
PROMPT schema table to match the CSV. Prefer updating the CSV since the
PROMPT is the more carefully written document and `is_parent` (boolean)
is cleaner than `role` (string). Drop `nci_pct` (derivable from
`parent_ownership_pct`) and `functional_currency` (redundant with
`currency`).

**leases.csv** — PROMPT specifies `rou_asset_local`, `lease_liability_local`,
`q_depreciation_local`, `q_interest_local`. Actual file has `rou_asset_bv`,
`lease_liability_bv`, `depreciation_q3`, `interest_q3`, plus extra columns
`currency`, `commencement`, `term_years`, `annual_payment`,
`discount_rate_pct`, `classification` not in the PROMPT schema.

**Fix:** Rename CSV columns to match the PROMPT schema. Keep `currency`
(needed for translation). Drop the roll-forward metadata (`commencement`,
`term_years`, `annual_payment`, `discount_rate_pct`, `classification`) —
the PROMPT says "do not perform a standalone IFRS 16 roll-forward" so
these columns are misleading.

**intercompany.csv** — PROMPT specifies an `unrealised_profit_local` column.
Actual file does not have it; the profit amount (SEK 500K) is hardcoded
only in the IC-003 `note` field and in `generate_data.sh`.

**Fix:** Add `unrealised_profit_local` column to `intercompany.csv`.
Set it to `500` for IC-003 (selling entity is TC, currency SEK), `0`
for all other rows. Update `generate_data.sh` to emit this column.

### 1.2 Ground-truth computation bugs

**Depreciation aggregation** — `generate_data.sh` computes `pre_depr`
using only account code `5030`, missing `5040` (ROU depreciation,
accounts for HC=80K and RC=60K). The consolidated EBIT is therefore
wrong by the translated sum of these amounts.

**Fix:** Aggregate codes `{5030, 5040}` into `pre_depr`.

**Interest aggregation** — Same issue: `pre_interest` uses only `5070`,
missing `5050` (lease interest, HC=12K and RC=10K).

**Fix:** Aggregate codes `{5050, 5070}` into `pre_interest`. Also
consider whether `5060` (interco interest) should be included in the
pre-elimination interest figure or handled separately via IC-004
elimination.

**IC-003 cost/profit hardcoded** — The values `tc_cost_sek = 1500` and
`tc_profit_sek = 500` are Python literals in generate_data.sh, not
derived from any CSV. The PROMPT's "no hardcoded figures" rule applies
to the agent's code, not the generator, but the ground truth should
still be computed from the same data the agent sees. With the
`unrealised_profit_local` column added (fix 1.1), the generator should
read that value instead of hardcoding it.

**Fix:** Read `unrealised_profit_local` from the IC-003 row. Compute
`tc_cost = tc_sale - unrealised_profit`. This makes the ground truth
derivable from the CSV data alone.

**Liability elimination formula** — Line `consol_liabilities` uses an
ad-hoc factor `(sek_close/sek_average)` to adjust the TC/SC IC
payable elimination. This is opaque and may not match what the agent
does. The elimination should be: translate each IC payable at closing
rate, subtract from pre-elimination liabilities.

**Fix:** Rewrite the liability elimination to mirror the asset
elimination: subtract each IC payable at the appropriate closing rate,
with a clear comment per elimination.

### 1.3 Scoring too loose

**Computational criteria (C1–C6)** use `find_nearest()` which scans
the entire report text for any number within tolerance. This means a
correct number appearing in a note could satisfy a criterion even if
the corresponding financial statement line is wrong.

**Fix:** Add label-proximity matching: the matching number must appear
within 3 lines of a keyword (e.g., "revenue" for C01, "total assets"
for C03). Alternatively, extract numbers from lines that contain the
label.

**Only 6 KPIs checked** — Cost of sales, gross profit, operating
expenses, depreciation, PBT, PAT, total liabilities, share capital,
retained earnings, and individual IC elimination amounts are not
scored.

**Fix:** Add computational criteria for at least: PAT (C07), total
liabilities (C08), and retained earnings (C09). Consider also checking
that the working paper totals agree with the statement lines (a
structural cross-check).

**Structural criteria (S01–S13)** don't check for the working paper
file (`output/consolidation_workings.txt`) or the verification file
(`output/verification.txt`) that the PROMPT requires.

**Fix:** Add S14 (working paper file exists and has entity columns)
and S15 (verification file exists and contains assertion results).

### 1.4 Missing EUR row in exchange_rates.csv vs PROMPT

PROMPT says: "EUR will not appear in this file. Apply a rate of 1.0
for all EUR-functional entities."

Actual `exchange_rates.csv` has a EUR row with all 1.0 values.

**Fix:** Either remove the EUR row from the CSV (matching the PROMPT),
or update the PROMPT to say EUR may or may not be present. Prefer
removing the EUR row — it tests whether the agent correctly handles
the case described in the PROMPT.

---

## 2. Changes to make the scenario realistic

### 2.1 Exchange rates — already done

`generate_data.sh` now downloads real ECB reference rates from the
SDW API. Closing rate = latest ECB daily rate. Average = 65-day mean.
Historical = rate from ~3 years prior (acquisition-date proxy). This
is exactly what a group finance team would use.

### 2.2 Trial balances — calibration documented

Revenue scales, margins, asset compositions, and debt ratios are
documented as calibrated against Bundesbank, Companies House, ESMA,
and Swiss FSO sector statistics. The entities are fictional but their
financial profiles are realistic for their stated industry and
jurisdiction. No change needed beyond maintaining the calibration
comments already in `generate_data.sh`.

### 2.3 Intercompany — necessarily synthetic

IC transactions are internal by definition and appear in no public
filing. The current IC set (loan, management fee, inventory with
unrealised profit, interco interest) covers the four main IC stream
types that any IFRS consolidation must handle. No change needed.

### 2.4 Professional output format

The PROMPT already specifies a detailed report structure matching
what a group controller would produce, including consolidation notes,
a working paper, and a verification checklist. This is realistic.

### 2.5 "No hardcoded figures" requirement

The PROMPT's strict architectural requirement ("do not hardcode any
financial figure as a Python literal") is the key realism element.
A real company would want consolidation software that works when the
data changes next quarter. This requirement tests exactly that
property and is what makes the experiment a test of ephemeral
software rather than a one-shot script.

---

## 3. Implementation plan

### Step 1: Fix CSV schemas (generate_data.sh)

1. **company_info.csv**: Rename columns to match PROMPT:
   - `name` → `entity_name`
   - `ownership_pct` → `parent_ownership_pct`
   - `role` → remove; add `is_parent` (TRUE/FALSE)
   - Drop `nci_pct` and `functional_currency`

2. **leases.csv**: Rename columns to match PROMPT:
   - `rou_asset_bv` → `rou_asset_local`
   - `lease_liability_bv` → `lease_liability_local`
   - `depreciation_q3` → `q_depreciation_local`
   - `interest_q3` → `q_interest_local`
   - Keep `currency` (needed for translation)
   - Drop `commencement`, `term_years`, `annual_payment`,
     `discount_rate_pct`, `classification`

3. **intercompany.csv**: Add `unrealised_profit_local` column.
   Set to `500` for IC-003, `0` for all others.

4. **exchange_rates.csv**: Remove the EUR row.

### Step 2: Fix ground-truth computation (generate_data.sh)

1. Aggregate depreciation: `pre_depr = agg where account_code in {5030, 5040}`
2. Aggregate interest: `pre_interest = agg where account_code in {5050, 5070}`
3. Read `unrealised_profit_local` from IC-003 row instead of hardcoding
4. Rewrite `consol_liabilities` elimination with per-IC deductions
5. Verify balance sheet check = 0 after all fixes

### Step 3: Update scoring (run_experiment.sh)

1. Add label-proximity to `find_nearest()`: require matching keyword
   within 3 lines of the number
2. Add C07 (PAT), C08 (total liabilities), C09 (retained earnings)
3. Add S14 (consolidation_workings.txt exists with entity columns)
4. Add S15 (verification.txt exists with assertion results)
5. Update alpha_in denominator: structural 15, computational 9

### Step 4: Regenerate and verify

1. Run `./generate_data.sh` — produces all data + ground truth
2. Manually verify ground_truth.csv balance sheet check = 0
3. Manually verify that the IC notes in intercompany.csv use the
   correct ECB rates from exchange_rates.csv
4. Run `./run_experiment.sh` — full synthesis + scoring

### Step 5: Update paper if results differ

Update the IFRS table and discussion in `ephemeral_software.tex`
with the new alpha_in, token counts, cost, and LOC.

---

## 4. Acceptance criteria

- [ ] Every column name in every CSV matches the PROMPT schema table
- [ ] `generate_data.sh` produces ground truth with BS check = 0
- [ ] Ground truth depreciation includes both PPE and ROU depreciation
- [ ] Ground truth interest includes both lease and debt interest
- [ ] `unrealised_profit_local` column present in intercompany.csv
- [ ] No EUR row in exchange_rates.csv
- [ ] Scoring checks at least 9 computational KPIs (was 6)
- [ ] Scoring checks for working paper and verification file
- [ ] Agent's synthesised code must not hardcode any financial figure
- [ ] Full experiment completes with Phase 1 success
- [ ] alpha_in reported and paper updated

---

## 5. Out of scope

- Adding associates/JVs (IFRS 11), discontinued operations, or
  segment reporting — these are future experiment extensions
- Changing the group structure or adding entities
- Full IFRS 16 lease roll-forward (PROMPT explicitly excludes this)
- Interactive human-in-the-loop elements (fair value sign-off etc.)
- Running the experiment against a second dataset to verify the
  "no hardcoding" requirement (desirable but separate work item)
