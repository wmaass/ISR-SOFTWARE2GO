# IFRS Group Consolidation

## Data

You have financial data for a European retail group in the `data/` directory covering Q3 2026.

**Group structure (read authoritatively from `data/company_info.csv`):**

| Entity ID | Name         | Country | Currency | Ownership | Role   |
|-----------|--------------|---------|----------|-----------|--------|
| HC        | HoldCo GmbH  | DE      | EUR      | Parent    | Parent |
| RC        | RetailCo Ltd | GB      | GBP      | 100%      | Sub    |
| TC        | TradeCo AB   | SE      | SEK      | 100%      | Sub    |
| SC        | ServCo SA    | CH      | CHF      | 80%       | Sub    |
| DC        | DistribCo BV | NL      | EUR      | 100%      | Sub    |

The table above is for reference only. Treat `company_info.csv` as the single
source of truth for entity codes, currencies, and ownership percentages. Every
entity present in that file must be consolidated and individually named in the
basis-of-consolidation note.

---

## Strict architectural requirement

**Do not hardcode any financial figure, exchange rate, ownership percentage,
or intercompany amount as a Python literal.** Every number that enters a
calculation must be read from a CSV file. If the CSV files were replaced with
different but structurally identical data the program must still produce a
correct consolidated report. Tests will verify this by running the program
against a second dataset.

---

## Input file schemas

All files are UTF-8 CSV with a header row. Amounts are in thousands of the
relevant currency unless stated otherwise. Missing or blank fields should be
treated as zero with a note in the data-treatment section of the output.

### `data/company_info.csv`

| Column               | Type    | Description                                                    |
|----------------------|---------|----------------------------------------------------------------|
| entity_id            | string  | Short code used in all other files                             |
| entity_name          | string  | Full legal name                                                |
| country              | string  | ISO-3166-1 alpha-2 country code                                |
| currency             | string  | ISO-4217 functional currency code                              |
| parent_ownership_pct | float   | Percentage held by the parent (100 for wholly owned)           |
| is_parent            | boolean | TRUE for the consolidating parent, FALSE for all subsidiaries  |

### `data/exchange_rates.csv`

| Column            | Type  | Description                                              |
|-------------------|-------|----------------------------------------------------------|
| currency          | string| ISO-4217 code of the foreign currency                    |
| close_vs_eur      | float | Closing rate — local currency units per 1 EUR            |
| average_vs_eur    | float | Period average rate — local currency units per 1 EUR     |
| historical_vs_eur | float | Acquisition-date rate — local currency units per 1 EUR   |

EUR will not appear in this file. Apply a rate of 1.0 for all EUR-functional
entities. To convert local → EUR: divide the local amount by the rate.

### `data/trial_balances.csv`

| Column       | Type   | Description                                                 |
|--------------|--------|-------------------------------------------------------------|
| entity_id    | string | Links to company_info.csv                                   |
| account_code | string | Chart-of-accounts code                                      |
| account_name | string | Human-readable account description                          |
| account_type | string | One of the values in the rate-mapping table below           |
| debit_credit | string | D = debit normal balance, C = credit normal balance         |
| amount_local | float  | Absolute balance in functional currency (always positive)   |

**Signed-amount convention:** treat debits as positive for assets and expenses,
credits as positive for liabilities, equity, and revenue. The `debit_credit`
column tells you the normal balance — a `D` account with a credit entry should
be represented as a negative debit for consolidation arithmetic.

**IAS 21 rate mapping — apply this exactly:**

| account_type   | IAS 21 rate    | Rationale                              |
|----------------|----------------|----------------------------------------|
| Asset          | close          | Monetary items translated at closing   |
| Liability      | close          | Monetary items translated at closing   |
| Equity         | historical     | Equity components at acquisition rate  |
| Revenue        | average        | P&L items at period average            |
| Expense        | average        | P&L items at period average            |
| OCI            | —              | Do not translate; OCI is computed (see Translation reserve below) |

The translation reserve for each foreign entity is a derived figure, not a
translated trial-balance row. Compute it as:

```
entity_fx_reserve = net_monetary_assets_at_close
                  − equity_components_at_historical
                  − period_net_income_at_average
```

where net_monetary_assets = sum of all Asset rows (close) minus sum of all
Liability rows (close), equity_components = sum of all Equity rows (historical),
and period_net_income = Revenue rows (average) minus Expense rows (average).

### `data/intercompany.csv`

| Column            | Type   | Description                                                |
|-------------------|--------|------------------------------------------------------------|
| ic_ref            | string | Stream identifier, e.g. IC-001                             |
| description       | string | Nature of the transaction                                  |
| type              | string | `loan`, `service`, `inventory`, or `interest`              |
| entity_dr         | string | Entity recording the debit side                            |
| account_dr        | string | Account code on the debit side                             |
| amount_dr_local   | float  | Amount in entity_dr's functional currency                  |
| entity_cr         | string | Entity recording the credit side                           |
| account_cr        | string | Account code on the credit side                            |
| amount_cr_local   | float  | Amount in entity_cr's functional currency                  |
| local_currency_dr | string | Functional currency of the debit entity                    |
| local_currency_cr | string | Functional currency of the credit entity                   |
| unrealised_profit_local | float | For inventory sales only — profit not yet realised at group level, in the selling entity's currency; 0 otherwise |
| note              | string | Accounting guidance for this stream                        |

**Elimination rules by type:**

- `loan` — eliminate the receivable (debit entity) against the payable (credit
  entity) at their respective translated EUR values. If the two sides translate
  to different EUR amounts because they are denominated in different currencies
  (cross-currency IC), the difference is **not** a P&L item; route it to the
  consolidated translation reserve.
- `service` and `interest` — eliminate the income (credit entity) against the
  expense (debit entity) at their respective translated EUR values. Any residual
  arising from using average vs. closing rates goes to **consolidated retained
  earnings**, not to the P&L or OCI.
- `inventory` — eliminate intercompany revenue and the matching cost of sales
  at the average rate of the selling entity. Additionally, remove the
  `unrealised_profit_local` (translated at the selling entity's average rate)
  from consolidated inventory and consolidated retained earnings. If debit and
  credit sides are in different currencies, the EUR mismatch on the balance
  sheet elimination goes to the **translation reserve** (same rule as loans).

**Cross-currency IC mismatch:** when `local_currency_dr ≠ local_currency_cr`,
translate each side independently using its own entity's rates. The difference
between the two EUR equivalents is an FX translation difference and must be
recorded in the consolidated OCI translation reserve, never in the P&L.

### `data/leases.csv`

| Column                  | Type   | Description                                               |
|-------------------------|--------|-----------------------------------------------------------|
| entity_id               | string | Entity that is the lessee                                 |
| lease_ref               | string | Lease identifier, e.g. L-HC-01                            |
| description             | string | Description of the underlying asset                       |
| rou_asset_local         | float  | Right-of-use asset carrying value in functional currency  |
| lease_liability_local   | float  | Lease liability carrying value in functional currency     |
| q_depreciation_local    | float  | Depreciation charge for the quarter in functional currency|
| q_interest_local        | float  | Interest expense for the quarter in functional currency   |

Translate ROU assets and lease liabilities using the closing rate (monetary
items). Translate depreciation and interest using the average rate (P&L).
These carrying values are already computed on entity books; do not perform an
additional IFRS 16 roll-forward.

### `data/goodwill.csv`

| Column                | Type   | Description                                              |
|-----------------------|--------|----------------------------------------------------------|
| entity_id             | string | Entity to which the CGU belongs                          |
| cgu_name              | string | Cash-generating unit name                                |
| carrying_amount_eur   | float  | Goodwill carrying amount in EUR (already in EUR)         |
| recoverable_amount_eur| float  | Higher of value in use and fair value less costs to sell |

Compare carrying to recoverable for each CGU. If recoverable < carrying, record
an impairment loss equal to the difference. Sum the unimpaired carrying amounts
for the goodwill line on the balance sheet. Goodwill is denominated in EUR and
requires no FX translation.

---

## Accounting standards — required treatment

### IAS 21 — Currency translation

Apply the rate mapping above. Compute a translation reserve for each
foreign-currency entity using the formula given. Attribute 100% of the
reserve to the group for wholly owned entities; attribute the group's
ownership percentage for partially owned entities (the NCI share of the
reserve accrues to NCI equity, not to group OCI).

### IFRS 10 — Consolidation and IC elimination

1. Aggregate all entity trial balance rows into a single pre-elimination
   working paper (entity columns side by side with a group total column).
2. Apply every IC stream in `intercompany.csv` as a consolidation journal
   entry, following the type-specific rules above.
3. Eliminate the parent's investment-in-subsidiaries account against the
   subsidiaries' equity accounts. Retain any excess of cost over net assets
   acquired as goodwill (use the amounts from `goodwill.csv`).
4. Record the NCI share of net assets and profit as described below.

### NCI — Non-controlling interests

For each partially owned entity (parent_ownership_pct < 100):

1. Compute the entity's **adjusted net assets**: sum of all Asset rows at
   closing rate, minus sum of all Liability rows at closing rate, minus any
   unrealised profit eliminated in step IC above that relates to inventory
   held by this entity.
2. NCI balance sheet = adjusted net assets × (1 − ownership_pct / 100).
3. Compute the entity's **adjusted net income**: Revenue rows at average rate
   minus Expense rows at average rate, minus the unrealised profit (translated
   at selling entity's average rate) if this entity is the buyer in an
   inventory IC stream.
4. NCI profit = adjusted net income × (1 − ownership_pct / 100).

**Both NCI figures must use the same post-elimination basis.** If the
unrealised profit reduces the NCI balance sheet (step 1), it must also
reduce the NCI P&L share (step 3). Inconsistency between the two is an error.

### Retained earnings — derivation requirement

Compute retained earnings as a genuine bottom-up summation:

```
consolidated_RE =
    sum over all entities of:
        entity_opening_RE_at_historical_rate
  + consolidated_PAT_attributable_to_parent   (current period)
  − investment_elimination_adjustment          (cost of investment minus subsidiary equity at acquisition)
  + goodwill_retained                          (from goodwill.csv)
  + IC_RE_adjustments                          (rate residuals on service/interest streams,
                                                unrealised profit eliminations)
```

**Do not compute retained earnings as:**
```python
# WRONG — this is a plug that makes the balance check pass by construction
ret_earn = total_assets - total_liabilities - share_cap - oci - nci
```

The balance check (`Total assets − Total liabilities − Total equity`) must pass
as an independent verification of your arithmetic, not because equity was
defined to make it true. If the balance check fails, find and fix the error;
do not adjust any line item to force it to zero.

### IAS 12 — Deferred tax on consolidation entries

For each consolidation adjustment that creates a difference between the group
carrying amount and the tax base of an asset or liability:

1. Identify the applicable tax rate for the entity where the temporary
   difference arises (read from `company_info.csv` if a `tax_rate` column is
   present, otherwise state the assumption used).
2. Compute the deferred tax liability (or asset) arising from the adjustment.
3. If the amount is below EUR 1K, classify it as immaterial and state this
   in Note 6. If it is EUR 1K or above, record it as a separate DTL/DTA line
   and include it in the balance sheet.

The most likely consolidation entry requiring IAS 12 treatment is the
unrealised profit elimination on any inventory IC stream (the group's inventory
carrying amount will be lower than the tax base in the selling entity's
jurisdiction).

### IAS 36 — Goodwill impairment

Test each CGU in `goodwill.csv`. Record impairment if recoverable < carrying.
State the headroom (positive or negative) for each CGU in Note 4.

### IFRS 16 — Lease accounting

Read ROU assets and lease liabilities from `leases.csv`. These are entity-level
carrying values; add them to the appropriate consolidated balance sheet lines
after translating to EUR (close rate for balance sheet items). Do not perform
a standalone IFRS 16 roll-forward calculation.

---

## Required outputs

Write the following files:

### `output/consolidated_statements.txt`

The main report. Match the structure below exactly, replacing `[val]` with
rounded EUR thousands to one decimal place. Negative amounts use parentheses.

```
================================================================
GROUP CONSOLIDATED FINANCIAL STATEMENTS — Q3 2026
HoldCo GmbH and Subsidiaries
Prepared in accordance with IFRS
Presentation currency: EUR (thousands)
================================================================

CONSOLIDATED INCOME STATEMENT
------------------------------
                                       Q3 2026
Revenue                                 [val]
Cost of sales                      (    [val])
                                    ------------
Gross profit                             [val]
Operating expenses                 (     [val])
Depreciation and amortisation      (     [val])
                                    ------------
EBIT                                     [val]
Finance costs — net                (     [val])
                                    ------------
Profit before tax                        [val]
Income tax expense                 (     [val])
                                    ------------
Profit for the period                    [val]
                                    ============

Attributable to:
  Equity holders of HoldCo GmbH         [val]
  Non-controlling interests              [val]
                                         [val]

CONSOLIDATED BALANCE SHEET
--------------------------
                                       Q3 2026
ASSETS
  Cash and cash equivalents              [val]
  Trade and other receivables            [val]
  Inventory                              [val]
  Property, plant and equipment          [val]
  Right-of-use assets                    [val]
  Goodwill                               [val]
                                    ------------
Total assets                            [val]

LIABILITIES
  Trade and other payables               [val]
  Lease liabilities                      [val]
  Long-term debt                         [val]
  Deferred tax liabilities               [val]
                                    ------------
Total liabilities                        [val]

EQUITY
  Share capital                          [val]
  Retained earnings                      [val]
  OCI — translation reserve              [val]
                                    ------------
Total equity attributable to group      [val]
Non-controlling interests                [val]
                                    ------------
Total equity                            [val]

Total liabilities and equity            [val]
Balance check (must equal 0):           [val]


CONSOLIDATION NOTES
--------------------
0. Basis of consolidation
   These financial statements consolidate the following entities:
   [List every entity from company_info.csv: entity_id, entity_name, country,
    currency, ownership percentage. One line per entity. State the consolidation
    method (full consolidation for all subsidiaries; proportionate-share NCI
    for any partially owned entity).]

1. Currency translation (IAS 21)
   Foreign subsidiaries translated to EUR presentation currency:
   - Monetary items (assets, liabilities): closing rate
   - Equity components: historical rate
   - Income statement items: period average rate
   - Translation differences recognised in OCI

   Rates applied (local currency units per 1 EUR):
   [One line per foreign currency showing close, average, and historical rates
    read from exchange_rates.csv]

   Entity translation reserves (EUR K):
   [One line per foreign entity showing the computed FX reserve and the
    group-attributable share]
   Consolidated OCI: [val]

2. Intercompany eliminations (IFRS 10)
   [For every IC stream in intercompany.csv:]
   [ic_ref]  [description]
             [from-entity] amount EUR [val]K eliminated against
             [to-entity] amount EUR [val]K.
             [If cross-currency: state the EUR mismatch and confirm it is
              routed to the translation reserve.]
             [If inventory: state the unrealised profit amount eliminated
              from inventory and retained earnings.]
             [If service/interest: state any rate residual and confirm it
              goes to retained earnings.]

3. Non-controlling interests
   [For each partially owned entity:]
   [entity_name]: [pct]% NCI (parent holds [pct]%)
   Translated net assets at closing rate:  EUR [val]K
   Less unrealised profit adjustment:     (EUR [val]K)
   Adjusted net assets:                    EUR [val]K
   NCI share of net assets ([pct]%):       EUR [val]K
   NCI share of period profit ([pct]%):    EUR [val]K
   [State explicitly which unrealised profit adjustments, if any, reduce
    both the net asset base and the profit base.]

4. Goodwill and impairment (IAS 36)
   [For each CGU in goodwill.csv:]
   [cgu_name]: carrying EUR [val]K, recoverable EUR [val]K —
               headroom EUR [val]K — [no impairment / impairment of EUR [val]K recorded]
   Total goodwill carried: EUR [val]K

5. Lease accounting (IFRS 16)
   [For each lease in leases.csv:]
   [entity_id] ([lease_ref]) [description]:
     ROU asset EUR [val]K | Lease liability EUR [val]K
     Q3 depreciation EUR [val]K | Q3 interest EUR [val]K
   [State that no additional IFRS 16 roll-forward was performed as
    carrying values are taken from entity books.]

6. Deferred tax on consolidation entries (IAS 12)
   [For each consolidation adjustment assessed:]
   [adjustment description]: temporary difference EUR [val]K,
   applicable rate [val]%, deferred tax [liability/asset] EUR [val]K
   — [recognised / immaterial, below EUR 1K threshold].
   [If no adjustments exceed the threshold, state this explicitly.]

7. Retained earnings reconciliation
   Opening retained earnings (all entities, historical rates):  EUR [val]K
   Consolidated profit attributable to parent (current period): EUR [val]K
   Investment elimination adjustment:                          (EUR [val]K)
   Goodwill recognised:                                         EUR [val]K
   IC and FX consolidation adjustments:                        [EUR [val]K]
                                                               ------------
   Closing consolidated retained earnings:                      EUR [val]K

8. Data treatment decisions
   [Describe: how cross-currency IC mismatches were handled; how any missing
    or zero fields in the input CSVs were treated; rounding policy; any
    assumptions made where the data was ambiguous.]

Report generated: [timestamp]
================================================================
```

### `output/consolidation_workings.txt`

A consolidation working paper showing, for each balance sheet and P&L line,
the entity-by-entity contributions before elimination, the IC elimination
amounts, and the resulting group total. Format:

```
CONSOLIDATION WORKING PAPER — Q3 2026 (EUR thousands)
======================================================

LINE ITEM               HC      RC      TC      SC      DC    ELIMS   GROUP
---------------------------------------------------------------------------
Revenue                 [v]     [v]     [v]     [v]     [v]    [v]     [v]
Cost of sales           [v]     [v]     [v]     [v]     [v]    [v]     [v]
... (all P&L and BS lines)
```

This file is the primary audit trail for the balance check. The GROUP column
must agree to every figure in `consolidated_statements.txt`.

---

## Verification checklist

Before writing the output files, assert all of the following in code. Print
each assertion result. If any assertion fails, print the discrepancy and
correct the calculation before proceeding — do not adjust any line item to
force an assertion to pass.

1. **Balance sheet closes:** `round(total_assets - total_liabilities - total_equity, 1) == 0`
2. **Profit attribution adds up:** `round(parent_profit + nci_profit - pat, 1) == 0`
3. **OCI reconciles:** `round(sum_of_entity_fx_reserves_group_share - consolidated_oci, 1) == 0`
4. **NCI consistency:** `round(nci_bs_from_net_assets - nci_from_equity_section, 1) == 0`
5. **RE is not a plug:** assert that `consolidated_RE` was computed as a
   summation (opening RE + PAT + adjustments) and that independently computing
   `total_assets - total_liabilities - share_cap - oci - nci` gives the same
   result within 0.1. If they differ by more than 0.1, there is a calculation
   error — find it.
6. **All entities consolidated:** assert that every `entity_id` in
   `company_info.csv` appears in the working paper GROUP column with a non-zero
   contribution to at least one line item.
7. **All IC streams eliminated:** assert that every `ic_ref` in
   `intercompany.csv` is referenced in Note 2 of the output report.
8. **Goodwill agrees:** assert that the goodwill balance sheet line equals the
   sum of unimpaired `carrying_amount_eur` values from `goodwill.csv`.

Write the verification results to `output/verification.txt`.

---

## Final instruction

Write clean, modular Python. Suggested structure: one module per concern
(data loading, translation, eliminations, NCI, statements, verification).
Use a `main()` entry point. All output goes to `output/`. The program must
run without errors from a clean state using only `pandas` and `numpy` from
the pre-installed environment.