# MSCI / FTSE / Nifty Index Rebalance Events (`index_rebalances/`)

- **Source Portal:** MSCI Index Reviews (`https://www.msci.com/`), FTSE Russell, NSE Indices (overrides `index_rebalance_seed.json`)
- **Drop Naming:** Copy `_TEMPLATE_index_rebalances.csv` to e.g. `2026-11-26_index_rebalances.csv`.
- **Allowed Enums & Formats:**
  - `index_family`: `MSCI_INDIA`, `FTSE_ALL_WORLD`, `NIFTY_50`, `NIFTY_NEXT_50`, `NIFTY_MIDCAP_150`
  - `action_type`: `ADDITION`, `DELETION`, `WEIGHT_UP`, `WEIGHT_DOWN`
  - `announcement_date`, `effective_date`: `YYYY-MM-DD`.

```csv
rebalance_id,index_family,ticker,action_type,announcement_date,effective_date,estimated_passive_flow_inr_cr,source_url
REB-MSCI-COFORGE-2026Q4,MSCI_INDIA,COFORGE,WEIGHT_UP,2026-11-06,2026-11-25,1420.0,https://www.msci.com/index-review/india-nov26
```
