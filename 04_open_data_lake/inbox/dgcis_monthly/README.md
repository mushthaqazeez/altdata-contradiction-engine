# DGCIS Monthly Trade Flows (`dgcis_monthly/`)

- **Source Portal:** DGFT Tradestat / DGCIS (`https://tradestat.commerce.gov.in/`)
- **Drop Naming:** Copy `_TEMPLATE_dgcis_monthly.csv` to e.g. `2026-11-26_dgcis_monthly.csv`.
- **Schema Notes:**
  - `granularity`: `MONTHLY_DGCIS` (aligned with `customs_import_flows.py` expecting `hs_code`).
  - `period_date`: `YYYY-MM-DD` (first of month) or `YYYY-MM`.
  - `unit`: `MTS`, `KGS`, `TONS`, `NOS` (normalized automatically via `hs_code_alias_map.json`).

```csv
granularity,period_date,hs_code,country_of_origin,port_of_destination,importer_iec,quantity,unit,assessable_value_usd
MONTHLY_DGCIS,2026-10-01,39041020,CHINA,,,18450.5,MTS,15129410.0
```
