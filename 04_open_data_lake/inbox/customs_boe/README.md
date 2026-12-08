# ICEGATE Daily Customs Bills of Entry (`customs_boe/`)

- **Source Portal:** ICEGATE Daily BoE / Port Import Manifests (`https://www.icegate.gov.in/`)
- **Drop Naming:** Copy `_TEMPLATE_customs_boe.csv` to e.g. `2026-11-26_customs_boe.csv`.
- **Schema Notes:**
  - `granularity`: `DAILY_BOE` (isolated in Pillar 3 capex/feedstock checks via `importer_iec`).
  - `period_date`: `YYYY-MM-DD`; `importer_iec`: 10-char DGFT IEC code (e.g., `0388001234`).
  - `unit`: `MTS`, `KGS`, `NOS` (header uses `hs_code` as expected by `customs_import_flows.py`).

```csv
granularity,period_date,hs_code,country_of_origin,port_of_destination,importer_iec,quantity,unit,assessable_value_usd
DAILY_BOE,2026-11-20,84798999,GERMANY,INNSA1,0399012345,14.0,NOS,4850000.0
```
