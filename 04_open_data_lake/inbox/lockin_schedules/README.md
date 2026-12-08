# SEBI / Depository Supply Lock-in Schedules (`lockin_schedules/`)

- **Source Portal:** SEBI IPO RHP Filings, NSE/BSE Shareholding Patterns & NSDL/CDSL Lock-in Notices (overrides `lockin_pe_tracker.json`)
- **Drop Naming:** Copy `_TEMPLATE_lockin_schedules.csv` to e.g. `2026-11-26_lockin_schedules.csv`.
- **Allowed Enums & Formats:**
  - `subtype`: `ANCHOR_LOCKIN` or `PE_LOCKIN`
  - `seller_archetype`: `PE_VC_END_OF_LIFE`, `PE_VC_EARLY_VINTAGE`, `DII_ANCHOR_MF`, `PROMOTER_HOLDCO`
  - `expiry_date`, `listing_date`: `YYYY-MM-DD`.

```csv
lockin_id,ticker,subtype,holder_name,seller_archetype,fund_vintage_years,cost_basis_inr,shares_unlocked,pct_total_equity,pct_free_float,expiry_date,listing_date,estimated_flow_inr_cr,estimated_moic,source_url
LCK-ACME-PE-2026,ACMESOLAR,PE_LOCKIN,ACME CLEANTECH HOLDINGS,PROMOTER_HOLDCO,6.5,110.0,42000000,6.9,18.2,2026-12-18,2024-11-13,1150.0,2.5,https://www.sebi.gov.in/filings/acmesolar
```
