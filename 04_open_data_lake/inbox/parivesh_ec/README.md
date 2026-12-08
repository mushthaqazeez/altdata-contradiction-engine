# MoEFCC PARIVESH Environmental Clearances (`parivesh_ec/`)

- **Source Portal:** PARIVESH 2.0 (`https://parivesh.nic.in/`)
- **Drop Naming:** Copy `_TEMPLATE_parivesh_ec.csv` to e.g. `2026-11-26_parivesh_ec.csv`.
- **Allowed Enums:**
  - `stage`: `TOR_APPLIED`, `TOR_GRANTED`, `EC_APPLIED`, `EDS_RAISED`, `EAC_RECOMMENDED`, `EC_GRANTED`, `DELISTED`
  - `sector_category`: e.g., `IND-2`, `IND-3`; `stage_date`: `YYYY-MM-DD`.

```csv
proposal_no,project_id,company_name,project_name,plant_state,sector_category,stage,stage_date,approved_capacity_text,source_url
IA/GJ/IND2/451209/2025,CAPEX-DEEPAK-PHENOL,DEEPAK NITRITE LIMITED,Dahej Specialty Chemicals Expansion,GUJARAT,IND-2,EC_GRANTED,2026-09-12,150000 MTPA,https://parivesh.nic.in/proposal/451209
```
