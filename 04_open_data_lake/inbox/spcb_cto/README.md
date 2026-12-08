# State PCB CTE/CTO Consents (`spcb_cto/`)

- **Source Portal:** State Pollution Control Board OCMMS Portals (`https://ocmms.nic.in/`)
- **Drop Naming:** Copy `_TEMPLATE_spcb_cto.csv` to e.g. `2026-11-26_spcb_cto.csv`.
- **Allowed Enums:**
  - `consent_type`: `CTE`, `CTO`, `CCA_RENEWAL`
  - `status`: `APPLIED`, `QUERY_RAISED`, `GRANTED`, `REJECTED`
  - `issue_date`, `valid_until`: `YYYY-MM-DD` (leave `valid_until` empty if pending).

```csv
consent_id,project_id,state_pcb,consent_type,company_name,plant_location,plant_state,status,issue_date,valid_until,approved_capacity_text,source_url
KARPCB-CTO-9921,CAPEX-KAYNES-OSAT,KSPCB,CTO,KAYNES TECHNOLOGY INDIA LIMITED,Mysuru,KARNATAKA,GRANTED,2026-10-05,2031-10-04,Phase-1 EMS & OSAT Line,https://kspcb.karnataka.gov.in/cto/9921
```
