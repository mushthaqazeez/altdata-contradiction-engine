# BIS QCO Registry (`bis_qco/`)

- **Source Portal:** Bureau of Indian Standards QCO Portal (`https://www.bis.gov.in/`) & eGazette
- **Drop Naming:** Copy `_TEMPLATE_bis_qco.csv` to e.g. `2026-11-26_bis_qco.csv`.
- **Allowed Enums & Formats:**
  - `status`: `NOTIFIED`, `ENFORCED`, `DEFERRED`, `SUPERSEDED`, `RESCINDED`
  - List fields (`is_standards`, `hs_codes`): separate multiple items with `|` or `;`.
  - Dates (`effective_date_*`, `amendment_date`): `YYYY-MM-DD`.

```csv
qco_id,so_number,product_name,is_standards,hs_codes,status,effective_date_general,effective_date_small,effective_date_micro,amendment_date,source_url
BIS-PVC-HOMOPOLYMER,S.O. 3812(E),Polyvinyl Chloride Homopolymers,IS 17658:2021,39041020|39042100,DEFERRED,2026-12-24,2027-03-24,2027-06-24,2026-06-20,https://www.bis.gov.in/qco/pvc
```
