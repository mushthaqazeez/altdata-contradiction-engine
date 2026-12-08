# DGTR Trade Remedies (`dgtr_cases/`)

- **Source Portal:** Directorate General of Trade Remedies (`https://www.dgtr.gov.in/`)
- **Drop Naming:** Copy `_TEMPLATE_dgtr_cases.csv` to e.g. `2026-11-26_dgtr_cases.csv` (never start with `_`).
- **Allowed Enums:**
  - `investigation_type`: `ORIGINAL`, `SUNSET_REVIEW`, `ANTI_ABSORPTION`
  - `stage`: `INITIATION`, `PRELIM_FINDINGS`, `FINAL_FINDINGS`, `CBIC_IMPOSED`
  - List fields (`hs_codes`, `subject_countries`, `applicant_names`): separate multiple items with `|` or `;`.

```csv
case_id,file_no,product_name,hs_codes,subject_countries,applicant_names,investigation_type,stage,stage_date,expiry_date,pdf_url
DGTR-6-15-2025,6/15/2025-DGTR,PVC Suspension Resin,39041020|39042100,CHINA|TAIWAN,FINOLEX INDUSTRIES|CHEMPLAST SANMAR,ORIGINAL,FINAL_FINDINGS,2026-10-15,2031-10-14,https://www.dgtr.gov.in/sites/default/files/pvc_ff.pdf
```
