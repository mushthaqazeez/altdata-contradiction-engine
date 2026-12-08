# CPPP / GeM / IREPS Tender Bid Sheets (`cppp_gem/`)

- **Source Portal:** Central Public Procurement Portal (`https://eprocure.gov.in/`), GeM, IREPS
- **Drop Naming:** Copy `_TEMPLATE_cppp_gem.csv` to e.g. `2026-11-26_cppp_gem.csv`.
- **Allowed Enums:**
  - `portal`: `CPPP_GEPNIC`, `GEM`, `IREPS`, `STATE_TENDER`
  - `counterparty_tier`: `CENTRAL_PSU_DEFENSE`, `MULTILATERAL_FUNDED`, `STATE_DEPT_HIGH_STRESS`, `MUNICIPAL_ULB`
  - `contract_pricing_type`: `FIXED_PRICE`, `WITH_PVC_ESCALATION`, `ITEM_RATE`, `HAM_BOT`
  - `status`: `L1_DECLARED`, `LOA_ISSUED`, `CANCELLED`, `RETENDERED`

```csv
tender_id,portal,issuing_authority,authority_key,counterparty_tier,bid_open_date,loa_date,status_date,department_estimate_inr_cr,qualified_bidder_count,l1_bidder_name,l1_bid_inr_cr,l2_bidder_name,l2_bid_inr_cr,l3_bid_inr_cr,median_bid_inr_cr,contract_pricing_type,is_jv_consortium,jv_share_pct,execution_months,status,source_url
TND-PGCIL-HVDC-02,CPPP_GEPNIC,POWER GRID CORPORATION OF INDIA,PGCIL,CENTRAL_PSU_DEFENSE,2026-11-10,2026-11-22,2026-11-22,1520.0,3,HITACHI ENERGY INDIA LIMITED,1495.0,GE T&D INDIA,1530.0,1585.0,1530.0,WITH_PVC_ESCALATION,false,100.0,36,LOA_ISSUED,https://eprocure.gov.in/pgcil-02
```
