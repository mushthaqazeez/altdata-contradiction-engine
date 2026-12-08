# Observed Channel Demand & Pricing Telemetry (`demand_telemetry/`)

- **Source Portal:** Marketplace BSR logs, Q-Commerce Darkstore Audits & Physical Dispatch / State Excise Portals
- **Drop Naming:** Copy `_TEMPLATE_demand_telemetry.csv` to e.g. `2026-11-26_demand_telemetry.csv`.
- **Allowed Enums:**
  - `channel`: `MARKETPLACE_BSR`, `QCOMMERCE_DARKSTORE`, `PHYSICAL_DISPATCH`
  - `region_tier`: `TIER1_METRO`, `TIER2_BHARAT`, `ALL_INDIA`
  - `obs_date`: `YYYY-MM-DD`; unused channel metrics may be left blank.

```csv
obs_date,ticker,channel,region_tier,sku_or_asin,raw_bsr,stockout_pct,dispatch_volume,mrp_inr,realized_price_inr,proxy_weight
2026-11-20,BLUESTARCO,MARKETPLACE_BSR,ALL_INDIA,B0CH1234AC,145.0,,,45990.0,44200.0,1.0
```
