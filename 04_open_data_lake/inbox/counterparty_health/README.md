# Procuring Authority Payment Stress Overrides (`counterparty_health/`)

- **Source Portal:** State Budget / Cag / RBI State Finances & Authority Disclosures (overrides `counterparty_risk_map.json`)
- **Drop Naming:** Copy `_TEMPLATE_counterparty_health.csv` to e.g. `2026-11-26_counterparty_health.csv`.
- **Allowed Enums:**
  - `counterparty_tier`: `CENTRAL_PSU_DEFENSE`, `MULTILATERAL_FUNDED`, `STATE_DEPT_HIGH_STRESS`, `MUNICIPAL_ULB`
  - `authority_aliases`: pipe-delimited (`|`) uppercase aliases.
  - `active_dispute_flag`: `true` or `false`.

```csv
authority_key,authority_aliases,counterparty_tier,avg_receivable_days,budget_payment_stress_score,alb_apsd_trigger_discount_pct,active_dispute_flag
UP_SWSM,UP STATE WATER SANITATION MISSION|UP JAL NIGAM,STATE_DEPT_HIGH_STRESS,215.0,82.0,10.0,true
```
