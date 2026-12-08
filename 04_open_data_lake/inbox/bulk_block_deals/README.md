# NSE / BSE Bulk & Block Deals (`bulk_block_deals/`)

- **Source Portal:** NSE Bulk/Block Deal Archives (`https://www.nseindia.com/report-detail/display-bulk-and-block-deals`)
- **Drop Naming:** Copy `_TEMPLATE_bulk_block_deals.csv` to e.g. `2026-11-26_bulk_block_deals.csv`.
- **Allowed Enums & Formats:**
  - `deal_type`: `BULK` or `BLOCK`
  - `side`: `BUY` or `SELL`
  - `trade_date`: `YYYY-MM-DD`; `client_archetype` and `discount_to_prev_close_pct` are enriched automatically by Pillar 4.

```csv
trade_date,ticker,deal_type,client_name,side,quantity,trade_price
2026-11-21,KFINTECH,BLOCK,GENERAL ATLANTIC SINGAPORE FUND PTE LTD,SELL,12000000,1045.50
```
