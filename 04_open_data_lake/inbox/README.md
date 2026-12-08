# Pillar 4 Open Data Lake — Manual Inbox Drop Guide

This folder serves as the clean local fallback when public government or exchange portals rate-limit, block automated scrapes, or require manual CSV/JSON exports.

## Weekly Manual-Drop Workflow & Rules

1. **Copy, Never Edit `_TEMPLATE_*` In Place:** Pick the matching subfolder below (`dgtr_cases/`, `bis_qco/`, `dgcis_monthly/`, `customs_boe/`, `parivesh_ec/`, `spcb_cto/`, `cppp_gem/`, `counterparty_health/`, `bulk_block_deals/`, `lockin_schedules/`, `index_rebalances/`, `board_meetings/`, `demand_telemetry/`) and copy `_TEMPLATE_<folder>.csv` to a **dated filename** (for example, `2026-11-26_customs_boe.csv`).
2. **Template-Skip Guard:** Pillar 4 (`iter_inbox_files`) automatically ignores any filename starting with `_` or `.` (so `_TEMPLATE_*.csv`, `.gitkeep`, and `README.md` are never ingested).
3. **Formatting:** Always save CSVs as **UTF-8** using ISO dates (`YYYY-MM-DD`).
4. **Root Exchange Fallbacks:** Step 1 exchange fallback files drop directly into `04_open_data_lake/inbox/`:
   - `EQUITY_L.csv` (NSE Equity Master)
   - `sec_bhavdata_full_DDMMYYYY.csv` (NSE Full Bhavcopy + Delivery)
   - `ind_close_all_DDMMYYYY.csv` (NSE Index EOD)
   - `bse_announcements_*.json` / `bse_announcements_*.csv` (BSE Corporate Announcements)
5. **Run Ingestion:** Execute `python -m open_data_lake` (or `--datasets <id>`) to merge drops into `04_open_data_lake/store/`.
