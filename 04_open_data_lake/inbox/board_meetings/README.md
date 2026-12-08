# NSE / BSE Board Meetings & Results Calendar (`board_meetings/`)

- **Source Portal:** NSE Corporate Board Meetings (`https://www.nseindia.com/companies-listing/corporate-filings-board-meetings`) & BSE Filings
- **Drop Naming:** Copy `_TEMPLATE_board_meetings.csv` to e.g. `2026-11-26_board_meetings.csv` (never start with `_`).
- **Formats & Enums:**
  - `meeting_date`, `intimation_date`: `YYYY-MM-DD`.
  - `fiscal_quarter`: e.g., `Q1FY27`, `Q2FY27`, `Q3FY27`, `Q4FY27`.
  - `is_annual_audit`: `true` or `false`.

```csv
ticker,meeting_date,intimation_date,purpose,fiscal_quarter,is_annual_audit,source_url
BLUESTARCO,2026-11-12,2026-11-02,To consider and approve Unaudited Financial Results for Q2FY27,Q2FY27,false,https://www.nseindia.com/api/corporate-board-meetings
```
