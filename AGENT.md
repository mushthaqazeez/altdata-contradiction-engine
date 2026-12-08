# AGENT.md — Event-Driven Alt-Data & Market Contradiction Engine (NSE/BSE)

> **Operating Mandate:** Build and maintain a strictly decoupled, zero-hallucination quantitative research engine that identifies mispricings across all 5 price-forcing Indian equity catalyst types by testing verified market expectations against open-source physical alternative data. Operate from first principles: never guess, never silently mock live data, and turn silent assumptions into loud schema validation errors.

---

## 1. Architecture: One-Way 4-Pillar DAG (Zero Cross-Pillar Imports)

Data flows strictly downstream: **`Pillar 4 -> Pillar 1 -> Pillar 2 -> Pillar 3`**.

```text
d:\Alt_Data_strat v2\
├── run_pipeline.py               # Thin DAG orchestrator (--pillar 4|1|2|3|all, --smoke-test, --doctor, --preflight)
├── doctor.py                     # Read-only 6-check pre-flight diagnostic (imports contracts + stdlib/pydantic/yaml/httpx/rich ONLY)
├── 00_contracts/contracts/       # Shared Pydantic V2 immutable contracts, canonical paths, atomic TypeAdapter I/O
├── 04_open_data_lake/            # [Pillar 4] open_data_lake — Live + inbox/ updaters -> store/*.parquet + catalog.json
├── 01_catalyst_registry/         # [Pillar 1] catalyst_registry — Forcing events -> workspace_state/catalysts/active.json
├── 02_market_expectations/       # [Pillar 2] market_expectations — Positioning + review cards -> expectations/active.json
├── 03_contradiction_engine/      # [Pillar 3] contradiction_engine — Evaluators, replay, desk brief, diff & journal
├── workspace_state/              # Atomic handoff artifacts (catalysts/, expectations/, contradictions/)
└── tests/                        # Unit, contract, AST boundary, DAG smoke, 5-slice, replay, brief, journal & doctor tests
```

### Hard Boundary Laws (Enforced by `tests/test_architecture_boundaries.py`)

- **Zero Cross-Pillar Imports:** Pillars `01`, `02`, `03`, and `04` MUST NEVER import Python code from one another or read each other's internal `config/` folders. Every pillar may import ONLY from `contracts` (`00_contracts/`) and approved third-party/stdlib packages.
- **Data-Only Communication:** All inter-pillar handoffs happen strictly through atomic `.tmp` + `os.replace` JSON/Parquet files validated against `00_contracts/` and resolved via `04_open_data_lake/store/catalog.json`.
- **Root Orchestrator Isolation:** `run_pipeline.py` and `doctor.py` MUST NEVER import internal business logic from Pillars 1–4.
- **Externalized Configs:** Never hardcode evaluation thresholds inside Python evaluators. All thresholds live in `03_contradiction_engine/config/*.json` (`regulatory_thresholds.json`, `capex_thresholds.json`, `tender_thresholds.json`, `lockin_thresholds.json`, `earnings_thresholds.json`, and `desk_brief_rules.json`) and load via `contradiction_engine/thresholds.py`.

---

## 2. Non-Negotiable Domain & Engineering Guardrails

- **Zero-Hallucination Gate (`00_contracts` + Pillar 2):**
  - `MarketExpectation` cannot set `ready_for_contradiction_test=True` if all `AssumptionClaim` items are `UNVERIFIED_DRAFT` or if `needs_reverification=True` (catalyst drift).
  - Automated drafting and IDE prompt exports (`DRAFT_<CATALYST_ID>.md`) MUST ONLY emit `VerificationStatus.UNVERIFIED_DRAFT`. Promotion to `VERIFIED_HUMAN` or `VERIFIED_FILING` requires explicit human review.
- **Priced-In Microstructure Block (`00_contracts` + Pillars 2 & 3):**
  - `MarketPositioningSnapshot` computes 15-day sector-relative return (`alpha_15d_pct`) and 5-day smoothed delivery quantity Robust MAD Z-score (`dar_zscore`, 60d trailing baseline).
  - `alpha_15d_pct > 7.0` MUST set `already_priced_in=True`, flag `"PRICED_IN_ALPHA_GT_7PCT"`, and block `HIGH_CONVICTION_LONG` / `WATCHLIST_LONG` (forcing `AVOID_PRICED_IN` or trap).
- **No Silent Mocks or Calibrated Fallbacks in Live Mode:**
  - `Smoke*` / `Seed*` fixtures run ONLY under `--smoke-test`.
  - Live updaters fetch real public portals and fall back cleanly to `04_open_data_lake/inbox/` drops. Missing live telemetry MUST emit explicit missing-data flags (e.g., `"DEMAND_TELEMETRY_MISSING"`, `"UNAVAILABLE_NEEDS_IEC_BOE"`) rather than fabricating values.
- **Inbox Template-Skip Hygiene:**
  - Every Pillar 4 inbox reader MUST use `iter_inbox_files(...)` in `open_data_lake/updaters/base.py`, skipping `_TEMPLATE_*.csv`, dotfiles, and `README.md`. User drops must use UTF-8 CSV with ISO `YYYY-MM-DD` dates.
- **Bi-Temporal Anti-Leakage (Replay Engine):**
  - Replay runs (`03_contradiction_engine/replay_cases/`) MUST NEVER touch `workspace_state/` or `04_open_data_lake/store/`.
  - Enforce strict publication lags (`dgcis_lag_days=45`, `boe_lag_days=10`), mask future regulatory/LoA/block-deal mutations (`date > eval_date`), and grade forward returns strictly from `t_eval + 1` trading day.
- **Human-vs-Machine Ownership Split:**
  - Pillar 2 `draft`/`compile` refreshes ONLY read-only Markdown context below `---` in `review_cards/*.md` (never clobbering YAML assumptions or notes).
  - Pillar 3 MTM refreshes and brief exports NEVER overwrite human fill prices, weights, exit reasons, or notes in `trade_ledger.json`.

---

## 3. The 5 Catalyst Vertical Slices (Summary Reference)

| Catalyst Type | Pillar 4 Datasets & Inbox Folders | Mandatory Physical Hygiene Rule | Primary Contradiction Regimes (Pillar 3) |
| --- | --- | --- | --- |
| `REGULATORY_QCO_ADD` | `hs_equity_mapping`, `dgtr_trade_remedies` (`dgtr_cases/`), `bis_qco_registry` (`bis_qco/`), `customs_import_flows` (`dgcis_monthly/`, `customs_boe/`) | Track QCO `DEFERRED`/`RESCINDED` states explicitly; apply `04_open_data_lake/config/hs_code_alias_map.json` + unit normalization (`KGS` -> `MTS`); filter exposure `< 5%`. | QCO Deferment Trap; Pre-Deadline Front-Loading (`M_stockpile >= 2.0`); Third-Country Rerouting (`R_reroute >= 0.45`) / Duty Absorption (`<= -12%`); Post-Stockpile Dry-Up Inflection (`Z_dryup <= -1.5`). |
| `CAPEX_COMMISSIONING` | `capex_project_mapping`, `parivesh_ec_clearances` (`parivesh_ec/`), `spcb_cto_clearances` (`spcb_cto/`), `customs_import_flows` (`customs_boe/`) | Machinery/feedstock Z-scores MUST filter `granularity == "DAILY_BOE"` + `importer_iec` (never pool `MONTHLY_DGCIS`). Respect `requires_ec_clearance` (`False` for EMS). | Phantom Capex / Slippage Trap (`S_slip >= 3m` or missing machinery); Post-COD Depreciation Cliff (`CWIP >= 25%` + weak feedstock); Silent CTO + Verified Ramp (`M_rev >= 12%`). |
| `GOVT_TENDER_AWARD` | `tender_entity_mapping`, `counterparty_payment_health` (`counterparty_health/`), `cppp_gem_bid_sheets` (`cppp_gem/`), `exchange_announcements` | Deflate gross JV order values by `company_jv_share_pct`; preserve distinct `bid_open_date` vs. `loa_date` for PIT safety. | Cancellation/Retender Shock; Winner's Curse (`S_L1_L2 >= 8%`) / ALB-APSD Undercut (`>= 12%`); Stressed Counterparty Working-Capital Trap (`>= 150d` receivables); Silent Disciplined L1 Inflection (`<= 4` bidders, PVC). |
| `SUPPLY_LOCKIN_EXPIRY` | `nse_bulk_block_deals` (`bulk_block_deals/`), `supply_lockin_calendar` (`lockin_schedules/`), `index_rebalance_events` (`index_rebalances/`), `nse_bhavcopy_delivery` | Strip intraday HFT/prop wash deals (`HFT_PROP_DESK` or `abs(net_qty)/gross_qty < 0.20`); measure `D_supply` against 20d median delivery turnover. | Unpriced Forced PE Liquidation (`F_sell >= 70`, `D_supply >= 5d`); Crowded Index Front-Run Exit (`alpha_15d > 7%`, `DAR_Z < 0.5`); Phantom Overhang False Panic; Clean Block Clearance Snapback (`A_inst >= 0.60`, discount `<= 4%`). |
| `EARNINGS_PRINT` | `earnings_universe_specs`, `nse_board_meetings` (`board_meetings/`), `demand_pricing_telemetry` (`demand_telemetry/`), `customs_import_flows` | Exclude BFSI/NBFC/IT/Insurance/AMC; hybrid `T-35` confirmed + historical anchors; strict IEC isolation on FIFO-lagged BOM CIF; hard-cap fresh longs inside `BINARY_EVENT_HOLD` (`T <= 1d`). | BOM Margin Squeeze Trap (`Delta_GMS < -4%`); UEEF Promotional Erosion Trap (`Delta_UEEF >= +3%`); Stealth Volume + Margin Inflection (`Z_demand >= 1.5`, `Pi_eff >= 1.2`); Crowded Chase (`AVOID_PRICED_IN`). |

---

## 4. Portfolio Aggregation, Brief Diff & Journal Rules (`03_contradiction_engine/`)

- **Conflict Netting:** Long + Active Trap on the same ticker -> `CONFLICTED_VETO` (`0%` weight). Long + Crowded -> `CROWDED_WATCHLIST` (`0%` weight). Reinforcing Longs across 2+ `CatalystType`s -> `+6.0` `CONFLUENCE_BOOST`.
- **Sizing & Caps (`03_contradiction_engine/config/desk_brief_rules.json`):**
  - Tier 1 Core (`8%`, `S_desk >= 78`), Tier 2 Starter (`4%`, `S_desk >= 65`); halved to `4%` cap if 20d median turnover `< ₹5 Cr`.
  - Simultaneous iterative caps of `20%` per `sector_index` and `12%` per shared 6-digit `hs_code`. Realized volatility is informational only (never inverse-ATR sizing).
- **Watchdogs & Attribution:**
  - Every brief export persists dated `DESK_EXECUTION_BRIEF_<YYYY_MM_DD>.json` + `.md`, updates `latest_brief.json` + `latest_brief.md`, embeds Brief-over-Brief Diff, and surfaces `[OPEN POSITION VETO ALERT]` and `[OPEN POSITION TIME-STOP]` (`> 15` calendar days past `primary_forcing_date`).
  - Live Long attribution and opt-in Shadow Trap avoided-drawdown accuracy are strictly partitioned in `journal report`.

---

## 5. Canonical CLI Commands (Run Inside `.venv`)

```powershell
# Pre-flight health check (read-only: exit 0=PASS, 2=WARN, 1=FAIL)
python run_pipeline.py --doctor
python run_pipeline.py --doctor --strict --with-tests --with-network
python run_pipeline.py --doctor --json

# End-to-end smoke test (must ALWAYS exit 0)
python run_pipeline.py --pillar all --smoke-test

# Standard weekly live execution runbook
python -m open_data_lake                                # Refresh Pillar 4 + ingest inbox/ drops
python -m catalyst_registry                             # Detect forcing events across all 5 slices
python -m market_expectations draft                     # Sync zero-clobber YAML review cards
python -m market_expectations review                    # 2-minute human verification triage CLI
python -m contradiction_engine                          # Evaluate signals + export latest_brief.md (with Diff & Alerts)

# Optional full unattended DAG with pre-flight safety gate
python run_pipeline.py --pillar all --preflight

# Bi-temporal replay & 12-case OAT threshold sensitivity sweep
python -m contradiction_engine replay --seed-fixtures
python -m contradiction_engine replay --all --sweep --export-report
python -m contradiction_engine replay --build-case <slug>

# Trade journal & 5-slice attribution
python -m contradiction_engine journal log --ticker <TICKER> --price <P>
python -m contradiction_engine journal snapshot-traps
python -m contradiction_engine journal status
python -m contradiction_engine journal close <ID_OR_TICKER> --price <P> --reason <REASON>
python -m contradiction_engine journal report --export
```

---

## 6. Definition of Done (Mandatory Before Completing Any Task)

1. All tests pass (`pytest -v`), explicitly including `tests/test_architecture_boundaries.py`.
2. `python run_pipeline.py --pillar all --smoke-test` exits `0` and produces valid `workspace_state/contradictions/briefs/latest_brief.md`.
3. `python run_pipeline.py --doctor` returns zero `FAIL` findings (exit code `0`, or `2` if non-blocking `WARN`s are present).
4. Any new schema field in `00_contracts/` is backward-compatible with defaults; any new Pillar 3 parameter is externalized to `03_contradiction_engine/config/*.json`; any new Pillar 4 inbox folder includes `_TEMPLATE_<folder>.csv` and `README.md`.
