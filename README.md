# Event-Driven Alt-Data & Market Contradiction Engine (NSE/BSE)

A modular quantitative research platform for Indian equities that tests prevailing market expectations around price-forcing corporate and regulatory events against open-source alternative data.

## Architecture Overview

- **`00_contracts/` (`contracts`)**: Immutable Pydantic V2 schemas (`ContractBase`), canonical store/workspace paths, and atomic `.tmp` + `os.replace` JSON I/O.
- **`04_open_data_lake/` (`open_data_lake`)**: Pillar 4 — Manages open-source alternative datasets (customs BoE, port/vessel throughput, power/factory telemetry, market price/volume snapshots), computes SHA-256 checksums, and writes `store/catalog.json`.
- **`01_catalyst_registry/` (`catalyst_registry`)**: Pillar 1 — Ingests price-forcing corporate and regulatory events (earnings prints, DGTR/BIS QCO & anti-dumping duties, capex commissioning, government tenders, supply lock-in expiries) into `workspace_state/catalysts/active.json`.
- **`02_market_expectations/` (`market_expectations`)**: Pillar 2 — Extracts verifiable market assumptions and pre-event positioning (`alpha_15d_pct`, `dar_zscore`) into `workspace_state/expectations/active.json`.
- **`03_contradiction_engine/` (`contradiction_engine`)**: Pillar 3 — Checks data freshness, computes Robust MAD Z-scores (`0.6745 * (x - med) / (mad + eps)`), enforces priced-in and verification guardrails, and writes `workspace_state/contradictions/signals.json`.

## Setup

```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux/macOS
source .venv/bin/activate

pip install -e ".[dev]"
```

## CLI Usage

Run the full 4-pillar DAG in deterministic smoke-test mode:

```bash
python run_pipeline.py --pillar all --smoke-test
```

Run an individual pillar standalone:

```bash
python -m open_data_lake --smoke-test
python -m catalyst_registry --smoke-test
python -m market_expectations --smoke-test
python -m contradiction_engine --smoke-test
```

## Running Tests

```bash
pytest -v
```
