"""Deterministic tests for Step 3: Pillar 2 Human-in-the-Loop Verification Workflow."""

from __future__ import annotations

import hashlib
import io
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import pytest
from rich.console import Console

from contracts import (
    CatalystEvent,
    CatalystType,
    DataCatalog,
    DatasetManifest,
    DateConfidence,
    EarningsPayload,
    MarketExpectation,
    RegulatoryPayload,
    VerificationStatus,
    read_model_list,
    write_model_atomic,
    write_model_list_atomic,
)
from market_expectations.engine import MarketExpectationsEngine
from market_expectations.review_cards import parse_review_card, write_review_card_atomic
from market_expectations.review_cli import TriageTier, build_sorted_triage_queue


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _seed_live_lake(
    store_dir: Path,
    now_utc: datetime,
    ticker_specs: dict[str, dict[str, float]],
    filings: list[dict[str, object]] | None = None,
) -> None:
    """Seed equity_master, bhavcopy (30 trading days), index_eod, and exchange_announcements."""
    store_dir.mkdir(parents=True, exist_ok=True)
    start_day = date(2026, 9, 1)
    trading_days: list[date] = []
    cur = start_day
    while len(trading_days) < 30:
        if cur.weekday() < 5:
            trading_days.append(cur)
        cur += timedelta(days=1)

    eq_rows = [
        {
            "ticker": ticker,
            "company_name": f"{ticker} Limited",
            "series": "EQ",
            "isin": f"INE000A0{i:04d}",
            "bse_scrip_code": f"500{i:03d}",
            "sector_index": "NIFTY 50",
            "iec_codes": [],
        }
        for i, ticker in enumerate(ticker_specs.keys(), start=1)
    ]
    pl.DataFrame(eq_rows).write_parquet(store_dir / "equity_master.parquet")

    bhav_rows = []
    for ticker, spec in ticker_specs.items():
        # Index rises +0%; stock final day price set so alpha_15d_pct matches target_alpha
        end_price = 100.0 * (1.0 + spec["target_alpha"] / 100.0)
        dq_last5 = spec["dq_last5"]
        for i, td in enumerate(trading_days):
            close_p = 100.0 if i < len(trading_days) - 1 else end_price
            dq = int(dq_last5) if i >= len(trading_days) - 5 else [90, 100, 110][i % 3]
            bhav_rows.append(
                {
                    "trade_date": td,
                    "ticker": ticker,
                    "series": "EQ",
                    "open_price": close_p,
                    "high_price": close_p,
                    "low_price": close_p,
                    "close_price": close_p,
                    "prev_close": close_p,
                    "total_traded_qty": 10000,
                    "turnover_lacs": 100.0,
                    "delivery_qty": dq,
                    "delivery_pct": 50.0,
                }
            )
    pl.DataFrame(bhav_rows).write_parquet(store_dir / "nse_bhavcopy_delivery.parquet")

    index_rows = [
        {"trade_date": td, "index_name": "NIFTY 50", "close_value": 24000.0, "pct_change": 0.0}
        for td in trading_days
    ]
    pl.DataFrame(index_rows).write_parquet(store_dir / "nse_index_eod.parquet")

    ann_schema = {
        "announcement_id": pl.Utf8,
        "published_at_utc": pl.Datetime("us", "UTC"),
        "bse_scrip_code": pl.Utf8,
        "ticker": pl.Utf8,
        "isin": pl.Utf8,
        "company_name": pl.Utf8,
        "category": pl.Utf8,
        "subcategory": pl.Utf8,
        "headline": pl.Utf8,
        "pdf_url": pl.Utf8,
    }
    ann_df = pl.DataFrame(filings or [], schema=ann_schema)
    ann_df.write_parquet(store_dir / "exchange_announcements.parquet")

    manifests = {}
    for ds_id, rel, ttl, count in [
        ("equity_master", "equity_master.parquet", 168, len(eq_rows)),
        ("nse_bhavcopy_delivery", "nse_bhavcopy_delivery.parquet", 36, len(bhav_rows)),
        ("nse_index_eod", "nse_index_eod.parquet", 36, len(index_rows)),
        ("exchange_announcements", "exchange_announcements.parquet", 24, ann_df.height),
    ]:
        p = store_dir / rel
        manifests[ds_id] = DatasetManifest(
            dataset_id=ds_id,
            source_name="STEP3_TEST",
            file_format="parquet",
            relative_path=rel,
            last_updated_utc=now_utc,
            freshness_ttl_hours=ttl,
            row_count=count,
            sha256_checksum=_sha256_file(p),
        )
    write_model_atomic(
        store_dir / "catalog.json",
        DataCatalog(generated_at_utc=now_utc, datasets=manifests),
        DataCatalog,
    )


def _make_reg_event(
    catalyst_id: str,
    ticker: str,
    forcing_date: date,
    measure_status: str = "ACTIVE",
) -> CatalystEvent:
    return CatalystEvent(
        catalyst_id=catalyst_id,
        ticker=ticker,
        exchange="NSE",
        isin="INE183A01024",
        catalyst_type=CatalystType.REGULATORY_QCO_ADD,
        forcing_date=forcing_date,
        date_confidence=DateConfidence.REGULATORY_GAZETTE,
        title=f"QCO Action for {ticker}",
        source_dataset_id="bis_qco_registry",
        source_url="https://www.bis.gov.in/qco-test",
        payload=RegulatoryPayload(
            authority="BIS",
            measure_type="QCO",
            hs_codes=["39041090"],
            enforcement_date=forcing_date,
            regulatory_stage="QCO_DEFERRED" if measure_status == "DEFERRED" else "QCO_ENFORCED",
            measure_status=measure_status,  # type: ignore[arg-type]
            revenue_exposure_pct=60.0,
            target_countries=["CHINA PR"],
        ),
    )


def test_zero_clobber_idempotency_and_context_refresh(tmp_path: Path) -> None:
    store_dir = tmp_path / "store"
    state_dir = tmp_path / "workspace_state"
    now_utc = datetime(2026, 10, 15, 12, 0, tzinfo=timezone.utc)

    _seed_live_lake(
        store_dir,
        now_utc,
        {"FINPIPE": {"target_alpha": 1.8, "dq_last5": 150}},
        filings=[
            {
                "announcement_id": "ANN-1",
                "published_at_utc": now_utc - timedelta(days=1),
                "bse_scrip_code": "500001",
                "ticker": "FINPIPE",
                "isin": "INE183A01024",
                "company_name": "FINPIPE Limited",
                "category": "Update",
                "subcategory": None,
                "headline": "Initial Filing Headline",
                "pdf_url": "https://www.bseindia.com/ann1.pdf",
            }
        ],
    )
    event = _make_reg_event("CAT-FINPIPE-01", "FINPIPE", date(2026, 12, 5))
    write_model_list_atomic(state_dir / "catalysts" / "active.json", [event], CatalystEvent)

    engine = MarketExpectationsEngine(store_dir=store_dir, state_dir=state_dir)
    engine.draft(now_utc=now_utc)

    card_path = state_dir / "expectations" / "review_cards" / "CAT-FINPIPE-01.md"
    assert card_path.exists()
    fm1, body1 = parse_review_card(card_path)
    assert fm1.assumptions[0].verification_status == VerificationStatus.UNVERIFIED_DRAFT
    assert "Initial Filing Headline" in body1

    # Human edits YAML claim to VERIFIED_HUMAN with custom value and notes
    edited_claim = fm1.assumptions[0].model_copy(
        update={
            "market_expected_value": 14.5,
            "verification_status": VerificationStatus.VERIFIED_HUMAN,
            "narrative_statement": "Human verified margin assumption.",
        }
    )
    edited_fm = fm1.model_copy(update={"assumptions": [edited_claim], "notes": "Analyst verified Q3"})
    write_review_card_atomic(card_path, edited_fm, body1)

    # Refresh lake with new positioning (+3.2% alpha) and a new filing headline, then re-run draft
    _seed_live_lake(
        store_dir,
        now_utc,
        {"FINPIPE": {"target_alpha": 3.2, "dq_last5": 180}},
        filings=[
            {
                "announcement_id": "ANN-2",
                "published_at_utc": now_utc,
                "bse_scrip_code": "500001",
                "ticker": "FINPIPE",
                "isin": "INE183A01024",
                "company_name": "FINPIPE Limited",
                "category": "Update",
                "subcategory": None,
                "headline": "Refreshed Filing Headline",
                "pdf_url": "https://www.bseindia.com/ann2.pdf",
            }
        ],
    )
    engine.draft(now_utc=now_utc)

    fm2, body2 = parse_review_card(card_path)
    assert fm2.assumptions == [edited_claim]
    assert fm2.notes == "Analyst verified Q3"
    assert fm2.needs_reverification is False
    assert "Refreshed Filing Headline" in body2
    assert "+3.20%" in body2


def test_catalyst_drift_triggers_reverification_and_blocks_compile(tmp_path: Path) -> None:
    store_dir = tmp_path / "store"
    state_dir = tmp_path / "workspace_state"
    now_utc = datetime(2026, 10, 15, 12, 0, tzinfo=timezone.utc)
    _seed_live_lake(store_dir, now_utc, {"JINDALSTEL": {"target_alpha": 2.0, "dq_last5": 160}})

    event_v1 = _make_reg_event("CAT-JINDAL-01", "JINDALSTEL", date(2026, 12, 15), measure_status="ACTIVE")
    write_model_list_atomic(state_dir / "catalysts" / "active.json", [event_v1], CatalystEvent)

    engine = MarketExpectationsEngine(store_dir=store_dir, state_dir=state_dir)
    engine.draft(now_utc=now_utc)

    card_path = state_dir / "expectations" / "review_cards" / "CAT-JINDAL-01.md"
    fm, body = parse_review_card(card_path)
    verified_claim = fm.assumptions[0].model_copy(update={"verification_status": VerificationStatus.VERIFIED_HUMAN})
    write_review_card_atomic(card_path, fm.model_copy(update={"assumptions": [verified_claim]}), body)

    # Confirm compile succeeds as ready=True before drift
    compiled_v1 = engine.compile(now_utc=now_utc, console=Console(file=io.StringIO()))
    assert compiled_v1[0].ready_for_contradiction_test is True

    # Upstream catalyst mutates (measure_status flipped to DEFERRED & date shifted)
    event_v2 = _make_reg_event("CAT-JINDAL-01", "JINDALSTEL", date(2027, 3, 15), measure_status="DEFERRED")
    write_model_list_atomic(state_dir / "catalysts" / "active.json", [event_v2], CatalystEvent)

    engine.draft(now_utc=now_utc)
    fm_drifted, body_drifted = parse_review_card(card_path)
    assert fm_drifted.needs_reverification is True
    assert "Catalyst Drift Detected" in body_drifted

    compiled_v2 = engine.compile(now_utc=now_utc, console=Console(file=io.StringIO()))
    assert compiled_v2[0].ready_for_contradiction_test is False


def test_triage_queue_priority_sorting_and_verified_filtering(tmp_path: Path) -> None:
    store_dir = tmp_path / "store"
    state_dir = tmp_path / "workspace_state"
    now_utc = datetime(2026, 10, 15, 12, 0, tzinfo=timezone.utc)

    _seed_live_lake(
        store_dir,
        now_utc,
        {
            "PRICED": {"target_alpha": 9.5, "dq_last5": 250},
            "LOWDAR": {"target_alpha": 1.5, "dq_last5": 110},
            "HIGHDAR": {"target_alpha": 1.5, "dq_last5": 220},
            "DEFER": {"target_alpha": 8.0, "dq_last5": 90},
            "VERIF": {"target_alpha": 2.0, "dq_last5": 200},
        },
    )
    events = [
        _make_reg_event("CAT-PRICED", "PRICED", date(2026, 12, 1)),
        _make_reg_event("CAT-LOWDAR", "LOWDAR", date(2026, 12, 1)),
        _make_reg_event("CAT-HIGHDAR", "HIGHDAR", date(2026, 12, 10)),
        _make_reg_event("CAT-DEFER", "DEFER", date(2026, 12, 20), measure_status="DEFERRED"),
        _make_reg_event("CAT-VERIF", "VERIF", date(2026, 12, 2)),
    ]
    write_model_list_atomic(state_dir / "catalysts" / "active.json", events, CatalystEvent)

    engine = MarketExpectationsEngine(store_dir=store_dir, state_dir=state_dir)
    engine.draft(now_utc=now_utc)

    # Mark VERIF card as VERIFIED_HUMAN
    verif_card = state_dir / "expectations" / "review_cards" / "CAT-VERIF.md"
    fm_v, body_v = parse_review_card(verif_card)
    write_review_card_atomic(
        verif_card,
        fm_v.model_copy(
            update={"assumptions": [fm_v.assumptions[0].model_copy(update={"verification_status": VerificationStatus.VERIFIED_HUMAN})]}
        ),
        body_v,
    )

    items = engine.draft(now_utc=now_utc)
    queue_default = build_sorted_triage_queue(items, show_all=False)
    assert [i.event.ticker for i in queue_default] == ["DEFER", "HIGHDAR", "LOWDAR", "PRICED"]
    assert queue_default[0].tier == TriageTier.URGENT_DRIFT
    assert queue_default[1].tier == TriageTier.ACTIONABLE
    assert queue_default[2].tier == TriageTier.ACTIONABLE
    assert queue_default[3].tier == TriageTier.PRICED_IN

    queue_all = build_sorted_triage_queue(items, show_all=True)
    assert [i.event.ticker for i in queue_all] == ["DEFER", "HIGHDAR", "LOWDAR", "PRICED", "VERIF"]
    assert queue_all[-1].tier == TriageTier.VERIFIED


def test_interactive_review_cli_and_prompt_export_guardrail(tmp_path: Path) -> None:
    store_dir = tmp_path / "store"
    state_dir = tmp_path / "workspace_state"
    now_utc = datetime(2026, 10, 15, 12, 0, tzinfo=timezone.utc)

    _seed_live_lake(
        store_dir,
        now_utc,
        {"BORORENEW": {"target_alpha": 1.2, "dq_last5": 200}},
        filings=[
            {
                "announcement_id": "ANN-BORO-1",
                "published_at_utc": now_utc,
                "bse_scrip_code": "502219",
                "ticker": "BORORENEW",
                "isin": "INE000A00001",
                "company_name": "BORORENEW Limited",
                "category": "Announcement",
                "subcategory": None,
                "headline": "Solar Glass Capacity & ADD Filing",
                "pdf_url": "https://www.bseindia.com/boro.pdf",
            }
        ],
    )
    event = _make_reg_event("CAT-BORO-01", "BORORENEW", date(2026, 12, 15))
    write_model_list_atomic(state_dir / "catalysts" / "active.json", [event], CatalystEvent)

    # Scripted interactive session:
    # 1. 'd' on 1-claim card (must refuse)
    # 2. 'p' export IDE prompt
    # 3. 'e' edit numeric value -> 18.5, direction -> BULLISH, narrative -> keep, source -> append
    # 4. '+' add second claim -> metric, val, unit, dir, narrative, sources, verify Y
    # 5. 'a' approve all claims as VERIFIED_HUMAN (choice 'all', 'h') -> advances card
    # Wait: after approving card 1, loop finishes naturally since only 1 card is in queue!
    scripted_inputs = iter(
        [
            "d",
            "p",
            "e",
            "18.5",
            "BULLISH",
            "",
            "https://www.dgtr.gov.in/boro-final",
            "+",
            "capacity_utilization_pct",
            "82.0",
            "pct",
            "BULLISH",
            "Domestic glass lines running near peak utilization.",
            "https://www.bseindia.com/boro.pdf",
            "y",
            "a",
            "all",
            "h",
        ]
    )

    output_buf = io.StringIO()
    test_console = Console(file=output_buf, force_terminal=False)
    engine = MarketExpectationsEngine(store_dir=store_dir, state_dir=state_dir)
    compiled = engine.review(
        console=test_console,
        input_fn=lambda _prompt: next(scripted_inputs),
        now_utc=now_utc,
    )

    assert compiled is not None
    assert len(compiled) == 1
    assert compiled[0].ready_for_contradiction_test is True
    assert compiled[0].expectation_id == "EXP_CAT-BORO-01"

    card_path = state_dir / "expectations" / "review_cards" / "CAT-BORO-01.md"
    fm, _ = parse_review_card(card_path)
    assert len(fm.assumptions) == 2
    assert fm.assumptions[0].market_expected_value == 18.5
    assert "https://www.dgtr.gov.in/boro-final" in fm.assumptions[0].sources
    assert fm.assumptions[1].claim_id == "CLM_BORORENEW_02"
    assert all(c.verification_status == VerificationStatus.VERIFIED_HUMAN for c in fm.assumptions)

    # Verify exported IDE prompt enforces UNVERIFIED_DRAFT isolation
    prompt_path = state_dir / "expectations" / "draft_prompts" / "DRAFT_CAT-BORO-01.md"
    assert prompt_path.exists()
    prompt_text = prompt_path.read_text(encoding="utf-8")
    assert "UNVERIFIED_DRAFT" in prompt_text
    assert "CAT-BORO-01" in prompt_text
    assert "https://www.bseindia.com/boro.pdf" in prompt_text
    assert str(card_path) in prompt_text
    assert "Cannot delete the last remaining claim" in output_buf.getvalue()


def test_unattended_run_and_insufficient_history_skip(tmp_path: Path) -> None:
    store_dir = tmp_path / "store"
    state_dir = tmp_path / "workspace_state"
    now_utc = datetime(2026, 10, 15, 12, 0, tzinfo=timezone.utc)

    # Seed history ONLY for FINPIPE; MISSINGTICKER has no Bhavcopy rows
    _seed_live_lake(store_dir, now_utc, {"FINPIPE": {"target_alpha": 2.0, "dq_last5": 140}})
    e1 = _make_reg_event("CAT-FINPIPE-1", "FINPIPE", date(2026, 12, 1))
    e2 = CatalystEvent(
        catalyst_id="CAT-MISSING-1",
        ticker="MISSINGTICKER",
        exchange="NSE",
        isin="INE999A01001",
        catalyst_type=CatalystType.EARNINGS_PRINT,
        forcing_date=date(2026, 12, 2),
        date_confidence=DateConfidence.CONFIRMED_EXCHANGE,
        title="Missing History Earnings",
        source_dataset_id="nse_corporate_announcements",
        source_url="https://www.nseindia.com/",
        payload=EarningsPayload(fiscal_quarter="Q3FY27"),
    )
    write_model_list_atomic(state_dir / "catalysts" / "active.json", [e1, e2], CatalystEvent)

    engine = MarketExpectationsEngine(store_dir=store_dir, state_dir=state_dir)
    # Non-interactive unattended run() (draft + compile) must not prompt stdin or crash on MISSINGTICKER
    compiled = engine.run(now_utc=now_utc)
    assert len(compiled) == 1
    assert compiled[0].ticker == "FINPIPE"
    assert compiled[0].ready_for_contradiction_test is False
    assert (state_dir / "expectations" / "review_cards" / "CAT-MISSING-1.md").exists()

    loaded = read_model_list(state_dir / "expectations" / "active.json", MarketExpectation)
    assert len(loaded) == 1
