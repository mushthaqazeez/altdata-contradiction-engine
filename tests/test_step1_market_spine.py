"""Offline deterministic unit tests for Step 1: Pillar 4 Live Market Spine & Pillar 2 Live Positioning."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx
import polars as pl
import pytest

from contracts import DATA_LAKE_CONFIG_DIR, DataCatalog, read_model
from market_expectations.positioning import (
    InsufficientHistoryError,
    ParquetPositioningCalculator,
    StaleDatasetError,
)
from open_data_lake.http_client import ResilientHttpClient
from open_data_lake.registry import OpenDataLakeRegistry
from open_data_lake.updaters import (
    EquityMasterUpdater,
    ExchangeAnnouncementsUpdater,
    NseBhavcopyDeliveryUpdater,
    NseIndexEodUpdater,
)

EQUITY_L_FIXTURE = """SYMBOL,NAME OF COMPANY, SERIES, DATE OF LISTING, PAID UP VALUE, MARKET LOT, ISIN NUMBER, FACE VALUE
 JINDALSTEL , Jindal Steel & Power Limited , EQ , 29-DEC-1999 , 1 , 1 , INE749A01030 , 1
 FINPIPE , Finolex Industries Limited , EQ , 01-JAN-1995 , 2 , 1 , INE183A01024 , 2
 SMECO , Small Cap SME Ltd , SM , 01-JAN-2023 , 10 , 1000 , INE999A01011 , 10
 TESTBE , Test Trade To Trade Ltd , BE , 01-JAN-2020 , 10 , 1 , INE888A01012 , 10
"""


def _make_bhavcopy_csv(trade_dt: date, jindal_close: float, jindal_deliv: str, finpipe_close: float) -> str:
    dt_str = trade_dt.strftime("%d-%b-%Y")
    return (
        "SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, "
        "CLOSE_PRICE, AVG_PRICE, TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER\n"
        f" JINDALSTEL , EQ , {dt_str} , 900.0 , 905.0 , 920.0 , 895.0 , {jindal_close} , "
        f"{jindal_close} , {jindal_close} , 100000 , 910.0 , 5000 , {jindal_deliv} , 55.2 \n"
        f" FINPIPE , EQ , {dt_str} , 250.0 , 250.0 , 255.0 , 248.0 , {finpipe_close} , "
        f"{finpipe_close} , {finpipe_close} , 50000 , 125.0 , 1200 , - , - \n"
        f" TESTBE , BE , {dt_str} , 100.0 , 100.0 , 101.0 , 99.0 , 100.0 , "
        f"100.0 , 100.0 , 1000 , 1.0 , 10 , 1000 , 100.0 \n"
    )


def _make_index_csv(trade_dt: date, nifty_close: float, metal_close: float | None = None) -> str:
    dt_str = trade_dt.strftime("%d-%m-%Y")
    lines = [
        "Index Name,Index Date,Open Index Value,High Index Value,Low Index Value,Closing Index Value,Points Change,Change(%),Volume,Turnover (Rs. Cr.),P/E,P/B,Div Yield",
        f"Nifty 50,{dt_str},{nifty_close},{nifty_close},{nifty_close},{nifty_close},10.0,0.50,1000,500,22.0,3.5,1.2",
    ]
    if metal_close is not None:
        lines.append(
            f"Nifty Metal,{dt_str},{metal_close},{metal_close},{metal_close},{metal_close},20.0,1.00,500,200,15.0,2.1,1.8"
        )
    return "\n".join(lines) + "\n"


def test_live_updaters_mock_http_and_incremental_dedup(tmp_path: Path) -> None:
    store_dir = tmp_path / "store"
    inbox_dir = tmp_path / "inbox"
    inbox_dir.mkdir(parents=True)

    # Trading days: Nov 23 (Mon), Nov 24 (Tue - holiday 404), Nov 25 (Wed), Nov 26 (Thu)
    d_mon = date(2026, 11, 23)
    d_tue = date(2026, 11, 24)
    d_wed = date(2026, 11, 25)
    d_thu = date(2026, 11, 26)

    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requested_urls.append(url)
        if "EQUITY_L.csv" in url:
            return httpx.Response(200, text=EQUITY_L_FIXTURE)
        if f"sec_bhavdata_full_{d_mon.strftime('%d%m%Y')}.csv" in url:
            return httpx.Response(200, text=_make_bhavcopy_csv(d_mon, 910.0, "40000", 252.0))
        if f"sec_bhavdata_full_{d_tue.strftime('%d%m%Y')}.csv" in url:
            return httpx.Response(404, text="Not Found")
        if f"sec_bhavdata_full_{d_wed.strftime('%d%m%Y')}.csv" in url:
            return httpx.Response(200, text=_make_bhavcopy_csv(d_wed, 920.0, "45000", 254.0))
        if f"sec_bhavdata_full_{d_thu.strftime('%d%m%Y')}.csv" in url:
            return httpx.Response(200, text=_make_bhavcopy_csv(d_thu, 930.0, "50000", 256.0))
        if f"ind_close_all_{d_mon.strftime('%d%m%Y')}.csv" in url:
            return httpx.Response(200, text=_make_index_csv(d_mon, 24000.0, 9000.0))
        if f"ind_close_all_{d_tue.strftime('%d%m%Y')}.csv" in url:
            return httpx.Response(404, text="Not Found")
        if f"ind_close_all_{d_wed.strftime('%d%m%Y')}.csv" in url:
            return httpx.Response(200, text=_make_index_csv(d_wed, 24100.0, 9100.0))
        if f"ind_close_all_{d_thu.strftime('%d%m%Y')}.csv" in url:
            return httpx.Response(200, text=_make_index_csv(d_thu, 24200.0, 9200.0))
        if "AnnSubCategoryGetData" in url:
            return httpx.Response(
                200,
                json={
                    "Table": [
                        {
                            "NEWSID": "NEWS-1001",
                            "NEWS_DT": "2026-11-25 14:30:00",
                            "SCRIP_CD": "532286",
                            "SLONGNAME": "Jindal Steel & Power Limited",
                            "CATEGORYNAME": "Company Update",
                            "SUBCATNAME": "Expansion",
                            "HEADLINE": "Angul Phase-2 Commissioning Update",
                            "ATTACHMENTNAME": "angul_update.pdf",
                        }
                    ]
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    client = ResilientHttpClient(
        pace_range_seconds=(0.0, 0.0),
        backoff_base_seconds=0.0,
        client=httpx.Client(transport=transport),
    )

    updaters = [
        EquityMasterUpdater(http_client=client, inbox_dir=inbox_dir, config_dir=DATA_LAKE_CONFIG_DIR),
        NseBhavcopyDeliveryUpdater(lookback_days=3, http_client=client, inbox_dir=inbox_dir),
        NseIndexEodUpdater(lookback_days=3, http_client=client, inbox_dir=inbox_dir),
        ExchangeAnnouncementsUpdater(ann_days=3, http_client=client, inbox_dir=inbox_dir),
    ]

    now_wed = datetime(2026, 11, 25, 18, 0, tzinfo=timezone.utc)
    registry = OpenDataLakeRegistry(store_dir=store_dir, updaters=updaters)
    catalog_1 = registry.run(now_utc=now_wed)

    assert set(catalog_1.datasets.keys()) == {
        "equity_master",
        "nse_bhavcopy_delivery",
        "nse_index_eod",
        "exchange_announcements",
    }

    # Verify equity_master filtered out SM and enriched JINDALSTEL override
    eq_df = pl.read_parquet(store_dir / "equity_master.parquet")
    assert set(eq_df["ticker"].to_list()) == {"JINDALSTEL", "FINPIPE", "TESTBE"}
    jindal_eq = eq_df.filter(pl.col("ticker") == "JINDALSTEL").row(0, named=True)
    assert jindal_eq["sector_index"] == "NIFTY METAL"
    assert jindal_eq["bse_scrip_code"] == "532286"

    # Verify bhavcopy filtered to EQ only, coerced '-' to null, skipped 404 holiday
    bhav_df = pl.read_parquet(store_dir / "nse_bhavcopy_delivery.parquet")
    assert set(bhav_df["series"].to_list()) == {"EQ"}
    assert bhav_df.height == 4  # 2 EQ tickers x 2 trading days (Mon + Wed)
    fin_row = bhav_df.filter(pl.col("ticker") == "FINPIPE").row(0, named=True)
    assert fin_row["delivery_qty"] is None
    assert fin_row["delivery_pct"] is None

    # Verify announcements enriched via equity_master.parquet
    ann_df = pl.read_parquet(store_dir / "exchange_announcements.parquet")
    assert ann_df.height == 1
    ann_row = ann_df.row(0, named=True)
    assert ann_row["ticker"] == "JINDALSTEL"
    assert ann_row["isin"] == "INE749A01030"
    assert ann_row["pdf_url"].endswith("angul_update.pdf")

    # Second incremental run on Thursday Nov 26: must NOT re-download Mon/Tue/Wed bhavcopy or index
    requested_urls.clear()
    now_thu = datetime(2026, 11, 26, 18, 0, tzinfo=timezone.utc)
    subset_registry = OpenDataLakeRegistry(
        store_dir=store_dir,
        updaters=[
            NseBhavcopyDeliveryUpdater(lookback_days=3, http_client=client, inbox_dir=inbox_dir),
            NseIndexEodUpdater(lookback_days=3, http_client=client, inbox_dir=inbox_dir),
        ],
        datasets=["nse_bhavcopy_delivery", "nse_index_eod"],
    )
    catalog_2 = subset_registry.run(now_utc=now_thu)

    # Subset run preserved unrelated manifests in catalog.json
    assert set(catalog_2.datasets.keys()) == {
        "equity_master",
        "nse_bhavcopy_delivery",
        "nse_index_eod",
        "exchange_announcements",
    }
    assert all("23112026" not in u and "25112026" not in u for u in requested_urls)
    assert any("26112026" in u for u in requested_urls)

    bhav_df_2 = pl.read_parquet(store_dir / "nse_bhavcopy_delivery.parquet")
    assert bhav_df_2.height == 6  # 2 EQ tickers x 3 trading days (Mon, Wed, Thu), no duplicates


def test_inbox_fallback_when_http_fails(tmp_path: Path) -> None:
    store_dir = tmp_path / "store"
    inbox_dir = tmp_path / "inbox"
    inbox_dir.mkdir(parents=True)

    d_thu = date(2026, 11, 26)
    (inbox_dir / "EQUITY_L.csv").write_text(EQUITY_L_FIXTURE, encoding="utf-8")
    (inbox_dir / f"sec_bhavdata_full_{d_thu.strftime('%d%m%Y')}.csv").write_text(
        _make_bhavcopy_csv(d_thu, 950.0, "60000", 260.0),
        encoding="utf-8",
    )
    (inbox_dir / f"ind_close_all_{d_thu.strftime('%d%m%Y')}.csv").write_text(
        _make_index_csv(d_thu, 24500.0, 9300.0),
        encoding="utf-8",
    )
    (inbox_dir / "bse_announcements_sample.json").write_text(
        json.dumps(
            {
                "Table": [
                    {
                        "NEWSID": "INBOX-1",
                        "NEWS_DT": "2026-11-26 10:00:00",
                        "SCRIP_CD": "500940",
                        "SLONGNAME": "Finolex Industries Limited",
                        "CATEGORYNAME": "Result",
                        "HEADLINE": "Inbox Fallback Announcement",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    # Always return 503 to force inbox fallback
    failing_client = ResilientHttpClient(
        max_retries=2,
        backoff_base_seconds=0.0,
        pace_range_seconds=(0.0, 0.0),
        client=httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(503))),
    )
    updaters = [
        EquityMasterUpdater(http_client=failing_client, inbox_dir=inbox_dir, config_dir=DATA_LAKE_CONFIG_DIR),
        NseBhavcopyDeliveryUpdater(lookback_days=1, http_client=failing_client, inbox_dir=inbox_dir),
        NseIndexEodUpdater(lookback_days=1, http_client=failing_client, inbox_dir=inbox_dir),
        ExchangeAnnouncementsUpdater(ann_days=1, http_client=failing_client, inbox_dir=inbox_dir),
    ]
    catalog = OpenDataLakeRegistry(store_dir=store_dir, updaters=updaters).run(
        now_utc=datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc)
    )
    assert catalog.datasets["equity_master"].row_count == 3
    assert catalog.datasets["nse_bhavcopy_delivery"].row_count == 2
    assert catalog.datasets["nse_index_eod"].row_count == 2
    assert catalog.datasets["exchange_announcements"].row_count == 1
    ann = pl.read_parquet(store_dir / "exchange_announcements.parquet").row(0, named=True)
    assert ann["ticker"] == "FINPIPE"


def _seed_positioning_lake(
    store_dir: Path,
    now_utc: datetime,
    num_days: int = 60,
    include_metal_on_t15: bool = True,
    stock_end_price: float = 110.0,
) -> date:
    """Create synthetic 60-trading-day lake for testing ParquetPositioningCalculator math."""
    store_dir.mkdir(parents=True, exist_ok=True)
    start_day = date(2026, 9, 1)
    trading_days: list[date] = []
    cur = start_day
    while len(trading_days) < num_days:
        if cur.weekday() < 5:
            trading_days.append(cur)
        cur += timedelta(days=1)

    # Equity master
    eq_df = pl.DataFrame(
        {
            "ticker": ["JINDALSTEL", "FINPIPE"],
            "company_name": ["Jindal Steel", "Finolex Industries"],
            "series": ["EQ", "EQ"],
            "isin": ["INE749A01030", "INE183A01024"],
            "bse_scrip_code": ["532286", "500940"],
            "sector_index": ["NIFTY METAL", "NIFTY 50"],
            "iec_codes": [[], []],
        }
    )
    eq_df.write_parquet(store_dir / "equity_master.parquet")

    # Delivery qty: first 55 days alternate [90, 100, 110] -> median=100, mad=10; last 5 days = 160
    # Wait: across 60 days (55 around 100 + 5 at 160), let's compute exact median/mad in test dynamically or keep clean:
    # 55 days = 100, 5 days = 200 -> sorted: 55x100, 5x200 -> med=100, abs_dev=[55x0, 5x100] -> mad=0!
    # Use clean spread: cycling [90, 100, 110] for first 55 days, and 160 for last 5 days.
    bhav_rows = []
    index_rows = []
    idx_t15 = num_days - 16
    for i, td in enumerate(trading_days):
        # Stock price: 100.0 up to t-15, then moves cleanly to stock_end_price on final day
        close_p = 100.0 if i < num_days - 1 else stock_end_price
        dq = 160 if i >= num_days - 5 else [90, 100, 110][i % 3]
        if i == num_days - 1:
            dq = 220  # Distinct final-day spike for single_day_dar_zscore check
        bhav_rows.append(
            {
                "trade_date": td,
                "ticker": "JINDALSTEL",
                "series": "EQ",
                "open_price": close_p,
                "high_price": close_p,
                "low_price": close_p,
                "close_price": close_p,
                "prev_close": close_p,
                "total_traded_qty": 1000,
                "turnover_lacs": 10.0,
                "delivery_qty": dq,
                "delivery_pct": 50.0,
            }
        )
        # NIFTY 50 moves +2% (1000 -> 1020); NIFTY METAL moves +5% (1000 -> 1050)
        nifty_p = 1000.0 if i < num_days - 1 else 1020.0
        index_rows.append(
            {"trade_date": td, "index_name": "NIFTY 50", "close_value": nifty_p, "pct_change": 0.0}
        )
        if include_metal_on_t15 or i != idx_t15:
            metal_p = 1000.0 if i < num_days - 1 else 1050.0
            index_rows.append(
                {"trade_date": td, "index_name": "NIFTY METAL", "close_value": metal_p, "pct_change": 0.0}
            )

    pl.DataFrame(bhav_rows).write_parquet(store_dir / "nse_bhavcopy_delivery.parquet")
    pl.DataFrame(index_rows).write_parquet(store_dir / "nse_index_eod.parquet")

    registry = OpenDataLakeRegistry(store_dir=store_dir, updaters=[])
    # Manually write manifests matching the seeded parquet files
    from contracts import DatasetManifest, write_model_atomic
    from open_data_lake.registry import _sha256_file

    manifests = {}
    for ds_id, rel, ttl, rows in [
        ("equity_master", "equity_master.parquet", 168, eq_df.height),
        ("nse_bhavcopy_delivery", "nse_bhavcopy_delivery.parquet", 36, len(bhav_rows)),
        ("nse_index_eod", "nse_index_eod.parquet", 36, len(index_rows)),
    ]:
        p = store_dir / rel
        manifests[ds_id] = DatasetManifest(
            dataset_id=ds_id,
            source_name="TEST_FIXTURE",
            file_format="parquet",
            relative_path=rel,
            last_updated_utc=now_utc,
            freshness_ttl_hours=ttl,
            row_count=rows,
            sha256_checksum=_sha256_file(p),
        )
    write_model_atomic(store_dir / "catalog.json", DataCatalog(generated_at_utc=now_utc, datasets=manifests), DataCatalog)
    return trading_days[-1]


def test_parquet_positioning_calculator_math_fallback_and_guardrails(tmp_path: Path) -> None:
    now_utc = datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc)
    store_dir = tmp_path / "store"
    last_td = _seed_positioning_lake(store_dir, now_utc, num_days=60, include_metal_on_t15=True, stock_end_price=110.0)

    calc = ParquetPositioningCalculator(allow_stale=False)
    snap = calc.compute("JINDALSTEL", store_dir, as_of_date=last_td, now_utc=now_utc)

    # Stock return = +10% (110/100 - 1); NIFTY METAL return = +5% -> alpha = +5.0%
    assert snap.benchmark_index == "NIFTY METAL"
    assert snap.alpha_15d_pct == pytest.approx(5.0, abs=1e-4)
    assert snap.already_priced_in is False

    # Verify exact 5-day smoothed DAR_Z vs single-day DAR_Z
    # Last 5 days: [160, 160, 160, 160, 220] -> mean = 172.0; median of 60d = 100.0; mad = 10.0
    assert snap.dar_zscore == pytest.approx(0.6745 * (172.0 - 100.0) / 10.0, abs=1e-3)
    assert snap.single_day_dar_zscore == pytest.approx(0.6745 * (220.0 - 100.0) / 10.0, abs=1e-3)

    # Priced-in trigger when alpha > 7.0%: stock +15% vs NIFTY METAL +5% -> alpha = +10.0%
    store_high = tmp_path / "store_high"
    last_td_h = _seed_positioning_lake(store_high, now_utc, num_days=60, include_metal_on_t15=True, stock_end_price=115.0)
    snap_high = calc.compute("JINDALSTEL", store_high, as_of_date=last_td_h, now_utc=now_utc)
    assert snap_high.alpha_15d_pct == pytest.approx(10.0, abs=1e-4)
    assert snap_high.already_priced_in is True

    # Fallback to NIFTY 50 if NIFTY METAL is missing on t-15
    store_fb = tmp_path / "store_fb"
    last_td_fb = _seed_positioning_lake(store_fb, now_utc, num_days=60, include_metal_on_t15=False, stock_end_price=110.0)
    snap_fb = calc.compute("JINDALSTEL", store_fb, as_of_date=last_td_fb, now_utc=now_utc)
    assert snap_fb.benchmark_index == "NIFTY 50"
    # Stock +10% vs NIFTY 50 +2% -> alpha = +8.0% -> already_priced_in=True
    assert snap_fb.alpha_15d_pct == pytest.approx(8.0, abs=1e-4)
    assert snap_fb.already_priced_in is True

    # StaleDatasetError enforcement when now_utc exceeds 36h TTL
    with pytest.raises(StaleDatasetError):
        calc.compute("JINDALSTEL", store_dir, as_of_date=last_td, now_utc=now_utc + timedelta(hours=40))

    # --allow-stale override works
    calc_allow = ParquetPositioningCalculator(allow_stale=True)
    snap_stale_ok = calc_allow.compute("JINDALSTEL", store_dir, as_of_date=last_td, now_utc=now_utc + timedelta(hours=40))
    assert snap_stale_ok.alpha_15d_pct == pytest.approx(5.0, abs=1e-4)

    # InsufficientHistoryError when < 25 rows exist
    store_short = tmp_path / "store_short"
    last_td_short = _seed_positioning_lake(store_short, now_utc, num_days=18, include_metal_on_t15=True)
    with pytest.raises(InsufficientHistoryError):
        calc.compute("JINDALSTEL", store_short, as_of_date=last_td_short, now_utc=now_utc)


def test_exchange_announcements_nse_companion_and_bse_empty_graceful_fallback(tmp_path: Path) -> None:
    """BSE empty `{}` falls back cleanly while NSE corporate-announcements normalizes & deduplicates."""
    store_dir = tmp_path / "store"
    inbox_dir = tmp_path / "inbox"
    inbox_dir.mkdir(parents=True)
    seen: list[tuple[str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen.append((url, dict(request.headers)))
        if url.rstrip("/") == "https://www.bseindia.com" or url.rstrip("/") == "https://www.nseindia.com":
            return httpx.Response(200, text="<html>ok</html>")
        if "AnnSubCategoryGetData" in url:
            assert request.headers.get("origin") == "https://www.bseindia.com"
            assert request.headers.get("referer") == "https://www.bseindia.com/"
            return httpx.Response(200, json={})
        if "corporate-announcements" in url:
            return httpx.Response(
                200,
                json=[
                    {
                        "seq_id": "106873434",
                        "symbol": "FINPIPE",
                        "sm_isin": "INE183A01024",
                        "sm_name": "Finolex Industries Limited",
                        "desc": "Outcome of Board Meeting",
                        "attchmntText": "Commercial commissioning update",
                        "attchmntFile": "https://nsearchives.nseindia.com/corporate/finpipe.pdf",
                        "sort_date": "2026-11-27 14:09:06",
                    }
                ],
            )
        return httpx.Response(404)

    client = ResilientHttpClient(
        pace_range_seconds=(0.0, 0.0),
        backoff_base_seconds=0.0,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    updater = ExchangeAnnouncementsUpdater(ann_days=3, chunk_days=7, http_client=client, inbox_dir=inbox_dir)
    now_utc = datetime(2026, 11, 28, 10, 0, tzinfo=timezone.utc)
    out_path, row_cnt = updater.update(store_dir, now_utc)
    assert row_cnt == 1
    df = pl.read_parquet(out_path)
    row = df.row(0, named=True)
    assert row["announcement_id"] == "NSE-106873434"
    assert row["ticker"] == "FINPIPE"
    assert row["isin"] == "INE183A01024"
    assert row["pdf_url"].endswith("finpipe.pdf")
    assert any("bseindia.com" in u for u, _ in seen)
    assert any("nseindia.com/api/corporate-announcements" in u for u, _ in seen)

    # Re-running cleanly deduplicates without inflating row count
    _, row_cnt_2 = updater.update(store_dir, now_utc)
    assert row_cnt_2 == 1


def test_left_tail_backfill_and_full_backfill_flag(tmp_path: Path) -> None:
    """Short existing Bhavcopy/Index Parquets auto-backfill missing historical left-tail + support full_backfill."""
    store_dir = tmp_path / "store"
    inbox_dir = tmp_path / "inbox"
    store_dir.mkdir(parents=True)
    inbox_dir.mkdir(parents=True)

    # Seed existing Parquets with only 2 recent days (Nov 25 & Nov 26)
    d_early = date(2026, 11, 10)
    d_mid = date(2026, 11, 25)
    d_prev = date(2026, 11, 26)
    d_new = date(2026, 11, 27)

    pl.DataFrame(
        [
            {
                "trade_date": d_mid,
                "ticker": "JINDALSTEL",
                "series": "EQ",
                "open_price": 900.0,
                "high_price": 910.0,
                "low_price": 895.0,
                "close_price": 905.0,
                "prev_close": 900.0,
                "total_traded_qty": 100000,
                "turnover_lacs": 900.0,
                "delivery_qty": 40000,
                "delivery_pct": 40.0,
            },
            {
                "trade_date": d_prev,
                "ticker": "JINDALSTEL",
                "series": "EQ",
                "open_price": 905.0,
                "high_price": 920.0,
                "low_price": 900.0,
                "close_price": 915.0,
                "prev_close": 905.0,
                "total_traded_qty": 110000,
                "turnover_lacs": 950.0,
                "delivery_qty": 45000,
                "delivery_pct": 41.0,
            },
        ]
    ).write_parquet(store_dir / "nse_bhavcopy_delivery.parquet")
    pl.DataFrame(
        [
            {"trade_date": d_mid, "index_name": "NIFTY 50", "close_value": 24000.0, "pct_change": 0.2},
            {"trade_date": d_prev, "index_name": "NIFTY 50", "close_value": 24100.0, "pct_change": 0.4},
        ]
    ).write_parquet(store_dir / "nse_index_eod.parquet")

    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requested.append(url)
        for dt, px, idx_val in ((d_early, 880.0, 23800.0), (d_mid, 905.0, 24000.0), (d_prev, 915.0, 24100.0), (d_new, 925.0, 24200.0)):
            slug = dt.strftime("%d%m%Y")
            if f"sec_bhavdata_full_{slug}.csv" in url:
                return httpx.Response(200, text=_make_bhavcopy_csv(dt, px, "42000", 250.0))
            if f"ind_close_all_{slug}.csv" in url:
                return httpx.Response(200, text=_make_index_csv(dt, idx_val, 9100.0))
        return httpx.Response(404)

    client = ResilientHttpClient(
        pace_range_seconds=(0.0, 0.0),
        backoff_base_seconds=0.0,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    now_fri = datetime(2026, 11, 27, 18, 0, tzinfo=timezone.utc)
    bhav_u = NseBhavcopyDeliveryUpdater(lookback_days=20, http_client=client, inbox_dir=inbox_dir)
    idx_u = NseIndexEodUpdater(lookback_days=20, http_client=client, inbox_dir=inbox_dir)
    bhav_u.update(store_dir, now_fri)
    idx_u.update(store_dir, now_fri)

    # Left tail (Nov 10) AND right tail (Nov 27) fetched; existing Nov 25/26 NOT re-downloaded
    assert any("10112026" in u for u in requested)
    assert any("27112026" in u for u in requested)
    assert not any("25112026" in u or "26112026" in u for u in requested)

    bhav_df = pl.read_parquet(store_dir / "nse_bhavcopy_delivery.parquet")
    idx_df = pl.read_parquet(store_dir / "nse_index_eod.parquet")
    assert bhav_df["trade_date"].min() == d_early
    assert bhav_df["trade_date"].max() == d_new
    assert idx_df["trade_date"].min() == d_early
    assert idx_df["trade_date"].max() == d_new

    # full_backfill=True forces re-scan of already-cached dates too
    requested.clear()
    bhav_full = NseBhavcopyDeliveryUpdater(lookback_days=20, http_client=client, inbox_dir=inbox_dir, full_backfill=True)
    bhav_full.update(store_dir, now_fri)
    assert any("25112026" in u for u in requested)


def test_smoke_test_manifest_pruning_and_run_pipeline_store_isolation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Live runs prune leftover smoke manifests/files, and run_pipeline --smoke-test isolates default store_dir."""
    import run_pipeline

    store_dir = tmp_path / "store"
    inbox_dir = tmp_path / "inbox"
    inbox_dir.mkdir(parents=True)
    (inbox_dir / "EQUITY_L.csv").write_text(EQUITY_L_FIXTURE, encoding="utf-8")

    # 1. Run smoke-test into store_dir
    now_utc = datetime(2026, 11, 28, 10, 0, tzinfo=timezone.utc)
    smoke_cat = OpenDataLakeRegistry(store_dir=store_dir, smoke_test=True).run(now_utc=now_utc)
    assert "customs_boe_imports" in smoke_cat.datasets
    assert (store_dir / "dgtr_notifications_feed.json").exists()

    # 2. Run partial live dataset subset -> must prune all dummy smoke manifests & files
    failing_client = ResilientHttpClient(
        max_retries=1,
        backoff_base_seconds=0.0,
        pace_range_seconds=(0.0, 0.0),
        client=httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(503))),
    )
    live_cat = OpenDataLakeRegistry(
        store_dir=store_dir,
        updaters=[EquityMasterUpdater(http_client=failing_client, inbox_dir=inbox_dir, config_dir=DATA_LAKE_CONFIG_DIR)],
        datasets=["equity_master"],
    ).run(now_utc=now_utc)
    assert set(live_cat.datasets.keys()) == {"equity_master"}
    assert not (store_dir / "dgtr_notifications_feed.json").exists()
    assert not (store_dir / "customs_boe_imports.parquet").exists()

    # 3. Verify run_pipeline --pillar all --smoke-test without --store-dir passes an isolated temp store_dir
    seen_store_dirs: list[Path | None] = []

    def _spy(pillar_key: str, smoke_test: bool, store_dir: Path | None = None, state_dir: Path | None = None) -> int:
        seen_store_dirs.append(store_dir)
        return 0

    monkeypatch.setattr(run_pipeline, "run_pillar", _spy)
    assert run_pipeline.main(["--pillar", "all", "--smoke-test"]) == 0
    assert len(seen_store_dirs) == 4
    assert all(p is not None and "alt_data_smoke_store_" in str(p) for p in seen_store_dirs)
