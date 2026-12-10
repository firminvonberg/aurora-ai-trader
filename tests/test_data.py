from datetime import datetime, timedelta, timezone

import pandas as pd

from aurora.core.types import Bar
from aurora.data.aggregate import resample_bars
from aurora.data.bar_store import BarStore, bars_to_frame
from aurora.data.validation import is_stale, validate_bars

T0 = datetime(2026, 3, 2, 9, 0, tzinfo=timezone.utc)


def bars(n, start=T0, step=1):
    return [Bar(start + timedelta(minutes=step * i), 100 + i, 101 + i, 99 + i, 100.5 + i, 10) for i in range(n)]


def test_store_roundtrip_and_idempotent_upsert():
    s = BarStore()
    s.upsert("MES", "1 min", bars(10))
    s.upsert("MES", "1 min", bars(10))
    df = s.load("MES", "1 min")
    assert len(df) == 10
    assert df.index[0] == pd.Timestamp(T0)
    assert s.last_ts("MES", "1 min") == T0 + timedelta(minutes=9)
    part = s.load("MES", "1 min", start=T0 + timedelta(minutes=5))
    assert len(part) == 5


def test_validation_detects_gap_and_ohlc_error():
    b = bars(10)
    del b[4]  # fehlende Minute
    df = bars_to_frame(b)
    df.iloc[2, df.columns.get_loc("high")] = 50  # high < low
    rep = validate_bars(df, bar_minutes=1)
    assert len(rep.gaps) == 1
    assert rep.ohlc_errors == 1
    assert not rep.ok


def test_session_break_is_not_a_gap():
    b = bars(5) + bars(5, start=T0 + timedelta(hours=16))
    rep = validate_bars(bars_to_frame(b), bar_minutes=1)
    assert rep.gaps == []


def test_clean_data_ok():
    assert validate_bars(bars_to_frame(bars(30)), bar_minutes=1).ok


def test_resample_drops_incomplete_last_bar():
    df = bars_to_frame(bars(12))  # 09:00..09:11 -> 5-Min-Bars 09:00, 09:05 vollständig, 09:10 unvollständig
    out = resample_bars(df, "5min", source_minutes=1)
    assert list(out.index.strftime("%H:%M")) == ["09:00", "09:05"]
    first = out.iloc[0]
    assert first["open"] == 100 and first["close"] == 104.5 and first["high"] == 105 and first["low"] == 99
    assert first["volume"] == 50


def test_is_stale():
    last = T0
    assert not is_stale(last, 5, 2, now=T0 + timedelta(minutes=14))
    assert is_stale(last, 5, 2, now=T0 + timedelta(minutes=16))
