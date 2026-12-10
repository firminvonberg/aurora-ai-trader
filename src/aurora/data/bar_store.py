"""SQLite-Cache für Bars (idempotentes Upsert, Abfrage nach Zeitraum)."""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd

from ..core.types import Bar

SCHEMA = """
CREATE TABLE IF NOT EXISTS bars (
    instrument TEXT NOT NULL,
    bar_size   TEXT NOT NULL,
    ts         INTEGER NOT NULL,   -- Unix-Sekunden UTC, Startzeit der Bar
    open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL, close REAL NOT NULL,
    volume REAL NOT NULL DEFAULT 0,
    received_at INTEGER NOT NULL,  -- wann wir die Bar erhalten haben (Look-ahead-Prüfung)
    PRIMARY KEY (instrument, bar_size, ts)
);
"""


class BarStore:
    def __init__(self, path: str | Path = ":memory:"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.executescript(SCHEMA)

    def upsert(self, instrument: str, bar_size: str, bars: Iterable[Bar], received_at: datetime | None = None) -> int:
        recv = int((received_at or datetime.now(timezone.utc)).timestamp())
        rows = [
            (instrument, bar_size, int(b.ts.timestamp()), b.open, b.high, b.low, b.close, b.volume, recv)
            for b in bars
        ]
        with self.conn:
            self.conn.executemany(
                "INSERT INTO bars VALUES (?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(instrument, bar_size, ts) DO UPDATE SET "
                "open=excluded.open, high=excluded.high, low=excluded.low, close=excluded.close, "
                "volume=excluded.volume",
                rows,
            )
        return len(rows)

    def load(self, instrument: str, bar_size: str, start: datetime | None = None, end: datetime | None = None) -> pd.DataFrame:
        q = "SELECT ts, open, high, low, close, volume FROM bars WHERE instrument=? AND bar_size=?"
        params: list = [instrument, bar_size]
        if start is not None:
            q += " AND ts >= ?"
            params.append(int(start.timestamp()))
        if end is not None:
            q += " AND ts < ?"
            params.append(int(end.timestamp()))
        q += " ORDER BY ts"
        df = pd.read_sql_query(q, self.conn, params=params)
        df["ts"] = pd.to_datetime(df["ts"], unit="s", utc=True)
        return df.set_index("ts")

    def last_ts(self, instrument: str, bar_size: str) -> datetime | None:
        row = self.conn.execute(
            "SELECT MAX(ts) FROM bars WHERE instrument=? AND bar_size=?", (instrument, bar_size)
        ).fetchone()
        return datetime.fromtimestamp(row[0], tz=timezone.utc) if row and row[0] is not None else None

    def close(self) -> None:
        self.conn.close()


def bars_to_frame(bars: Iterable[Bar]) -> pd.DataFrame:
    df = pd.DataFrame([b.__dict__ for b in bars])
    if df.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    return df.set_index(pd.to_datetime(df.pop("ts"), utc=True))
