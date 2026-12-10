"""Wirtschaftskalender -> Blackout-Fenster (News Intelligence v0.1, Abschnitt 2/M2).

v0.1 handelt keine Schlagzeilen, sondern meidet Top-Events (EZB, Fed, US-Arbeitsmarkt, CPI).
Quelle: CSV mit Spalten  ts_utc,name,impact,instruments  (instruments durch ';' getrennt, leer = alle).
Termine aus offiziellen Kalendern (Fed, EZB, BLS) pflegen. Nur Einträge, deren Termin VOR
dem Entscheidungszeitpunkt bekannt war, dürfen im Backtest verwendet werden (Termine sind
i. d. R. Wochen vorher veröffentlicht, daher unkritisch).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class Event:
    ts: datetime
    name: str
    impact: int  # 1 niedrig, 2 mittel, 3 hoch
    instruments: frozenset[str]

    def affects(self, instrument: str) -> bool:
        return not self.instruments or instrument in self.instruments


class EventCalendar:
    def __init__(self, events: list[Event] | None = None, before_min: int = 15, after_min: int = 15, min_impact: int = 3):
        self.events = sorted(events or [], key=lambda e: e.ts)
        self.before = timedelta(minutes=before_min)
        self.after = timedelta(minutes=after_min)
        self.min_impact = min_impact

    @classmethod
    def from_csv(cls, path: str | Path, **kw) -> "EventCalendar":
        events = []
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                ts = pd.Timestamp(row["ts_utc"])
                ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
                inst = frozenset(i.strip() for i in (row.get("instruments") or "").split(";") if i.strip())
                events.append(Event(ts.to_pydatetime(), row["name"], int(row.get("impact") or 3), inst))
        return cls(events, **kw)

    def blackout(self, ts: datetime, instrument: str, horizon: timedelta = timedelta(0)) -> Event | None:
        """Event, falls `ts` (bis ts+horizon) in einem Blackout-Fenster liegt."""
        for e in self.events:
            if e.impact < self.min_impact or not e.affects(instrument):
                continue
            if e.ts - self.before <= ts + horizon and ts <= e.ts + self.after:
                return e
            if e.ts - self.before > ts + horizon:
                break
        return None
