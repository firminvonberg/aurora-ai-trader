"""Kapitalverwaltung: Equity, Drawdown, Tages-/Wochenverlust, Gewinnreserve.

Reinvestition (Abschnitt 6): 50 % jedes neuen Equity-Hochs über dem Startkapital
werden als Reserve markiert. Das Sizing-Kapital wird höchstens einmal pro Woche
erhöht, aber sofort gesenkt, wenn das Konto fällt.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime


@dataclass
class CapitalManager:
    start_equity: float
    reserve_fraction: float = 0.5
    equity: float = field(init=False)
    peak_equity: float = field(init=False)
    reserve: float = field(init=False, default=0.0)
    sizing_equity: float = field(init=False)
    day_start_equity: float = field(init=False)
    week_start_equity: float = field(init=False)
    _day: date | None = field(init=False, default=None)
    _week: tuple[int, int] | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if self.start_equity <= 0:
            raise ValueError("Startkapital muss positiv sein")
        self.equity = self.peak_equity = self.sizing_equity = self.start_equity
        self.day_start_equity = self.week_start_equity = self.start_equity

    # ------------------------------------------------------------------
    def update(self, equity: float, now: datetime) -> None:
        """Neuer Kontostand (Net Liquidation inkl. offener Positionen)."""
        self._roll_periods(now)
        if equity > self.peak_equity:
            gain_above_start = max(equity - max(self.peak_equity, self.start_equity), 0.0)
            self.reserve += gain_above_start * self.reserve_fraction
            self.peak_equity = equity
        self.equity = equity
        # Sofort senken, wenn das Konto fällt
        available = self.equity - self.reserve
        if available < self.sizing_equity:
            self.sizing_equity = max(available, 0.0)

    def _roll_periods(self, now: datetime) -> None:
        d = now.date()
        wk = tuple(d.isocalendar()[:2])
        if self._day != d:
            self._day = d
            self.day_start_equity = self.equity
        if self._week != wk:
            first = self._week is None
            self._week = wk
            self.week_start_equity = self.equity
            if not first:
                # Wöchentliche Stufe nach oben
                self.sizing_equity = max(self.sizing_equity, self.equity - self.reserve)

    # ------------------------------------------------------------------
    @property
    def drawdown(self) -> float:
        return max(0.0, 1.0 - self.equity / self.peak_equity)

    @property
    def daily_loss(self) -> float:
        return max(0.0, 1.0 - self.equity / self.day_start_equity)

    @property
    def weekly_loss(self) -> float:
        return max(0.0, 1.0 - self.equity / self.week_start_equity)
