"""Gemeinsame Datentypen für Strategien, Risk Engine, Backtest und Execution."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class Side(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"

    @property
    def sign(self) -> int:
        return 1 if self is Side.LONG else -1


class EntryType(str, Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"


class Engine(str, Enum):
    """Ertragsmotoren aus Abschnitt 9a."""

    E1_MOMENTUM = "E1_MOMENTUM"
    E2_MEAN_REVERSION = "E2_MEAN_REVERSION"
    E3_SWING_TREND = "E3_SWING_TREND"


@dataclass(frozen=True)
class Bar:
    ts: datetime  # Startzeit der Bar (UTC)
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


@dataclass(frozen=True)
class InstrumentSpec:
    key: str
    symbol: str
    trading_class: str
    exchange: str
    currency: str
    multiplier: float
    tick_size: float
    asset_class: str  # index | commodity | fx
    group: str
    commission_per_side: float
    fees_per_side: float
    session_tz: str = "UTC"            # Zeitzone der Referenz-Session (Kassamarkt-Eröffnung)
    session_open: str = "09:00"        # HH:MM lokale Zeit
    session_close: str = "17:30"


@dataclass(frozen=True)
class Signal:
    """Vorschlag einer Strategie. Wird erst durch die Risk Engine zu einer Order."""

    instrument: str
    side: Side
    entry_price: float
    stop_price: float
    target_price: float | None
    strategy: str
    engine: Engine = Engine.E1_MOMENTUM
    entry_type: EntryType = EntryType.LIMIT
    ts: datetime | None = None
    probability: float | None = None  # p(Ziel vor Stop), kalibriert; None = Regel-Baseline
    confidence: float | None = None   # 0..1, kann Größe nur senken
    expected_gross_r: float | None = None  # für Exits ohne festes Ziel (Trailing): Brutto-E[R] aus Backtest
    reason: str = ""
    features: dict = field(default_factory=dict, compare=False)  # Feature-Snapshot für Meta-Labeling

    @property
    def stop_distance(self) -> float:
        return abs(self.entry_price - self.stop_price)

    @property
    def reward_risk(self) -> float | None:
        if self.target_price is None or self.stop_distance == 0:
            return None
        return abs(self.target_price - self.entry_price) / self.stop_distance


@dataclass
class Position:
    instrument: str
    side: Side
    quantity: int
    entry_price: float
    stop_price: float
    engine: Engine = Engine.E1_MOMENTUM
    unrealized_pnl: float = 0.0  # Kontowährung

    def risk_amount(self, spec: InstrumentSpec, fx: float) -> float:
        """Verbleibendes Risiko bis zum Stop in Kontowährung (0, wenn Stop im Gewinn)."""
        per_unit = (self.entry_price - self.stop_price) * self.side.sign
        return max(per_unit, 0.0) * spec.multiplier * fx * self.quantity

    def notional(self, price: float, spec: InstrumentSpec, fx: float) -> float:
        return abs(price) * spec.multiplier * fx * self.quantity


@dataclass
class RiskDecision:
    approved: bool
    quantity: int
    reasons: list[str] = field(default_factory=list)
    expected_r: float | None = None
    cost_r: float | None = None
    risk_amount: float = 0.0

    def __bool__(self) -> bool:  # pragma: no cover - Komfort
        return self.approved
