"""Event-getriebener Bar-Backtester mit Kosten-, Slippage- und Limit-Füllmodell.

Ausführungsregeln (Abschnitt 7 des Strategiedokuments):
- Signale nur auf abgeschlossenen Bars; Ausführung frühestens in der nächsten Bar.
- MARKET: Open der nächsten Bar + `market_slippage_ticks`.
- LIMIT: gilt erst als gefüllt, wenn der Preis um `limit_fill_through_ticks` durch das Limit handelt.
  Öffnet die Bar bereits besser als das Limit, wird zum Open gefüllt. Gültig für eine Bar.
- Stop vor Ziel, wenn beides in derselben Bar möglich ist (konservativ).
- Gaps über den Stop werden zum Open gefüllt, plus `stop_slippage_ticks`.
- Trailing-Stop und Teilverkauf werden auf Bar-Schlusskursen berechnet und gelten ab der nächsten Bar.
- Jede Order durchläuft die Risk Engine. Kein Nachkaufen, kein Martingale.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

import pandas as pd

from ..core.config import AuroraConfig
from ..core.types import EntryType, InstrumentSpec, Position, Side, Signal
from ..intelligence.indicators import atr as atr_indicator
from ..portfolio.capital_manager import CapitalManager
from ..risk.kill_switch import KillSwitch
from ..risk.risk_engine import MarketContext, RiskEngine
from ..strategies.base import Strategy
from .metrics import compute_metrics

if False:  # pragma: no cover - nur für Typprüfung
    from ..strategies.manager import StrategyManager


@dataclass
class Trade:
    instrument: str
    strategy: str
    side: Side
    quantity: int
    entry_ts: datetime
    entry_price: float
    initial_stop: float
    exit_ts: datetime | None = None
    exit_price: float | None = None
    exit_reason: str = ""
    pnl: float = 0.0          # netto, Kontowährung
    costs: float = 0.0        # Gebühren (Slippage steckt in den Preisen)
    initial_risk: float = 0.0  # Kontowährung
    expected_r: float | None = None
    cost_r: float | None = None
    signal_ts: datetime | None = None
    features: dict = field(default_factory=dict)

    @property
    def r_multiple(self) -> float:
        return self.pnl / self.initial_risk if self.initial_risk > 0 else 0.0


@dataclass
class _Open:
    pos: Position
    spec: InstrumentSpec
    fx: float
    trade: Trade
    target: float | None
    initial_r_points: float
    best_price: float
    trailing_active: bool = False
    partial_done: bool = False
    bars_held: int = 0
    realized: float = 0.0  # Brutto-PnL aus Teilverkäufen


@dataclass
class _Pending:
    signal: Signal
    quantity: int
    expected_r: float | None
    cost_r: float | None
    created: datetime


@dataclass
class BacktestResult:
    trades: list[Trade]
    equity: pd.Series
    rejections: list[tuple[datetime, str, str]]
    metrics: dict = field(default_factory=dict)

    def trades_frame(self) -> pd.DataFrame:
        rows = [{**{k: v for k, v in t.__dict__.items() if k != "features"}, "side": t.side.value,
                 "r_multiple": t.r_multiple} for t in self.trades]
        cols = ["instrument", "strategy", "side", "quantity", "entry_ts", "entry_price", "initial_stop", "exit_ts",
                "exit_price", "exit_reason", "pnl", "costs", "initial_risk", "expected_r", "cost_r", "signal_ts",
                "r_multiple"]
        return pd.DataFrame(rows, columns=cols)

    def features_frame(self) -> pd.DataFrame:
        """Feature-Snapshots zum Signalzeitpunkt plus Ergebnis (für Meta-Labeling)."""
        rows = [{**t.features, "signal_ts": t.signal_ts, "exit_ts": t.exit_ts, "strategy": t.strategy,
                 "instrument": t.instrument, "side": t.side.value, "r_multiple": t.r_multiple} for t in self.trades]
        return pd.DataFrame(rows)


class Backtester:
    def __init__(
        self,
        config: AuroraConfig,
        strategies: list[Strategy] | None = None,
        start_equity: float = 5000.0,
        manager: "StrategyManager | None" = None,
        force_flat_fn: Callable[[str, datetime], bool] | None = None,
        atr_period: int = 14,
        warmup_bars: int = 20,
        research_skip_expectancy: bool = False,
    ):
        self.cfg = config
        self.manager = manager
        self.strategies = manager.strategies if manager is not None else (strategies or [])
        self.start_equity = start_equity
        self.force_flat_fn = force_flat_fn
        self.research = research_skip_expectancy
        self.atr_period = atr_period
        self.warmup_bars = warmup_bars
        self.specs = config.instrument_specs()

    # ------------------------------------------------------------------
    def run(self, data: dict[str, pd.DataFrame]) -> BacktestResult:
        ex = self.cfg.execution
        exits = self.cfg.exits
        capital = CapitalManager(self.start_equity, self.cfg.risk.profit_reserve_fraction)
        risk = RiskEngine(self.cfg, capital, KillSwitch())

        atrs = {k: atr_indicator(df, self.atr_period) for k, df in data.items()}
        if self.manager is not None:
            for k, df in data.items():
                self.manager.prepare(k, df)
        else:
            for k, df in data.items():
                for strat in self.strategies:
                    strat.prepare(k, self.specs[k], df, pd.DataFrame(index=df.index))
        timeline = sorted(set().union(*[df.index for df in data.values()]))
        pos_idx = {k: {ts: i for i, ts in enumerate(df.index)} for k, df in data.items()}

        open_pos: dict[str, _Open] = {}
        pending: dict[str, _Pending] = {}
        trades: list[Trade] = []
        rejections: list[tuple[datetime, str, str]] = []
        equity_curve: list[tuple[datetime, float]] = []
        cash = self.start_equity

        for ts in timeline:
            # ---------- 1) Ausführung in dieser Bar (Pending-Entries, Stops, Ziele)
            for inst, df in data.items():
                i = pos_idx[inst].get(ts)
                if i is None:
                    continue
                bar = df.iloc[i]
                spec = self.specs[inst]
                fx = self.cfg.fx(spec.currency)
                tick = spec.tick_size

                pend = pending.pop(inst, None)
                if pend is not None and inst not in open_pos:
                    fill = self._fill_entry(pend.signal, bar, tick, ex)
                    if fill is not None:
                        sig = pend.signal
                        fee = risk.costs.fees_only(spec, fx) * pend.quantity
                        cash -= fee
                        r_pts = abs(fill - sig.stop_price)
                        tr = Trade(inst, sig.strategy, sig.side, pend.quantity, ts, fill, sig.stop_price,
                                   costs=fee, initial_risk=r_pts * spec.multiplier * fx * pend.quantity,
                                   expected_r=pend.expected_r, cost_r=pend.cost_r, signal_ts=pend.created,
                                   features=dict(sig.features))
                        open_pos[inst] = _Open(
                            Position(inst, sig.side, pend.quantity, fill, sig.stop_price, sig.engine),
                            spec, fx, tr, sig.target_price, r_pts, fill,
                        )

                op = open_pos.get(inst)
                if op is not None:
                    cash += self._process_exits(op, bar, ts, tick, ex, risk, trades, open_pos, inst)

            # ---------- 2) Bewertung zum Schluss und Equity
            mtm = 0.0
            for inst, op in open_pos.items():
                df = data[inst]
                i = pos_idx[inst].get(ts)
                price = df.iloc[i]["close"] if i is not None else op.best_price
                p = op.pos
                mtm += (price - p.entry_price) * p.side.sign * op.spec.multiplier * op.fx * p.quantity
            equity = cash + mtm
            capital.update(equity, ts)
            equity_curve.append((ts, equity))

            # ---------- 3) Pflege offener Positionen auf Schlusskurs (Trailing, Teilverkauf, Zeit, Flat)
            for inst in list(open_pos):
                i = pos_idx[inst].get(ts)
                if i is None:
                    continue
                op = open_pos[inst]
                df = data[inst]
                close = df.iloc[i]["close"]
                op.bars_held += 1
                cur_atr = atrs[inst].iloc[i]
                self._update_trailing(op, close, cur_atr, exits)
                flat = self.force_flat_fn(inst, ts) if self.force_flat_fn else False
                time_exit = exits.time_exit_bars and op.bars_held >= exits.time_exit_bars
                if flat or time_exit:
                    # Ausstieg zum Open der nächsten Bar ist realistischer; vereinfachend zum Close mit Slippage
                    px = close - op.pos.side.sign * ex.market_slippage_ticks * op.spec.tick_size
                    cash += self._close(op, px, ts, "FLAT" if flat else "TIME", risk, trades, open_pos, inst, op.pos.quantity)

            # ---------- 4) Neue Signale auf abgeschlossener Bar
            if risk.kill.halted:
                pending.clear()
            for inst, df in data.items():
                i = pos_idx[inst].get(ts)
                if i is None or i + 1 < self.warmup_bars:
                    continue
                if self.force_flat_fn and self.force_flat_fn(inst, ts):
                    continue
                history = df.iloc[: i + 1]
                for strat in self.strategies:
                    for sig in strat.generate_signals(inst, history):
                        if inst in pending:
                            continue
                        if self.manager is not None:
                            ctx = self.manager.context(inst, history, strat)
                        else:
                            ctx = MarketContext(price=float(history["close"].iloc[-1]),
                                                baseline_probability=strat.baseline_probability(inst))
                        ctx.prices = {k: float(data[k]["close"].iloc[pos_idx[k][ts]]) for k in open_pos if ts in pos_idx[k]}
                        dec = risk.evaluate(sig, [o.pos for o in open_pos.values()], ctx,
                                            research_skip_expectancy=self.research)
                        if dec.approved:
                            pending[inst] = _Pending(sig, dec.quantity, dec.expected_r, dec.cost_r, ts)
                        else:
                            rejections.append((ts, inst, dec.reasons[-1] if dec.reasons else ""))

        # Am Ende alles zum letzten Close schließen
        for inst in list(open_pos):
            op = open_pos[inst]
            last = data[inst].iloc[-1]
            cash += self._close(op, float(last["close"]), data[inst].index[-1], "END", risk, trades, open_pos, inst, op.pos.quantity)
        if equity_curve:
            equity_curve[-1] = (equity_curve[-1][0], cash)

        eq = pd.Series([e for _, e in equity_curve], index=pd.DatetimeIndex([t for t, _ in equity_curve]), name="equity")
        result = BacktestResult(trades, eq, rejections)
        result.metrics = compute_metrics(result.trades_frame(), eq)
        return result

    # ------------------------------------------------------------------
    @staticmethod
    # ------------------------------------------------------------------
    @staticmethod
    def session_flat_fn(config: AuroraConfig, minutes_before_close: int | None = None,
                        intraday_instruments: set[str] | None = None,
                        bar_minutes: float = 5) -> Callable[[str, datetime], bool]:
        """True, wenn das Ende der Bar (`ts` = Startzeit) `minutes_before_close` vor Session-Ende erreicht
        oder die Bar außerhalb der Session liegt (keine Übernacht-Positionen)."""
        mins = config.risk.flat_minutes_before_close if minutes_before_close is None else minutes_before_close
        specs = config.instrument_specs()

        def fn(inst: str, ts: datetime) -> bool:
            if intraday_instruments is not None and inst not in intraday_instruments:
                return False
            spec = specs[inst]
            local = pd.Timestamp(ts).tz_convert(spec.session_tz)
            m = local.hour * 60 + local.minute + bar_minutes  # Ende der Bar
            oh, om = map(int, spec.session_open.split(":"))
            ch, cm = map(int, spec.session_close.split(":"))
            return m <= oh * 60 + om or m >= ch * 60 + cm - mins

        return fn

    @staticmethod
    def _fill_entry(sig: Signal, bar: pd.Series, tick: float, ex) -> float | None:
        s = sig.side.sign
        if sig.entry_type is EntryType.MARKET:
            return float(bar["open"]) + s * ex.market_slippage_ticks * tick
        limit = sig.entry_price
        through = ex.limit_fill_through_ticks * tick
        if sig.side is Side.LONG:
            if bar["open"] <= limit:
                return float(bar["open"])
            if bar["low"] <= limit - through:
                return limit
        else:
            if bar["open"] >= limit:
                return float(bar["open"])
            if bar["high"] >= limit + through:
                return limit
        return None

    def _process_exits(self, op: _Open, bar: pd.Series, ts, tick, ex, risk, trades, open_pos, inst) -> float:
        p = op.pos
        s = p.side.sign
        o, h, l = float(bar["open"]), float(bar["high"]), float(bar["low"])
        stop = p.stop_price
        slip = ex.stop_slippage_ticks * tick
        # Stop zuerst (konservativ)
        if (s == 1 and l <= stop) or (s == -1 and h >= stop):
            gap = (s == 1 and o <= stop) or (s == -1 and o >= stop)
            px = (o if gap else stop) - s * slip
            return self._close(op, px, ts, "STOP_GAP" if gap else ("TRAIL" if op.trailing_active else "STOP"),
                               risk, trades, open_pos, inst, p.quantity)
        if op.target is not None and ((s == 1 and h >= op.target) or (s == -1 and l <= op.target)):
            px = max(o, op.target) if s == 1 else min(o, op.target)
            return self._close(op, px, ts, "TARGET", risk, trades, open_pos, inst, p.quantity)
        # Teilverkauf als ruhende Limit-Order bei +partial_exit_r (nur ab 2 Kontrakten)
        exits = self.cfg.exits
        if not op.partial_done and exits.partial_exit_fraction > 0 and p.quantity >= 2 and op.initial_r_points > 0:
            level = p.entry_price + s * exits.partial_exit_r * op.initial_r_points
            if (s == 1 and h >= level + tick) or (s == -1 and l <= level - tick):
                qty = int(math.floor(p.quantity * exits.partial_exit_fraction))
                if qty >= 1:
                    op.partial_done = True
                    px = max(o, level) if s == 1 else min(o, level)
                    return self._close(op, px, ts, "PARTIAL", risk, trades, open_pos, inst, qty)
        return 0.0

    def _update_trailing(self, op: _Open, close: float, cur_atr: float, exits) -> None:
        p = op.pos
        s = p.side.sign
        op.best_price = max(op.best_price, close) if s == 1 else min(op.best_price, close)
        gain_r = (op.best_price - p.entry_price) * s / op.initial_r_points if op.initial_r_points > 0 else 0
        if gain_r >= exits.trailing_activation_r and cur_atr == cur_atr and cur_atr > 0:
            op.trailing_active = True
            new_stop = op.best_price - s * exits.trailing_atr_multiple * cur_atr
            if (new_stop - p.stop_price) * s > 0:  # Stop nur nachziehen, nie lockern
                p.stop_price = new_stop

    def _close(self, op: _Open, px: float, ts, reason: str, risk: RiskEngine, trades, open_pos, inst, qty: int) -> float:
        p = op.pos
        gross = (px - p.entry_price) * p.side.sign * op.spec.multiplier * op.fx * qty
        fee = risk.costs.fees_only(op.spec, op.fx) * qty
        t = op.trade
        t.costs += fee
        t.pnl += gross - fee
        p.quantity -= qty
        if p.quantity <= 0:
            t.exit_ts, t.exit_price, t.exit_reason = ts, px, reason
            # Einstiegsgebühr ist bereits vom Cash abgezogen; im Trade-PnL netto erfassen
            t.pnl -= risk.costs.fees_only(op.spec, op.fx) * t.quantity
            trades.append(t)
            del open_pos[inst]
        # Cash-Effekt: realisierter Brutto-PnL minus Ausstiegsgebühr
        return gross - fee
