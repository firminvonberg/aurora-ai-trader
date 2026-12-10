"""Risk Engine: einzige Stelle, die aus einem Signal eine handelbare Menge macht.

Grundsätze:
- Die Risk Engine hat das letzte Wort. Strategien und KI liefern nur Vorschläge.
- Kein Martingale, kein Nachkaufen, keine Vergrößerung bestehender Positionen.
- Konfidenz/Modellwerte können das Risiko nur senken, nie erhöhen.
- Es wird nie aufgerundet. Zu kleine Trades werden verworfen.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

from ..core.config import AuroraConfig
from ..core.types import Engine, Position, RiskDecision, Signal, Side
from ..portfolio.capital_manager import CapitalManager
from .cost_model import CostModel
from .kill_switch import KillSwitch
from .position_sizing import confidence_scale, drawdown_factor, regime_factor, size_position

log = logging.getLogger("aurora.risk")


@dataclass
class MarketContext:
    """Informationen, die die Risk Engine zum Entscheidungszeitpunkt bekommt."""

    price: float                       # aktueller Preis des Instruments
    regime_ok: bool = True             # Strategie im aktuellen Regime freigegeben?
    high_volatility: bool = False
    stress: bool = False
    baseline_probability: float | None = None  # historische Trefferquote der Regel (p0)
    baseline_expected_r: float | None = None   # historischer Brutto-E[R] für Signale ohne festes Ziel
    blackout: str | None = None                # Name des Events, falls Blackout-Fenster
    correlations: dict[str, float] = field(default_factory=dict)  # Korrelation zu offenen Instrumenten
    max_margin_qty: int | None = None  # aus What-If-Abfrage (q_margin)
    prices: dict[str, float] = field(default_factory=dict)  # aktuelle Preise offener Positionen


class RiskEngine:
    def __init__(self, config: AuroraConfig, capital: CapitalManager, kill_switch: KillSwitch | None = None):
        self.cfg = config
        self.r = config.risk
        self.capital = capital
        self.kill = kill_switch or KillSwitch()
        self.costs = CostModel(config.execution.market_slippage_ticks, config.execution.stop_slippage_ticks)
        self.specs = config.instrument_specs()

    # ------------------------------------------------------------------
    def refresh_limits(self) -> None:
        c = self.capital
        self.kill.check_losses(c.drawdown, c.daily_loss, c.weekly_loss,
                               self.r.kill_switch_drawdown, self.r.max_daily_loss, self.r.max_weekly_loss)

    def evaluate(self, signal: Signal, positions: list[Position], ctx: MarketContext,
                 research_skip_expectancy: bool = False) -> RiskDecision:
        """Prüft ein Signal. `research_skip_expectancy` überspringt NUR die E[R]-Schwellen und ist
        ausschließlich für Trainingsfenster im Walk-Forward gedacht (Messung der Roh-Trefferquote).
        Kosten-, Größen- und alle Verlustlimits gelten immer."""
        reasons: list[str] = []

        def reject(msg: str, **kw) -> RiskDecision:
            reasons.append(msg)
            log.debug("Abgelehnt %s %s: %s", signal.instrument, signal.side.value, msg)
            return RiskDecision(False, 0, reasons, **kw)

        self.refresh_limits()
        if self.kill.halted:
            return reject(f"HALT aktiv: {', '.join(r.value for r in self.kill.active)}")

        spec = self.specs.get(signal.instrument)
        if spec is None:
            return reject(f"Unbekanntes Instrument {signal.instrument}")
        fx = self.cfg.fx(spec.currency)

        # --- Plausibilität des Signals
        d = signal.stop_distance
        if not (d > 0 and math.isfinite(d)):
            return reject("Kein gültiger Stop (Stop-Distanz <= 0)")
        if (signal.stop_price - signal.entry_price) * signal.side.sign >= 0:
            return reject("Stop liegt auf der falschen Seite des Einstiegs")
        if signal.target_price is not None and (signal.target_price - signal.entry_price) * signal.side.sign <= 0:
            return reject("Ziel liegt auf der falschen Seite des Einstiegs")
        if not self.kill.check_model_output(signal.probability):
            return reject("Ungültige Modellausgabe (p)")
        if signal.confidence is not None and not (0.0 <= signal.confidence <= 1.0):
            return reject("Ungültige Konfidenz")

        # --- Kein Nachkaufen, keine Aufstockung, kein Drehen ohne Schließen
        same = [p for p in positions if p.instrument == signal.instrument]
        if same:
            if any(p.side == signal.side for p in same):
                return reject("Position im Instrument existiert bereits (kein Aufstocken/Nachkaufen)")
            return reject("Gegenposition offen: erst schließen, dann neu bewerten")

        # --- Anzahl- und Gruppenlimits
        if len(positions) >= self.r.max_positions:
            return reject(f"Max. Positionen ({self.r.max_positions}) erreicht")
        group_count = sum(1 for p in positions if self.specs[p.instrument].group == spec.group)
        if group_count >= self.r.max_positions_per_group:
            return reject(f"Gruppenlimit {spec.group} erreicht")

        # --- Korrelation
        correlated_same_dir = 0
        for p in positions:
            rho = ctx.correlations.get(p.instrument)
            if rho is None:
                continue
            same_direction = (rho >= 0) == (p.side == signal.side)
            if abs(rho) > self.r.max_correlation and same_direction:
                return reject(f"Korrelation {rho:.2f} zu offener Position {p.instrument} > {self.r.max_correlation}")
            if abs(rho) > 0.5 and same_direction:
                correlated_same_dir += 1

        if ctx.blackout:
            return reject(f"Event-Blackout: {ctx.blackout}")

        # --- Regime
        f_regime = regime_factor(ctx.regime_ok, ctx.high_volatility, ctx.stress)
        if f_regime == 0.0:
            return reject("Regime ungünstig oder Marktstress: Strategie pausiert")

        # --- Kosten und Erwartungswert
        cost_r = self.costs.cost_in_r(spec, fx, d, signal.entry_type)
        if cost_r > self.r.max_cost_r:
            return reject(f"Kosten {cost_r:.3f} R > {self.r.max_cost_r} R (Stop zu eng / Scalping)", cost_r=cost_r)

        p = signal.probability if signal.probability is not None else ctx.baseline_probability
        b = signal.reward_risk
        if b is not None and p is not None:
            gross_r = p * b - (1.0 - p)
        elif signal.expected_gross_r is not None:
            gross_r = signal.expected_gross_r
        elif ctx.baseline_expected_r is not None:
            gross_r = ctx.baseline_expected_r
        elif research_skip_expectancy:
            gross_r = float("nan")
        else:
            return reject("Kein Erwartungswert bestimmbar (p/Ziel oder expected_gross_r fehlt)", cost_r=cost_r)
        exp_r = gross_r - cost_r
        if research_skip_expectancy:
            pass
        elif gross_r < self.r.min_gain_to_cost_ratio * cost_r:
            return reject(f"Erwarteter Gewinn {gross_r:.3f} R < {self.r.min_gain_to_cost_ratio}x Kosten",
                          expected_r=exp_r, cost_r=cost_r)
        elif exp_r < self.r.min_expected_r:
            return reject(f"E[R] {exp_r:.3f} < {self.r.min_expected_r}", expected_r=exp_r, cost_r=cost_r)

        # --- Positionsgröße
        equity = self.capital.sizing_equity
        factors = {
            "drawdown": drawdown_factor(self.capital.drawdown, self.r.drawdown_halve_risk, self.r.kill_switch_drawdown),
            "regime": f_regime,
            "correlation": 1.0 / (1 + correlated_same_dir),
            "confidence": confidence_scale(signal.confidence, self.r.confidence_min_scale, self.r.confidence_max_scale),
        }
        cost_unit = self.costs.round_trip_cost(spec, fx, signal.entry_type)
        class_notional = sum(
            p.notional(ctx.prices.get(p.instrument, p.entry_price), self.specs[p.instrument], self.cfg.fx(self.specs[p.instrument].currency))
            for p in positions if self.specs[p.instrument].asset_class == spec.asset_class
        )
        total_notional = sum(
            p.notional(ctx.prices.get(p.instrument, p.entry_price), self.specs[p.instrument], self.cfg.fx(self.specs[p.instrument].currency))
            for p in positions
        )
        max_lev_class = self.r.max_leverage_by_class.get(spec.asset_class, 1.0)
        lev_room = min(max_lev_class, self.r.max_leverage_total - (total_notional - class_notional) / equity) if equity > 0 else 0
        margin_qty = ctx.max_margin_qty

        sizing = size_position(equity, self.r.risk_per_trade, d, spec, fx, cost_unit, ctx.price,
                               lev_room, class_notional, margin_qty, factors)
        if sizing.quantity < 1 and sizing.limiting_factor == "risk" and all(v == 1.0 for v in factors.values()):
            # Ausnahme (9a): bis 0,75 %, wenn 1 Kontrakt sonst nicht passt. Nur ohne Abschläge.
            alt = size_position(equity, self.r.risk_per_trade_exception, d, spec, fx, cost_unit, ctx.price,
                                lev_room, class_notional, margin_qty, factors)
            if alt.quantity >= 1:
                alt.quantity = 1
                alt.risk_amount = d * spec.multiplier * fx
                alt.notes.append("Ausnahme-Risiko genutzt (1 Kontrakt)")
                sizing = alt
        if sizing.quantity < 1:
            return reject("Positionsgröße < 1: " + "; ".join(sizing.notes), expected_r=exp_r, cost_r=cost_r)
        if research_skip_expectancy:
            reasons.append("RESEARCH: E[R]-Schwellen übersprungen (nur Trainingsfenster)")

        # --- Offenes Gesamtrisiko (inkl. Swing-Unterbudget)
        qty = sizing.quantity
        risk_unit = d * spec.multiplier * fx
        open_risk = sum(p.risk_amount(self.specs[p.instrument], self.cfg.fx(self.specs[p.instrument].currency)) for p in positions)
        room = self.r.max_open_risk * equity - open_risk
        if signal.engine is Engine.E3_SWING_TREND:
            swing_risk = sum(p.risk_amount(self.specs[p.instrument], self.cfg.fx(self.specs[p.instrument].currency))
                             for p in positions if p.engine is Engine.E3_SWING_TREND)
            room = min(room, self.r.max_open_risk_swing * equity - swing_risk)
        max_qty_by_room = int(math.floor(room / risk_unit + 1e-9)) if risk_unit > 0 else 0
        if max_qty_by_room < qty:
            if max_qty_by_room < 1:
                return reject("Offenes Gesamtrisiko ausgeschöpft", expected_r=exp_r, cost_r=cost_r)
            reasons.append(f"Menge wegen offenem Gesamtrisiko auf {max_qty_by_room} reduziert")
            qty = max_qty_by_room

        reasons.extend(sizing.notes)
        reasons.append(f"Freigegeben: {qty} x {signal.instrument}, E[R]={exp_r:.3f}, c_R={cost_r:.3f}, "
                       f"Faktoren={ {k: round(v, 2) for k, v in factors.items()} }")
        return RiskDecision(True, qty, reasons, expected_r=exp_r, cost_r=cost_r, risk_amount=qty * risk_unit)
