import math
from datetime import datetime, timezone

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from aurora.core.types import Engine, EntryType, Position, Side, Signal
from aurora.portfolio.capital_manager import CapitalManager
from aurora.risk.cost_model import CostModel, expected_r
from aurora.risk.kill_switch import HaltReason, KillSwitch
from aurora.risk.position_sizing import confidence_scale, size_position
from aurora.risk.risk_engine import MarketContext, RiskEngine

NOW = datetime(2026, 3, 2, 10, 0, tzinfo=timezone.utc)


def sig(inst="FSXE", side=Side.LONG, entry=5700.0, stop=5670.0, target=5760.0, **kw):
    return Signal(inst, side, entry, stop, target, "test", **kw)


def engine(cfg, equity=20000.0):
    cap = CapitalManager(equity)
    cap.update(equity, NOW)
    return RiskEngine(cfg, cap, KillSwitch()), cap


CTX = dict(price=5700.0, baseline_probability=0.45)


# ---------------------------------------------------------------- Kostenmodell
def test_cost_model_hand_calculated(cfg):
    spec = cfg.instrument("FSXE")
    cm = CostModel(1, 2)
    # Gebühren 2*(0,30+0,10)=0,80 EUR; Limit-Einstieg ohne Slippage; Stop 2 Ticks * 1 EUR = 2,00
    assert cm.round_trip_cost(spec, 1.0, EntryType.LIMIT) == pytest.approx(2.80)
    assert cm.round_trip_cost(spec, 1.0, EntryType.MARKET) == pytest.approx(3.80)
    assert cm.cost_in_r(spec, 1.0, 28.0) == pytest.approx(0.10)


def test_expected_r_formula():
    # Beispiel aus Abschnitt 5.3: p=0,42, b=1,8, c=0,09 -> 0,086 R
    assert expected_r(0.42, 1.8, 0.09) == pytest.approx(0.086)
    with pytest.raises(ValueError):
        expected_r(1.2, 2, 0)


# ---------------------------------------------------------------- Positionsgröße
def test_sizing_never_rounds_up(cfg):
    spec = cfg.instrument("FSXE")
    res = size_position(5000, 0.005, 30, spec, 1.0, 2.8, 5700, 4.0)
    assert res.quantity == 0  # 25 / 32,8 = 0,76 -> verworfen, nicht aufgerundet


def test_confidence_only_reduces():
    assert confidence_scale(None) == 1.0
    assert confidence_scale(1.0) == 1.0
    assert confidence_scale(0.0) == 0.5
    assert confidence_scale(1.0, 0.5, 5.0) == 1.0  # max_scale wird auf 1 gekappt
    with pytest.raises(ValueError):
        confidence_scale(float("nan"))


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    equity=st.floats(1000, 100000),
    stop=st.floats(1, 200),
    fx=st.floats(0.5, 1.5),
    f1=st.floats(0, 1), f2=st.floats(0, 1),
)
def test_property_risk_never_exceeds_budget(cfg, equity, stop, fx, f1, f2):
    spec = cfg.instrument("FSXE")
    res = size_position(equity, 0.005, stop, spec, fx, 2.8 * fx, 5700, 4.0, factors={"a": f1, "b": f2})
    assert res.risk_amount <= equity * 0.005 * f1 * f2 + 1e-6
    assert res.quantity * 5700 * fx <= equity * 4.0 + 1e-6


def test_factor_out_of_range_rejected(cfg):
    with pytest.raises(ValueError):
        size_position(5000, 0.005, 30, cfg.instrument("FSXE"), 1, 2.8, 5700, 4, factors={"ki": 1.3})


# ---------------------------------------------------------------- Risk Engine
def test_approves_valid_signal(cfg):
    re, _ = engine(cfg)
    d = re.evaluate(sig(), [], MarketContext(**CTX))
    assert d.approved, d.reasons
    assert d.quantity == 3  # 100 EUR / 32,8 EUR
    assert d.risk_amount == pytest.approx(90.0)


def test_rejects_when_cost_too_high(cfg):
    re, _ = engine(cfg)
    d = re.evaluate(sig(stop=5680, target=5740), [], MarketContext(**CTX))  # 20-Pkt-Stop -> 0,14 R
    assert not d.approved and "Kosten" in d.reasons[-1]


def test_rejects_low_expectancy(cfg):
    re, _ = engine(cfg)
    d = re.evaluate(sig(), [], MarketContext(price=5700, baseline_probability=0.30))
    assert not d.approved


def test_cost_filter_three_times(cfg):
    re, _ = engine(cfg)
    # p=0,355, b=2 -> brutto 0,065 R < 3 * 0,093
    d = re.evaluate(sig(probability=0.355), [], MarketContext(price=5700))
    assert not d.approved and "Kosten" in d.reasons[-1]


def test_no_averaging_down_or_pyramiding(cfg):
    re, _ = engine(cfg)
    pos = [Position("FSXE", Side.LONG, 1, 5720, 5690)]
    d = re.evaluate(sig(), pos, MarketContext(**CTX))
    assert not d.approved and "Nachkaufen" in d.reasons[-1]
    d2 = re.evaluate(sig(side=Side.SHORT, stop=5730, target=5640), pos, MarketContext(**CTX))
    assert not d2.approved


def test_group_limit(cfg):
    re, _ = engine(cfg)
    pos = [Position("FDXS", Side.LONG, 1, 24000, 23970)]
    d = re.evaluate(sig(), pos, MarketContext(**CTX))
    assert not d.approved and "Gruppenlimit" in d.reasons[-1]


def test_confidence_cannot_increase_size(cfg):
    re, _ = engine(cfg)
    base = re.evaluate(sig(), [], MarketContext(**CTX)).quantity
    hi = re.evaluate(sig(confidence=1.0, probability=0.9), [], MarketContext(**CTX)).quantity
    lo = re.evaluate(sig(confidence=0.0), [], MarketContext(**CTX)).quantity
    assert hi <= base and lo < base


def test_invalid_model_output_halts(cfg):
    re, _ = engine(cfg)
    d = re.evaluate(sig(probability=float("nan")), [], MarketContext(**CTX))
    assert not d.approved
    assert HaltReason.INVALID_MODEL_OUTPUT in re.kill.active


def test_stop_on_wrong_side(cfg):
    re, _ = engine(cfg)
    assert not re.evaluate(sig(stop=5730), [], MarketContext(**CTX)).approved


def test_regime_stress_pauses(cfg):
    re, _ = engine(cfg)
    assert not re.evaluate(sig(), [], MarketContext(stress=True, **CTX)).approved
    half = re.evaluate(sig(), [], MarketContext(high_volatility=True, **CTX))
    assert half.quantity == 1  # 50 EUR / 32,8


def test_kill_switch_at_12_percent(cfg):
    re, cap = engine(cfg)
    cap.update(20000 * 0.879, NOW)
    d = re.evaluate(sig(), [], MarketContext(**CTX))
    assert not d.approved
    assert HaltReason.DRAWDOWN_KILL in re.kill.active
    with pytest.raises(PermissionError):
        re.kill.clear(HaltReason.DRAWDOWN_KILL)
    cap.update(20000, NOW)
    assert not re.evaluate(sig(), [], MarketContext(**CTX)).approved  # bleibt gesperrt
    re.kill.manual_reset(HaltReason.DRAWDOWN_KILL, "Analyse abgeschlossen, Freigabe")
    assert re.evaluate(sig(), [], MarketContext(**CTX)).approved


def test_daily_loss_limit(cfg):
    re, cap = engine(cfg)
    cap.update(20000 * 0.979, NOW)
    assert not re.evaluate(sig(), [], MarketContext(**CTX)).approved
    assert HaltReason.DAILY_LOSS in re.kill.active


def test_drawdown_halves_risk(cfg):
    re, cap = engine(cfg)
    cap.update(20000 * 0.93, NOW)  # 7 % DD, Tagesverlust-Limit würde greifen -> neuer Tag
    cap.update(20000 * 0.93, datetime(2026, 3, 10, 10, tzinfo=timezone.utc))
    re.kill.active.clear()
    d = re.evaluate(sig(), [], MarketContext(**CTX))
    # sizing_equity 18600 * 0,25 % = 46,5 -> 1 Kontrakt
    assert d.approved and d.quantity == 1


def test_open_risk_limit(cfg):
    re, _ = engine(cfg)
    # offenes Risiko 2 x 30 x ... MGC: 3 Kontrakte, 10 USD * 12 Pkt * 0,87 = 313 EUR
    pos = [Position("MGC", Side.LONG, 3, 3000.0, 2988.0)]
    d = re.evaluate(sig(), pos, MarketContext(**CTX))
    # Budget 400 - 313,2 = 86,8 -> max 2 Kontrakte à 30 EUR
    assert d.approved and d.quantity == 2


def test_leverage_cap_blocks_mes_on_small_account(cfg):
    re, _ = engine(cfg, equity=5000)
    s = Signal("MES", Side.LONG, 6000, 5992, 6016, "t")
    d = re.evaluate(s, [], MarketContext(price=6000, baseline_probability=0.45))
    assert not d.approved  # 1 MES ~ 26.000 EUR Nominal > 4 x 5.000 EUR


def test_swing_sub_budget(cfg):
    re, _ = engine(cfg)
    pos = [Position("MGC", Side.LONG, 2, 3000.0, 2990.0, Engine.E3_SWING_TREND)]  # 174 EUR Risiko
    s = sig(engine=Engine.E3_SWING_TREND)
    d = re.evaluate(s, pos, MarketContext(**CTX))
    # Swing-Budget 200 - 174 = 26 < 30 -> abgelehnt
    assert not d.approved


# ---------------------------------------------------------------- Kapital
def test_profit_reserve_and_weekly_step():
    cap = CapitalManager(5000)
    t = datetime(2026, 3, 2, 10, tzinfo=timezone.utc)  # Montag
    cap.update(5000, t)
    cap.update(6000, t)
    assert cap.reserve == pytest.approx(500)
    assert cap.sizing_equity == 5000  # Anhebung erst nächste Woche
    cap.update(6000, datetime(2026, 3, 9, 10, tzinfo=timezone.utc))
    assert cap.sizing_equity == pytest.approx(5500)
    cap.update(5200, datetime(2026, 3, 9, 11, tzinfo=timezone.utc))
    assert cap.sizing_equity == pytest.approx(4700)  # sofort gesenkt


def test_kill_switch_manual_reset_needs_reason():
    k = KillSwitch()
    k.trip(HaltReason.MANUAL, "Test")
    with pytest.raises(ValueError):
        k.manual_reset(HaltReason.MANUAL, "ok")
    k.manual_reset(HaltReason.MANUAL, "Wartung beendet, geprüft")
    assert not k.halted
