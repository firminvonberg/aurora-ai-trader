from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from aurora.backtest.engine import Backtester
from aurora.core.types import EntryType, Side, Signal
from aurora.strategies.base import Strategy

T0 = datetime(2026, 3, 2, 9, 0, tzinfo=timezone.utc)


def frame(rows):
    idx = [T0 + timedelta(minutes=5 * i) for i in range(len(rows))]
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=pd.DatetimeIndex(idx)).assign(volume=100.0)


class OneShot(Strategy):
    """Erzeugt genau ein Signal nach der ersten Bar."""
    name = "oneshot"

    def __init__(self, entry_type=EntryType.LIMIT, target=5760.0, stop=5670.0):
        self.entry_type = entry_type
        self.target = target
        self.stop = stop

    def generate_signals(self, instrument, bars):
        if len(bars) == 1:
            return [Signal(instrument, Side.LONG, 5700.0, self.stop, self.target, self.name, entry_type=self.entry_type)]
        return []

    def baseline_probability(self, instrument):
        return 0.45


def plain(cfg):
    cfg.exits.partial_exit_fraction = 0.0
    cfg.exits.trailing_activation_r = 100.0
    return cfg


def run(cfg, rows, strat=None, equity=20000.0):
    bt = Backtester(cfg, [strat or OneShot()], start_equity=equity, warmup_bars=1)
    return bt.run({"FSXE": frame(rows)})


BASE = [
    (5710, 5712, 5705, 5710),  # 0: Signal nach Schluss
    (5705, 5706, 5698, 5702),  # 1: Limit 5700 gefüllt (Low 5698 <= 5699)
    (5702, 5740, 5701, 5735),  # 2
]


def test_limit_fill_and_target_hand_calculated(cfg):
    res = run(plain(cfg), BASE + [(5735, 5762, 5730, 5755), (5755, 5756, 5750, 5752)])
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.quantity == 3 and t.entry_price == 5700 and t.exit_price == 5760 and t.exit_reason == "TARGET"
    # brutto 60 * 3 = 180; Gebühren 3 Kontrakte * 2 Seiten * 0,40 = 2,40
    assert t.pnl == pytest.approx(177.6)
    assert t.costs == pytest.approx(2.4)
    assert t.r_multiple == pytest.approx(177.6 / 90)
    assert res.equity.iloc[-1] == pytest.approx(20177.6)


def test_limit_not_filled_without_trade_through(cfg):
    rows = [BASE[0], (5705, 5706, 5699.5, 5702), (5702, 5703, 5701, 5702)]
    assert run(plain(cfg), rows).trades == []


def test_market_entry_slippage(cfg):
    # Market-Einstieg mit 30-Pkt-Stop wäre zu teuer (3,80 / 30 = 0,127 R > 0,10 R)
    assert run(plain(cfg), BASE, OneShot(EntryType.MARKET)).rejections
    res = run(plain(cfg), BASE + [(5735, 5782, 5730, 5755)], OneShot(EntryType.MARKET, target=5780, stop=5660))
    assert res.trades[0].entry_price == 5706  # Open 5705 + 1 Tick


def test_stop_with_slippage(cfg):
    res = run(plain(cfg), BASE + [(5735, 5736, 5660, 5665)])
    t = res.trades[0]
    assert t.exit_reason == "STOP" and t.exit_price == 5668  # 5670 - 2 Ticks
    assert t.pnl == pytest.approx(-32 * 3 - 2.4)


def test_gap_through_stop_fills_at_open(cfg):
    res = run(plain(cfg), BASE + [(5650, 5655, 5640, 5645)])
    t = res.trades[0]
    assert t.exit_reason == "STOP_GAP" and t.exit_price == 5648


def test_stop_before_target_in_same_bar(cfg):
    res = run(plain(cfg), BASE + [(5735, 5765, 5665, 5700)])
    assert res.trades[0].exit_reason == "STOP"


def test_partial_exit(cfg):
    cfg.exits.trailing_activation_r = 100.0
    res = run(cfg, BASE + [(5735, 5762, 5730, 5755)])
    t = res.trades[0]
    # 1 Kontrakt bei +1 R (5730), 2 Kontrakte am Ziel 5760
    assert t.pnl == pytest.approx(30 + 120 - 2.4)
    assert t.exit_reason == "TARGET"


def test_trailing_stop_follows_and_exits(cfg):
    cfg.exits.partial_exit_fraction = 0.0
    rows = [(5710, 5712, 5705, 5710)] * 15 + [(5705, 5706, 5698, 5702)]
    price = 5702
    for _ in range(25):
        rows.append((price, price + 12, price - 2, price + 10))
        price += 10
    rows.append((price, price + 1, price - 200, price - 150))  # Einbruch -> Trailing-Stop

    class Late(OneShot):
        def generate_signals(self, instrument, bars):
            if len(bars) == 15:
                return [Signal(instrument, Side.LONG, 5700.0, 5670.0, None, "late", expected_gross_r=0.5)]
            return []

    res = run(cfg, rows, Late())
    t = res.trades[0]
    assert t.exit_reason == "TRAIL"
    assert t.pnl > 0 and t.exit_price > 5900


def random_walk(n=400, seed=1):
    rng = np.random.default_rng(seed)
    c = 5700 + np.cumsum(rng.normal(0, 6, n)).round()
    o = np.concatenate([[c[0]], c[:-1]])
    h = np.maximum(o, c) + rng.integers(1, 8, n)
    l = np.minimum(o, c) - rng.integers(1, 8, n)
    return [tuple(map(float, r)) for r in zip(o, h, l, c)]


class Breakout(Strategy):
    name = "breakout_test"

    def generate_signals(self, instrument, bars):
        if len(bars) < 21:
            return []
        hi = bars["high"].iloc[-21:-1].max()
        c = bars["close"].iloc[-1]
        if c > hi:
            return [Signal(instrument, Side.LONG, c, c - 30, c + 60, self.name)]
        return []

    def baseline_probability(self, instrument):
        return 0.45


def test_no_lookahead_future_changes_do_not_alter_past(cfg):
    rows = random_walk()
    cut = 250
    res_a = run(cfg, rows, Breakout())
    future = [(o + 500, h + 900, l - 900, c + 700) for o, h, l, c in rows[cut:]]
    res_b = run(cfg, rows[:cut] + future, Breakout())
    cut_ts = T0 + timedelta(minutes=5 * (cut - 1))
    past_a = [(t.entry_ts, t.exit_ts, t.pnl) for t in res_a.trades if t.exit_ts < cut_ts]
    past_b = [(t.entry_ts, t.exit_ts, t.pnl) for t in res_b.trades if t.exit_ts < cut_ts]
    assert past_a and past_a == past_b
    assert res_a.equity[res_a.equity.index < cut_ts].equals(res_b.equity[res_b.equity.index < cut_ts])


def test_reproducible(cfg):
    rows = random_walk(seed=7)
    a = run(cfg, rows, Breakout()).trades_frame()
    b = run(cfg, rows, Breakout()).trades_frame()
    pd.testing.assert_frame_equal(a, b)


def test_metrics_present(cfg):
    res = run(cfg, random_walk(seed=3), Breakout())
    for k in ["trades", "expectancy_r", "hit_rate", "profit_factor", "max_drawdown"]:
        assert k in res.metrics
