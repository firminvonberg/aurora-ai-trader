from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from aurora.backtest.acceptance import evaluate, format_report
from aurora.backtest.engine import Backtester
from aurora.backtest.monte_carlo import bootstrap_r, permutation_pvalue
from aurora.backtest.walk_forward import split_windows, walk_forward
from aurora.core.types import Side, Signal
from aurora.data.synthetic import synthetic_daily, synthetic_intraday
from aurora.intelligence.market_regime import Regime, RegimeParams, classify
from aurora.intelligence.meta_labeling import MetaFilteredStrategy, MetaLabeler, purged_folds
from aurora.intelligence.technical_analysis import compute_features
from aurora.news.event_calendar import Event, EventCalendar
from aurora.risk.risk_engine import MarketContext, RiskEngine
from aurora.portfolio.capital_manager import CapitalManager
from aurora.strategies.intraday import OpeningRangeBreakout, ORBParams, TrendPullback, VWAPMeanReversion
from aurora.strategies.manager import StrategyManager
from aurora.strategies.swing import DonchianTrend


@pytest.fixture(scope="module")
def intraday():
    return synthetic_intraday(days=90, bar_minutes=15, daily_vol=0.02, seed=3)


def strategies():
    return [OpeningRangeBreakout(ORBParams(or_minutes=30)), TrendPullback(), VWAPMeanReversion()]


# ---------------------------------------------------------------- Features
def test_features_are_causal(cfg, intraday):
    spec = cfg.instrument("FSXE")
    full = compute_features(intraday, spec)
    cut = 2000
    part = compute_features(intraday.iloc[:cut], spec)
    cols = [c for c in full.columns if c not in ("session", "atr_pct")]
    pd.testing.assert_frame_equal(full[cols].iloc[:cut], part[cols], check_exact=False, rtol=1e-9)
    # Perzentil: rollierend, daher ebenfalls kausal
    pd.testing.assert_series_equal(full["atr_pct"].iloc[:cut], part["atr_pct"], check_exact=False)


def test_opening_range_only_after_completion(cfg, intraday):
    f = compute_features(intraday, cfg.instrument("FSXE"), opening_range_minutes=30)
    day = f[f["session"] == f["session"].iloc[200]]
    assert day["or_high"].iloc[0:1].isna().all()          # 09:00-09:15: OR noch offen
    assert day["or_high"].iloc[1:].notna().all()          # ab Bar 09:15-09:30 abgeschlossen
    first_two = intraday.loc[day.index[:2]]
    assert day["or_high"].iloc[1] == first_two["high"].max()


# ---------------------------------------------------------------- Regime
def test_regime_confirmation_and_stress():
    rows = [{"adx": 30, "ema_slope_atr": 0.2, "atr_pct": 0.5}] * 5 + [{"adx": 10, "ema_slope_atr": 0.0, "atr_pct": 0.5}] * 2 \
        + [{"adx": 10, "ema_slope_atr": 0.0, "atr_pct": 0.5}] * 2 + [{"adx": 10, "ema_slope_atr": 0.0, "atr_pct": 0.95}]
    r = classify(pd.DataFrame(rows), RegimeParams(confirm_bars=3))
    assert r.iloc[4] is Regime.TREND_CALM
    assert r.iloc[5] is Regime.TREND_CALM and r.iloc[6] is Regime.TREND_CALM  # noch nicht bestätigt
    assert r.iloc[7] is Regime.RANGE_CALM
    assert r.iloc[9] is Regime.STRESS  # Stress sofort


# ---------------------------------------------------------------- Blackout
def test_event_blackout(cfg):
    t = datetime(2026, 3, 12, 13, 15, tzinfo=timezone.utc)
    cal = EventCalendar([Event(t, "EZB Zinsentscheid", 3, frozenset({"FSXE", "FDXS"}))], before_min=15, after_min=15)
    assert cal.blackout(t - timedelta(minutes=10), "FSXE")
    assert cal.blackout(t + timedelta(minutes=14), "FSXE")
    assert cal.blackout(t - timedelta(minutes=30), "FSXE") is None
    assert cal.blackout(t, "MES") is None
    cap = CapitalManager(20000)
    re = RiskEngine(cfg, cap)
    s = Signal("FSXE", Side.LONG, 5700, 5670, 5760, "x")
    assert not re.evaluate(s, [], MarketContext(price=5700, baseline_probability=0.5, blackout="EZB")).approved


# ---------------------------------------------------------------- Strategien im Backtest
def test_strategies_no_lookahead(cfg, intraday):
    cut = 3000
    flat = Backtester.session_flat_fn(cfg, bar_minutes=15)

    def run(df):
        mgr = StrategyManager(cfg, strategies())
        return Backtester(cfg, manager=mgr, start_equity=20000, force_flat_fn=flat, warmup_bars=50,
                          research_skip_expectancy=True).run({"FSXE": df})

    a = run(intraday)
    future = intraday.copy()
    future.iloc[cut:, :4] = future.iloc[cut:, :4] * 1.3
    future.iloc[cut:, 4] = future.iloc[cut:, 4] * 5
    b = run(future)
    cut_ts = intraday.index[cut - 1]
    ta = a.trades_frame()
    tb = b.trades_frame()
    pa = ta[ta.exit_ts < cut_ts][["strategy", "entry_ts", "exit_ts", "pnl"]].reset_index(drop=True)
    pb = tb[tb.exit_ts < cut_ts][["strategy", "entry_ts", "exit_ts", "pnl"]].reset_index(drop=True)
    assert len(pa) > 10
    pd.testing.assert_frame_equal(pa, pb)


def test_intraday_positions_flat_overnight(cfg, intraday):
    mgr = StrategyManager(cfg, strategies())
    res = Backtester(cfg, manager=mgr, start_equity=20000, force_flat_fn=Backtester.session_flat_fn(cfg, bar_minutes=15),
                     warmup_bars=50, research_skip_expectancy=True).run({"FSXE": intraday})
    t = res.trades_frame()
    assert (pd.to_datetime(t.entry_ts).dt.date == pd.to_datetime(t.exit_ts).dt.date).all()


def test_swing_needs_baseline_then_trades(cfg):
    daily = synthetic_daily(days=700)
    strat = DonchianTrend()
    bt = Backtester(cfg, [strat], start_equity=50000, warmup_bars=60)
    res = bt.run({"MGC": daily})
    assert res.trades == []  # ohne Ziel und ohne Baseline kein E[R] -> Risk Engine lehnt ab
    assert any("Erwartungswert" in r[2] for r in res.rejections)
    res2 = Backtester(cfg, [DonchianTrend()], start_equity=50000, warmup_bars=60,
                      research_skip_expectancy=True).run({"MGC": daily})
    assert len(res2.trades) > 0 and all(t.exit_reason in ("TRAIL", "STOP", "STOP_GAP", "END") for t in res2.trades)


# ---------------------------------------------------------------- Walk-Forward
def test_split_windows_embargo():
    idx = pd.date_range("2024-01-01", "2025-12-31", freq="D", tz="UTC")
    w = split_windows(idx, pd.DateOffset(months=12), pd.DateOffset(months=3), pd.Timedelta(days=1))
    assert len(w) >= 3
    for tr0, tr1, te0, te1 in w:
        assert te0 - tr1 == pd.Timedelta(days=1)
        assert tr0 < tr1 < te0 < te1


def test_walk_forward_runs(cfg, intraday):
    res = walk_forward(cfg, {"FSXE": intraday}, strategies, train=pd.DateOffset(months=2),
                       test=pd.DateOffset(months=1), start_equity=20000,
                       flat_fn=Backtester.session_flat_fn(cfg, bar_minutes=15), min_baseline_trades=5)
    assert len(res.windows) >= 1
    w = res.windows[0]
    t = w.test.trades_frame()
    if not t.empty:
        assert (pd.to_datetime(t.signal_ts) >= w.test_start).all()
    s = res.summary()
    assert "windows_positive_share" in s


# ---------------------------------------------------------------- Monte Carlo & Akzeptanz
def test_monte_carlo_known_case():
    mc = bootstrap_r([-1.0] * 10, risk_fraction=0.01, n_paths=100)
    assert mc.dd_p95 == pytest.approx(1 - 0.99 ** 10)
    assert mc.prob_kill == 0.0
    mc2 = bootstrap_r([2.0, -1.0], 0.005, n_paths=2000, n_trades=500)
    assert mc2.final_p50 > 1.0


def test_permutation_detects_difference():
    rng = np.random.default_rng(0)
    assert permutation_pvalue(rng.normal(0.3, 1, 400), rng.normal(0, 1, 400), n_perm=500) < 0.05
    assert permutation_pvalue(rng.normal(0, 1, 400), rng.normal(0, 1, 400), n_perm=500) > 0.05


def test_acceptance_report():
    t = pd.DataFrame({"r_multiple": [0.5, -1, 2, -1] * 60, "pnl": [10, -20, 40, -20] * 60, "cost_r": 0.08,
                      "exit_ts": pd.date_range("2024-01-01", periods=240, freq="3D", tz="UTC")})
    crits = evaluate(t, 0.7, bootstrap_r(t.r_multiple, n_paths=200))
    txt = format_report("Test", crits)
    assert "Netto-E[R]" in txt and "Ergebnis" in txt


# ---------------------------------------------------------------- Meta-Labeling
def _meta_frame(n=800, signal=True, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    noise = rng.normal(size=n)
    prob = 1 / (1 + np.exp(-(2.0 * x if signal else 0)))
    win = rng.random(n) < prob
    r = np.where(win, 1.5, -1.0)
    ts = pd.date_range("2024-01-01", periods=n, freq="6h", tz="UTC")
    return pd.DataFrame({"adx": x, "rel_volume": noise, "r_multiple": r, "signal_ts": ts,
                         "exit_ts": ts + pd.Timedelta(hours=3)})


def test_purged_folds_no_overlap():
    df = _meta_frame(200)
    for tr, te in purged_folds(df.signal_ts, df.exit_ts, 5, pd.Timedelta(days=1)):
        lo = df.signal_ts.iloc[te].min() - pd.Timedelta(days=1)
        hi = df.exit_ts.iloc[te].max() + pd.Timedelta(days=1)
        tr_s, tr_e = df.signal_ts.iloc[tr], df.exit_ts.iloc[tr]
        assert ((tr_e < lo) | (tr_s > hi)).all()


def test_meta_labeler_accepts_real_signal_and_rejects_noise():
    ml = MetaLabeler(features=["adx", "rel_volume"])
    assert ml.validate(_meta_frame(signal=True)).accepted
    ml2 = MetaLabeler(features=["adx", "rel_volume"])
    assert not ml2.validate(_meta_frame(signal=False, seed=5)).accepted


def test_meta_filter_only_reduces(cfg):
    ml = MetaLabeler(features=["adx"]).fit(_meta_frame())

    class Fixed(OpeningRangeBreakout):
        def generate_signals(self, instrument, bars):
            return [Signal("FSXE", Side.LONG, 5700, 5670, 5760, "f", features={"adx": v}) for v in (-2.0, 0.1, 3.0)]

    out = MetaFilteredStrategy(Fixed(), ml).generate_signals("FSXE", None)
    assert len(out) == 2  # adx=-2 -> p<0,5 verworfen
    assert all(0.0 <= s.confidence <= 1.0 for s in out)
