import pytest
from pydantic import ValidationError

from aurora.core.config import AuroraConfig, RiskConfig


def test_profile_b_plus_defaults(cfg):
    r = cfg.risk
    assert r.risk_per_trade == 0.005
    assert r.kill_switch_drawdown == 0.12
    assert r.max_daily_loss == 0.02
    assert r.confidence_max_scale <= 1.0
    assert r.min_gain_to_cost_ratio == 3.0


def test_risk_per_trade_capped():
    with pytest.raises(ValidationError):
        RiskConfig(risk_per_trade=0.02)


def test_confidence_cannot_raise_risk():
    with pytest.raises(ValidationError):
        RiskConfig(confidence_max_scale=1.5)


def test_halve_below_kill():
    with pytest.raises(ValidationError):
        RiskConfig(drawdown_halve_risk=0.15, kill_switch_drawdown=0.12)


def test_env_overrides_account(cfg):
    from aurora.core.config import DEFAULT_CONFIG_PATH, load_config
    c = load_config(DEFAULT_CONFIG_PATH, env={"AURORA_IBKR_ACCOUNT": "DU999", "AURORA_IBKR_PORT": "4002"})
    assert c.ibkr.account == "DU999" and c.ibkr.port == 4002


def test_instrument_specs(cfg):
    mes = cfg.instrument("MES")
    assert mes.multiplier == 5 and mes.tick_size == 0.25 and mes.currency == "USD"
    assert cfg.instrument("FDXS").trading_class == "FDXS"
