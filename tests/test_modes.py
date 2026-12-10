import pytest

from aurora.core.config import DEFAULT_CONFIG_PATH, load_config
from aurora.core.modes import (
    LIVE_TRADING_ENABLED, LiveTradingDisabledError, ModeViolation, TradingMode,
    assert_orders_permitted, parse_mode, validate_connection,
)


def test_live_trading_constant_is_off():
    assert LIVE_TRADING_ENABLED is False


def test_default_mode_is_data_only(cfg):
    assert cfg.mode is TradingMode.DATA_ONLY


@pytest.mark.parametrize("value", ["LIVE_TRADING", "live_trading", " Live_Trading "])
def test_live_mode_cannot_be_parsed(value):
    with pytest.raises(LiveTradingDisabledError):
        parse_mode(value)


def test_live_mode_via_env_is_blocked():
    with pytest.raises(Exception) as exc:
        load_config(DEFAULT_CONFIG_PATH, env={"AURORA_MODE": "LIVE_TRADING"})
    assert "gesperrt" in str(exc.value)


@pytest.mark.parametrize("port", [7496, 4001])
def test_live_ports_rejected(port):
    with pytest.raises(ModeViolation):
        validate_connection(TradingMode.DATA_ONLY, port, [7497, 4002, port])


def test_live_port_via_env_rejected():
    with pytest.raises(Exception):
        load_config(DEFAULT_CONFIG_PATH, env={"AURORA_IBKR_PORT": "7496"})


def test_no_orders_in_data_only():
    with pytest.raises(ModeViolation):
        assert_orders_permitted(TradingMode.DATA_ONLY, "DU123", 7497)


def test_paper_orders_require_paper_account():
    with pytest.raises(ModeViolation):
        assert_orders_permitted(TradingMode.PAPER_TRADING, "U123456", 7497)
    with pytest.raises(ModeViolation):
        assert_orders_permitted(TradingMode.PAPER_TRADING, "", 7497)
    assert_orders_permitted(TradingMode.PAPER_TRADING, "DU123456", 7497)


def test_paper_orders_blocked_on_live_port():
    with pytest.raises(ModeViolation):
        assert_orders_permitted(TradingMode.PAPER_TRADING, "DU123456", 7496)


def test_unknown_mode():
    with pytest.raises(ModeViolation):
        parse_mode("YOLO")
