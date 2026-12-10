"""Konfiguration: YAML-Standardwerte + Umgebungsvariablen (Secrets nie im Repo)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from .modes import TradingMode, parse_mode, validate_connection
from .types import InstrumentSpec

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "default.yaml"


class IBKRConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 7497
    client_id: int = 17
    account: str = ""
    allowed_ports: list[int] = Field(default_factory=lambda: [7497, 4002])
    paper_account_prefix: str = "D"
    connect_timeout_s: float = 10
    reconnect_initial_delay_s: float = 2
    reconnect_max_delay_s: float = 60


class DataConfig(BaseModel):
    db_path: str = "data/aurora.sqlite"
    max_bar_age_bars: int = 2
    max_gap_minutes: int = 1


class RiskConfig(BaseModel):
    profile: str = "B+"
    risk_per_trade: float = Field(0.005, gt=0, le=0.01)
    risk_per_trade_exception: float = Field(0.0075, gt=0, le=0.01)
    max_open_risk: float = Field(0.02, gt=0, le=0.05)
    max_open_risk_swing: float = Field(0.01, gt=0, le=0.05)
    max_daily_loss: float = Field(0.02, gt=0, le=0.05)
    max_weekly_loss: float = Field(0.04, gt=0, le=0.10)
    drawdown_halve_risk: float = Field(0.06, gt=0, lt=1)
    kill_switch_drawdown: float = Field(0.12, gt=0, le=0.25)
    max_positions: int = Field(4, ge=1, le=10)
    max_positions_per_group: int = Field(1, ge=1)
    max_leverage_by_class: dict[str, float] = Field(
        default_factory=lambda: {"index": 4.0, "commodity": 2.0, "fx": 2.0}
    )
    max_leverage_total: float = Field(6.0, gt=0, le=10)
    max_margin_fraction_of_cash: float = Field(0.5, gt=0, le=1)
    min_expected_r: float = 0.10
    max_cost_r: float = Field(0.10, gt=0)
    min_gain_to_cost_ratio: float = Field(3.0, ge=1)
    max_correlation: float = Field(0.7, gt=0, le=1)
    confidence_min_scale: float = Field(0.5, ge=0, le=1)
    confidence_max_scale: float = Field(1.0, ge=0, le=1)  # nie > 1: KI hebt Risiko nie an
    profit_reserve_fraction: float = Field(0.5, ge=0, le=1)
    flat_minutes_before_close: int = 10
    stop_slippage_ticks: int = 2

    @model_validator(mode="after")
    def _consistency(self) -> "RiskConfig":
        if self.risk_per_trade_exception < self.risk_per_trade:
            raise ValueError("risk_per_trade_exception muss >= risk_per_trade sein")
        if self.drawdown_halve_risk >= self.kill_switch_drawdown:
            raise ValueError("drawdown_halve_risk muss kleiner als kill_switch_drawdown sein")
        if self.confidence_min_scale > self.confidence_max_scale:
            raise ValueError("confidence_min_scale > confidence_max_scale")
        if self.max_open_risk_swing > self.max_open_risk:
            raise ValueError("max_open_risk_swing > max_open_risk")
        return self


class ExecutionConfig(BaseModel):
    default_entry: str = "LIMIT"
    market_slippage_ticks: int = 1
    stop_slippage_ticks: int = 2
    limit_fill_through_ticks: int = 1
    latency_seconds: float = 1


class ExitConfig(BaseModel):
    trailing_atr_multiple: float = 2.0
    trailing_activation_r: float = 1.0
    partial_exit_r: float = 1.0
    partial_exit_fraction: float = Field(0.5, ge=0, le=1)
    time_exit_bars: int = 0


class AuroraConfig(BaseModel):
    mode: TradingMode = TradingMode.DATA_ONLY
    account_currency: str = "EUR"
    ibkr: IBKRConfig = Field(default_factory=IBKRConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    exits: ExitConfig = Field(default_factory=ExitConfig)
    instruments: dict[str, dict[str, Any]] = Field(default_factory=dict)
    fx_rates_to_account: dict[str, float] = Field(default_factory=lambda: {"EUR": 1.0})

    @field_validator("mode", mode="before")
    @classmethod
    def _parse_mode(cls, v: Any) -> TradingMode:
        return parse_mode(v)

    @model_validator(mode="after")
    def _check_connection(self) -> "AuroraConfig":
        validate_connection(self.mode, self.ibkr.port, self.ibkr.allowed_ports)
        return self

    def instrument(self, key: str) -> InstrumentSpec:
        raw = self.instruments[key]
        return InstrumentSpec(key=key, **raw)

    def instrument_specs(self) -> dict[str, InstrumentSpec]:
        return {k: self.instrument(k) for k in self.instruments}

    def fx(self, currency: str) -> float:
        try:
            return self.fx_rates_to_account[currency]
        except KeyError as exc:
            raise KeyError(f"Kein Wechselkurs für {currency} -> {self.account_currency}") from exc


_ENV_MAP: dict[str, tuple[str, ...]] = {
    "AURORA_MODE": ("mode",),
    "AURORA_IBKR_HOST": ("ibkr", "host"),
    "AURORA_IBKR_PORT": ("ibkr", "port"),
    "AURORA_IBKR_CLIENT_ID": ("ibkr", "client_id"),
    "AURORA_IBKR_ACCOUNT": ("ibkr", "account"),
    "AURORA_DB_PATH": ("data", "db_path"),
}


def _apply_env(raw: dict[str, Any], env: Mapping[str, str]) -> dict[str, Any]:
    for var, path in _ENV_MAP.items():
        value = env.get(var)
        if value is None or value == "":
            continue
        node = raw
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = value
    return raw


def load_config(path: str | Path | None = None, env: Mapping[str, str] | None = None) -> AuroraConfig:
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    raw: dict[str, Any] = {}
    if path.exists():
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw = _apply_env(raw, os.environ if env is None else env)
    return AuroraConfig.model_validate(raw)
