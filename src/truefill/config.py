from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DataConfig:
    bars_path: str = ""
    status_path: str = ""
    require_point_in_time_status: bool = False


@dataclass(frozen=True)
class SignalConfig:
    score_path: str = ""
    score_column: str = "score"
    start: str = "1900-01-01"
    end: str = "2100-12-31"
    target_slots: int = 10
    filter_star_st_or_delisting: bool = False
    filter_all_st: bool = False
    allowed_prefixes: tuple[str, ...] = ()
    excluded_code_prefixes: tuple[str, ...] = ()
    equity_only: bool = False
    post_failure_replacement: bool = False
    selection_buffer_rank: int = 0
    rebalance_interval_signals: int = 1
    resize_retained_positions: bool = True


@dataclass(frozen=True)
class AccountConfig:
    initial_cash: float = 1_000_000.0
    reserve_cash: float = 0.0
    reserve_cash_ratio: float = 0.0
    liquidate_at_end: bool = True


@dataclass(frozen=True)
class ExecutionConfig:
    trade_time: str = "open"
    lot_size: int = 100
    settlement_days: int = 1
    buy_slippage_bps: float = 5.0
    sell_slippage_bps: float = 5.0
    block_one_word_limit_up: bool = True
    block_one_word_limit_down: bool = True
    opened_limit_min_amount_multiple: float = 20.0
    max_daily_amount_participation: float = 0.01
    allow_partial_fills: bool = False
    limit_detection_epsilon: float = 0.002


@dataclass(frozen=True)
class FeeConfig:
    commission_rate: float = 0.00025
    minimum_commission: float = 5.0
    transfer_fee_rate: float = 0.00001
    stamp_duty_rate_before_2023_08_28: float = 0.001
    stamp_duty_rate_from_2023_08_28: float = 0.0005


@dataclass(frozen=True)
class TrueFillConfig:
    version: str = "truefill-v0.1"
    data: DataConfig = field(default_factory=DataConfig)
    signal: SignalConfig = field(default_factory=SignalConfig)
    account: AccountConfig = field(default_factory=AccountConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    fees: FeeConfig = field(default_factory=FeeConfig)
    scenarios: dict[str, dict[str, Any]] = field(default_factory=lambda: {"truefill": {}})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _tuple_fields(payload: dict[str, Any]) -> dict[str, Any]:
    out = dict(payload)
    for key in ("allowed_prefixes", "excluded_code_prefixes"):
        if key in out and not isinstance(out[key], tuple):
            out[key] = tuple(out[key] or ())
    return out


def config_from_dict(payload: dict[str, Any]) -> TrueFillConfig:
    return TrueFillConfig(
        version=str(payload.get("version", "truefill-v0.1")),
        data=DataConfig(**payload.get("data", {})),
        signal=SignalConfig(**_tuple_fields(payload.get("signal", {}))),
        account=AccountConfig(**payload.get("account", {})),
        execution=ExecutionConfig(**payload.get("execution", {})),
        fees=FeeConfig(**payload.get("fees", {})),
        scenarios=deepcopy(payload.get("scenarios", {"truefill": {}})),
    )


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def scenario_config(base: TrueFillConfig, override: dict[str, Any]) -> TrueFillConfig:
    payload = base.to_dict()
    payload.pop("scenarios", None)
    payload = deep_merge(payload, override)
    payload["scenarios"] = {}
    return config_from_dict(payload)

def load_config(path: str | Path) -> TrueFillConfig:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise TypeError("TrueFill config must be a YAML mapping")
    return config_from_dict(payload)
