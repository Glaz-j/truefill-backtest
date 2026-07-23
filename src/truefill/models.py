from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderStatus(str, Enum):
    FILLED = "FILLED"
    PARTIAL = "PARTIAL"
    BLOCKED = "BLOCKED"
    REJECTED = "REJECTED"


class RejectReason(str, Enum):
    NONE = ""
    MISSING_PRICE = "missing_price"
    SUSPENDED = "suspended_or_zero_amount"
    ONE_WORD_LIMIT_UP = "one_word_limit_up"
    ONE_WORD_LIMIT_DOWN = "one_word_limit_down"
    OPENED_LIMIT_QUEUE = "opened_limit_queue_insufficient"
    LIQUIDITY_CAP = "liquidity_participation_cap"
    CASH_SHORT = "insufficient_cash"
    BELOW_ONE_LOT = "below_one_lot"
    T_PLUS_ONE = "t_plus_one_not_sellable"


@dataclass(frozen=True)
class SecurityStatus:
    name: str = ""
    is_st: bool = False
    is_star_st_or_delisting: bool = False
    is_point_in_time: bool = False


@dataclass(frozen=True)
class DailyBar:
    date: pd.Timestamp
    instrument: str
    open: float = np.nan
    high: float = np.nan
    low: float = np.nan
    close: float = np.nan
    prev_close: float = np.nan
    volume: float = np.nan
    amount: float = np.nan
    qfq_open: float = np.nan

    @property
    def has_open(self) -> bool:
        return bool(np.isfinite(self.open) and self.open > 0)

    @property
    def has_valid_ohlc(self) -> bool:
        return bool(
            self.has_open
            and np.isfinite(self.high)
            and np.isfinite(self.low)
            and self.high > 0
            and self.low > 0
        )


@dataclass(frozen=True)
class FeeBreakdown:
    commission: float = 0.0
    transfer_fee: float = 0.0
    stamp_duty: float = 0.0

    @property
    def total(self) -> float:
        return float(self.commission + self.transfer_fee + self.stamp_duty)


@dataclass(frozen=True)
class FillQuote:
    status: OrderStatus
    reason: RejectReason
    requested_shares: int
    filled_shares: int
    reference_price: float
    execution_price: float
    fill_kind: str
    one_word_limit_up: bool = False
    one_word_limit_down: bool = False
    open_limit_up: bool = False
    open_limit_down: bool = False
    amount_participation: float = np.nan

    @property
    def filled(self) -> bool:
        return self.filled_shares > 0 and self.status in {OrderStatus.FILLED, OrderStatus.PARTIAL}


@dataclass
class Position:
    instrument: str
    shares: int
    sellable_shares: int
    acquired_date: pd.Timestamp
    last_mark_value: float
    last_raw_open: float
    last_qfq_open: float
