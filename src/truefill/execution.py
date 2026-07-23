from __future__ import annotations

import math

import numpy as np

from .config import ExecutionConfig
from .markets.cn_a import limit_threshold
from .models import DailyBar, FillQuote, OrderStatus, RejectReason, SecurityStatus, Side


class DailyOpenExecutionModel:
    """Open-auction execution with all-day evidence used only to resolve fill outcome."""

    def __init__(self, config: ExecutionConfig):
        self.config = config

    def _limit_state(self, bar: DailyBar, status: SecurityStatus) -> dict[str, bool]:
        if not bar.has_valid_ohlc or not np.isfinite(bar.prev_close) or bar.prev_close <= 0:
            return {
                "open_up": False,
                "open_down": False,
                "one_word_up": False,
                "one_word_down": False,
            }
        threshold = float(limit_threshold(bar.instrument, is_st=status.is_st))
        nominal_limit = threshold + 0.005
        open_ret = bar.open / bar.prev_close - 1.0
        high_ret = bar.high / bar.prev_close - 1.0
        low_ret = bar.low / bar.prev_close - 1.0
        # Returns far outside the board limit are treated as no-limit listing/resumption days.
        no_limit_day = abs(open_ret) > nominal_limit + 0.015
        if no_limit_day:
            return {
                "open_up": False,
                "open_down": False,
                "one_word_up": False,
                "one_word_down": False,
            }
        return {
            "open_up": bool(open_ret >= threshold),
            "open_down": bool(open_ret <= -threshold),
            "one_word_up": bool(open_ret >= threshold and low_ret >= threshold),
            "one_word_down": bool(open_ret <= -threshold and high_ret <= -threshold),
        }

    def quote(
        self,
        side: Side,
        bar: DailyBar,
        status: SecurityStatus,
        requested_shares: int,
    ) -> FillQuote:
        requested_shares = max(int(requested_shares), 0)
        empty = dict(
            requested_shares=requested_shares,
            filled_shares=0,
            reference_price=float(bar.open),
            execution_price=np.nan,
            fill_kind="none",
        )
        if requested_shares <= 0:
            return FillQuote(OrderStatus.REJECTED, RejectReason.BELOW_ONE_LOT, **empty)
        if not bar.has_open:
            return FillQuote(OrderStatus.BLOCKED, RejectReason.MISSING_PRICE, **empty)
        if not np.isfinite(bar.amount) or bar.amount <= 0:
            return FillQuote(OrderStatus.BLOCKED, RejectReason.SUSPENDED, **empty)

        state = self._limit_state(bar, status)
        flags = {
            "one_word_limit_up": state["one_word_up"],
            "one_word_limit_down": state["one_word_down"],
            "open_limit_up": state["open_up"],
            "open_limit_down": state["open_down"],
        }
        if side == Side.BUY and state["one_word_up"] and self.config.block_one_word_limit_up:
            return FillQuote(
                OrderStatus.BLOCKED,
                RejectReason.ONE_WORD_LIMIT_UP,
                **empty,
                **flags,
            )
        if side == Side.SELL and state["one_word_down"] and self.config.block_one_word_limit_down:
            return FillQuote(
                OrderStatus.BLOCKED,
                RejectReason.ONE_WORD_LIMIT_DOWN,
                **empty,
                **flags,
            )

        opened_limit = (side == Side.BUY and state["open_up"]) or (side == Side.SELL and state["open_down"])
        requested_notional = requested_shares * float(bar.open)
        if opened_limit and bar.amount < requested_notional * float(self.config.opened_limit_min_amount_multiple):
            return FillQuote(
                OrderStatus.BLOCKED,
                RejectReason.OPENED_LIMIT_QUEUE,
                **empty,
                **flags,
                amount_participation=float(requested_notional / bar.amount),
            )

        slip = (self.config.buy_slippage_bps if side == Side.BUY else self.config.sell_slippage_bps) / 10000.0
        if side == Side.BUY:
            execution_price = float(bar.open) * (1.0 + float(slip))
            if np.isfinite(bar.high) and bar.high > 0:
                execution_price = min(execution_price, float(bar.high))
        else:
            execution_price = float(bar.open) * (1.0 - float(slip))
            if np.isfinite(bar.low) and bar.low > 0:
                execution_price = max(execution_price, float(bar.low))

        max_notional = float(bar.amount) * max(float(self.config.max_daily_amount_participation), 0.0)
        max_shares = int(math.floor(max_notional / execution_price / self.config.lot_size) * self.config.lot_size)
        filled_shares = requested_shares
        if max_shares < requested_shares:
            if not self.config.allow_partial_fills:
                return FillQuote(
                    OrderStatus.BLOCKED,
                    RejectReason.LIQUIDITY_CAP,
                    **empty,
                    **flags,
                    amount_participation=float(requested_notional / bar.amount),
                )
            filled_shares = max(max_shares, 0)
        if filled_shares <= 0:
            return FillQuote(
                OrderStatus.BLOCKED,
                RejectReason.LIQUIDITY_CAP,
                **empty,
                **flags,
                amount_participation=float(requested_notional / bar.amount),
            )
        fill_kind = "opened_limit_order" if opened_limit else "open_market_proxy"
        status_value = OrderStatus.FILLED if filled_shares == requested_shares else OrderStatus.PARTIAL
        return FillQuote(
            status=status_value,
            reason=RejectReason.NONE,
            requested_shares=requested_shares,
            filled_shares=filled_shares,
            reference_price=float(bar.open),
            execution_price=float(execution_price),
            fill_kind=fill_kind,
            amount_participation=float(filled_shares * execution_price / bar.amount),
            **flags,
        )
