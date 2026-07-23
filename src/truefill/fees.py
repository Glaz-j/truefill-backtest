from __future__ import annotations

import pandas as pd

from .config import FeeConfig
from .models import FeeBreakdown, Side


class AShareFeeModel:
    """Broker fee model with date-aware sell-side stamp duty."""

    def __init__(self, config: FeeConfig):
        self.config = config

    def stamp_duty_rate(self, date: pd.Timestamp) -> float:
        if pd.Timestamp(date).normalize() >= pd.Timestamp("2023-08-28"):
            return float(self.config.stamp_duty_rate_from_2023_08_28)
        return float(self.config.stamp_duty_rate_before_2023_08_28)

    def calculate(self, side: Side, date: pd.Timestamp, notional: float) -> FeeBreakdown:
        notional = max(float(notional), 0.0)
        if notional <= 0:
            return FeeBreakdown()
        commission = max(
            notional * float(self.config.commission_rate),
            float(self.config.minimum_commission),
        )
        transfer_fee = notional * float(self.config.transfer_fee_rate)
        stamp_duty = notional * self.stamp_duty_rate(date) if side == Side.SELL else 0.0
        return FeeBreakdown(
            commission=float(commission),
            transfer_fee=float(transfer_fee),
            stamp_duty=float(stamp_duty),
        )
