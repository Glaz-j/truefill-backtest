from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .config import TrueFillConfig
from .execution import DailyOpenExecutionModel
from .fees import AShareFeeModel
from .market import MarketDataPortal
from .models import (
    FillQuote,
    OrderStatus,
    Position,
    RejectReason,
    Side,
)
from .symbols import is_cn_a_equity, normalize_instrument


@dataclass
class TrueFillResult:
    scenario: str
    daily: pd.DataFrame
    orders: pd.DataFrame
    positions: pd.DataFrame
    selections: pd.DataFrame
    candidate_scan: pd.DataFrame
    audit: dict[str, Any]


class TrueFillEngine:
    def __init__(
        self,
        config: TrueFillConfig,
        market: MarketDataPortal,
        scenario: str = "truefill",
        execution_model: Any | None = None,
        fee_model: Any | None = None,
    ) -> None:
        self.config = config
        self.market = market
        self.scenario = str(scenario)
        self.execution = execution_model or DailyOpenExecutionModel(config.execution)
        self.fees = fee_model or AShareFeeModel(config.fees)
        if str(config.execution.trade_time).lower() != "open":
            raise ValueError("TrueFill v1 currently supports trade_time=open only")
        if int(config.signal.target_slots) <= 0:
            raise ValueError("target_slots must be positive")
        if int(config.execution.lot_size) <= 0:
            raise ValueError("lot_size must be positive")
        if int(config.execution.settlement_days) < 0:
            raise ValueError("settlement_days cannot be negative")
        if int(config.signal.selection_buffer_rank) < 0:
            raise ValueError("selection_buffer_rank cannot be negative")
        if 0 < int(config.signal.selection_buffer_rank) < int(config.signal.target_slots):
            raise ValueError("selection_buffer_rank must be zero or at least target_slots")
        if int(config.signal.rebalance_interval_signals) <= 0:
            raise ValueError("rebalance_interval_signals must be positive")
        if float(config.account.initial_cash) <= 0:
            raise ValueError("initial_cash must be positive")
        if config.signal.post_failure_replacement:
            raise NotImplementedError(
                "TrueFill intentionally forbids post-order replacement because it would use execution hindsight"
            )

    @staticmethod
    def _normalize_scores(scores: pd.Series | pd.DataFrame, score_column: str) -> pd.Series:
        if isinstance(scores, pd.DataFrame):
            score = scores[score_column] if score_column in scores.columns else scores.iloc[:, 0]
        else:
            score = scores
        if not isinstance(score.index, pd.MultiIndex):
            raise ValueError("TrueFill scores require MultiIndex(datetime, instrument)")
        score = score.astype("float64").replace([np.inf, -np.inf], np.nan).dropna().copy()
        dates = pd.to_datetime(score.index.get_level_values(0)).normalize()
        instruments = [normalize_instrument(value) for value in score.index.get_level_values(1)]
        score.index = pd.MultiIndex.from_arrays([dates, instruments], names=["datetime", "instrument"])
        return score[~score.index.duplicated(keep="last")].sort_index()

    def _symbol_allowed(self, instrument: str) -> bool:
        instrument = normalize_instrument(instrument)
        exchange = instrument[:2]
        code = instrument[2:]
        allowed = tuple(str(value).upper() for value in self.config.signal.allowed_prefixes)
        excluded_codes = tuple(str(value) for value in self.config.signal.excluded_code_prefixes)
        if allowed and exchange not in allowed:
            return False
        if code.startswith(excluded_codes):
            return False
        if not self.config.signal.equity_only:
            return True
        return is_cn_a_equity(instrument)

    def _select_targets(
        self,
        signal_date: pd.Timestamp,
        trade_date: pd.Timestamp,
        scores: pd.Series,
        positions: dict[str, Position] | None = None,
        signal_ordinal: int = 0,
    ) -> tuple[list[str], dict[str, int], list[dict[str, Any]], int, bool]:
        ordered = scores.sort_values(ascending=False, kind="stable")
        ordered.index = pd.Index([normalize_instrument(value) for value in ordered.index])
        ordered = ordered[~ordered.index.duplicated(keep="last")]
        rank_by_instrument = {instrument: rank for rank, instrument in enumerate(ordered.index, start=1)}
        targets: list[str] = []
        ranks: dict[str, int] = {}
        rows: list[dict[str, Any]] = []
        inspected: set[str] = set()
        positions = positions or {}
        interval = int(self.config.signal.rebalance_interval_signals)
        is_rebalance = signal_ordinal % interval == 0
        buffer_rank = int(self.config.signal.selection_buffer_rank)

        def inspect(instrument: str, value: float, rank: int, selected_reason: str) -> bool:
            instrument = normalize_instrument(instrument)
            symbol_allowed = self._symbol_allowed(instrument)
            status = self.market.status(trade_date, instrument)
            if self.config.data.require_point_in_time_status and symbol_allowed and not status.is_point_in_time:
                raise ValueError(
                    f"missing point-in-time security status for {instrument} on {trade_date.date()}"
                )
            reason = selected_reason
            if not symbol_allowed:
                reason = "outside_configured_universe"
            elif self.config.signal.filter_star_st_or_delisting and status.is_star_st_or_delisting:
                reason = "star_st_or_delisting"
            elif self.config.signal.filter_all_st and status.is_st:
                reason = "all_st"
            rows.append(
                {
                    "scenario": self.scenario,
                    "signal_date": signal_date,
                    "trade_date": trade_date,
                    "rank": int(rank),
                    "instrument": instrument,
                    "score": float(value),
                    "stock_name": status.name,
                    "is_st": bool(status.is_st),
                    "is_star_st_or_delisting": bool(status.is_star_st_or_delisting),
                    "is_point_in_time_status": bool(status.is_point_in_time),
                    "selection_reason": reason,
                }
            )
            inspected.add(instrument)
            return reason == selected_reason

        retained_candidates: list[tuple[int, str, float, str]] = []
        for instrument in positions:
            instrument = normalize_instrument(instrument)
            rank = rank_by_instrument.get(instrument)
            if rank is None:
                continue
            retain_off_cycle = not is_rebalance
            retain_in_buffer = buffer_rank > 0 and rank <= buffer_rank
            if not (retain_off_cycle or retain_in_buffer):
                continue
            reason = "retained_no_rebalance" if retain_off_cycle else "retained_buffer"
            retained_candidates.append((rank, instrument, float(ordered.loc[instrument]), reason))
        for rank, instrument, value, reason in sorted(retained_candidates):
            if not inspect(instrument, value, rank, reason):
                continue
            targets.append(instrument)
            ranks[instrument] = int(rank)
            if len(targets) >= int(self.config.signal.target_slots):
                break

        retained_count = len(targets)
        for rank, (instrument, value) in enumerate(ordered.items(), start=1):
            if len(targets) >= int(self.config.signal.target_slots):
                break
            instrument = normalize_instrument(instrument)
            if instrument in targets or instrument in inspected:
                continue
            if not inspect(instrument, float(value), rank, "selected"):
                continue
            targets.append(instrument)
            ranks[instrument] = int(rank)
            if len(targets) >= int(self.config.signal.target_slots):
                break
        return targets, ranks, rows, retained_count, is_rebalance

    def _mark_to_date(
        self,
        date: pd.Timestamp,
        cash: float,
        positions: dict[str, Position],
    ) -> tuple[float, float, float, dict[str, float]]:
        marks: dict[str, float] = {}
        reconciliation = 0.0
        for instrument, position in list(positions.items()):
            bar = self.market.bar(date, instrument)
            previous_value = float(position.last_mark_value)
            has_adjusted_marks = (
                np.isfinite(bar.qfq_open)
                and bar.qfq_open > 0
                and np.isfinite(position.last_qfq_open)
                and position.last_qfq_open > 0
            )
            if has_adjusted_marks:
                economic_value = previous_value * float(bar.qfq_open) / float(position.last_qfq_open)
            elif bar.has_open and np.isfinite(position.last_raw_open) and position.last_raw_open > 0:
                economic_value = previous_value * float(bar.open) / float(position.last_raw_open)
            else:
                economic_value = previous_value

            if bar.has_open:
                raw_value = int(position.shares) * float(bar.open)
                adjustment = float(economic_value - raw_value)
                cash += adjustment
                reconciliation += adjustment
                mark_value = raw_value
                position.last_raw_open = float(bar.open)
            else:
                mark_value = float(economic_value)
            if np.isfinite(bar.qfq_open) and bar.qfq_open > 0:
                position.last_qfq_open = float(bar.qfq_open)
            position.last_mark_value = float(mark_value)
            settlement_date = self.market.next_trade_date(
                position.acquired_date,
                int(self.config.execution.settlement_days),
            )
            if int(self.config.execution.settlement_days) <= 0 or (
                pd.notna(settlement_date) and pd.Timestamp(date).normalize() >= settlement_date
            ):
                position.sellable_shares = int(position.shares)
            marks[instrument] = float(mark_value)
        equity = float(cash + sum(marks.values()))
        return float(cash), equity, float(reconciliation), marks

    def _affordable_buy_shares(
        self,
        date: pd.Timestamp,
        bar_open: float,
        requested: int,
        cash_available: float,
    ) -> int:
        lot = max(int(self.config.execution.lot_size), 1)
        shares = int(requested // lot * lot)
        estimated_price = float(bar_open) * (1.0 + float(self.config.execution.buy_slippage_bps) / 10000.0)
        while shares > 0:
            notional = shares * estimated_price
            fees = self.fees.calculate(Side.BUY, date, notional)
            if notional + fees.total <= cash_available + 1e-8:
                return shares
            shares -= lot
        return 0

    def _order_row(
        self,
        signal_date: pd.Timestamp | pd.NaT,
        trade_date: pd.Timestamp,
        instrument: str,
        side: Side,
        quote: FillQuote,
        rank: int | None,
        fees: Any = None,
        cash_after: float = np.nan,
    ) -> dict[str, Any]:
        status = self.market.status(trade_date, instrument)
        fees = fees or self.fees.calculate(side, trade_date, 0.0)
        notional = float(quote.filled_shares * quote.execution_price) if quote.filled else 0.0
        slip_sign = 1.0 if side == Side.BUY else -1.0
        slippage = (
            quote.filled_shares * slip_sign * (quote.execution_price - quote.reference_price)
            if quote.filled
            else 0.0
        )
        return {
            "scenario": self.scenario,
            "signal_date": signal_date,
            "trade_date": trade_date,
            "instrument": instrument,
            "stock_name": status.name,
            "side": side.value,
            "rank": rank,
            "status": quote.status.value,
            "reason": quote.reason.value,
            "fill_kind": quote.fill_kind,
            "requested_shares": int(quote.requested_shares),
            "filled_shares": int(quote.filled_shares),
            "reference_price": float(quote.reference_price),
            "execution_price": float(quote.execution_price) if np.isfinite(quote.execution_price) else np.nan,
            "notional": notional,
            "commission": float(fees.commission),
            "transfer_fee": float(fees.transfer_fee),
            "stamp_duty": float(fees.stamp_duty),
            "total_fees": float(fees.total),
            "slippage_cost": float(slippage),
            "amount_participation": (
                float(quote.amount_participation)
                if np.isfinite(quote.amount_participation)
                else np.nan
            ),
            "one_word_limit_up": bool(quote.one_word_limit_up),
            "one_word_limit_down": bool(quote.one_word_limit_down),
            "open_limit_up": bool(quote.open_limit_up),
            "open_limit_down": bool(quote.open_limit_down),
            "cash_after": float(cash_after),
            "is_point_in_time_status": bool(status.is_point_in_time),
        }

    def _execute_sell(
        self,
        signal_date: pd.Timestamp | pd.NaT,
        trade_date: pd.Timestamp,
        instrument: str,
        requested: int,
        position: Position,
        rank: int | None,
        cash: float,
    ) -> tuple[float, dict[str, Any]]:
        requested = min(int(requested), int(position.sellable_shares))
        if requested <= 0:
            bar = self.market.bar(trade_date, instrument)
            quote = FillQuote(
                status=OrderStatus.BLOCKED,
                reason=RejectReason.T_PLUS_ONE,
                requested_shares=max(int(requested), 0),
                filled_shares=0,
                reference_price=float(bar.open),
                execution_price=np.nan,
                fill_kind="none",
            )
            return cash, self._order_row(signal_date, trade_date, instrument, Side.SELL, quote, rank, cash_after=cash)
        bar = self.market.bar(trade_date, instrument)
        status = self.market.status(trade_date, instrument)
        quote = self.execution.quote(Side.SELL, bar, status, requested)
        fees = (
            self.fees.calculate(
                Side.SELL,
                trade_date,
                quote.filled_shares * quote.execution_price,
            )
            if quote.filled
            else None
        )
        if quote.filled:
            notional = quote.filled_shares * quote.execution_price
            cash += notional - fees.total
            position.shares -= int(quote.filled_shares)
            position.sellable_shares -= int(quote.filled_shares)
            if bar.has_open:
                position.last_mark_value = max(
                    float(position.last_mark_value) - quote.filled_shares * float(bar.open),
                    0.0,
                )
        return cash, self._order_row(signal_date, trade_date, instrument, Side.SELL, quote, rank, fees, cash)

    def _execute_buy(
        self,
        signal_date: pd.Timestamp,
        trade_date: pd.Timestamp,
        instrument: str,
        requested: int,
        rank: int,
        cash: float,
        reserve: float,
        positions: dict[str, Position],
    ) -> tuple[float, dict[str, Any]]:
        bar = self.market.bar(trade_date, instrument)
        requested = self._affordable_buy_shares(
            trade_date,
            bar.open,
            requested,
            max(cash - reserve, 0.0),
        ) if bar.has_open else int(requested)
        if requested <= 0:
            quote = FillQuote(
                status=OrderStatus.REJECTED,
                reason=RejectReason.CASH_SHORT,
                requested_shares=0,
                filled_shares=0,
                reference_price=float(bar.open),
                execution_price=np.nan,
                fill_kind="none",
            )
            return cash, self._order_row(signal_date, trade_date, instrument, Side.BUY, quote, rank, cash_after=cash)
        status = self.market.status(trade_date, instrument)
        quote = self.execution.quote(Side.BUY, bar, status, requested)
        fees = (
            self.fees.calculate(
                Side.BUY,
                trade_date,
                quote.filled_shares * quote.execution_price,
            )
            if quote.filled
            else None
        )
        if quote.filled:
            notional = quote.filled_shares * quote.execution_price
            total = notional + fees.total
            if total > cash - reserve + 1e-8:
                quote = FillQuote(
                    status=OrderStatus.REJECTED,
                    reason=RejectReason.CASH_SHORT,
                    requested_shares=int(requested),
                    filled_shares=0,
                    reference_price=float(bar.open),
                    execution_price=np.nan,
                    fill_kind="none",
                )
                fees = None
            else:
                cash -= total
                mark_add = quote.filled_shares * float(bar.open)
                if instrument in positions:
                    position = positions[instrument]
                    position.shares += int(quote.filled_shares)
                    position.last_mark_value += mark_add
                    position.last_raw_open = float(bar.open)
                    if np.isfinite(bar.qfq_open) and bar.qfq_open > 0:
                        position.last_qfq_open = float(bar.qfq_open)
                else:
                    positions[instrument] = Position(
                        instrument=instrument,
                        shares=int(quote.filled_shares),
                        sellable_shares=(
                            int(quote.filled_shares)
                            if int(self.config.execution.settlement_days) <= 0
                            else 0
                        ),
                        acquired_date=pd.Timestamp(trade_date).normalize(),
                        last_mark_value=float(mark_add),
                        last_raw_open=float(bar.open),
                        last_qfq_open=float(bar.qfq_open),
                    )
        return cash, self._order_row(signal_date, trade_date, instrument, Side.BUY, quote, rank, fees, cash)

    def run(self, scores: pd.Series | pd.DataFrame) -> TrueFillResult:
        score = self._normalize_scores(scores, self.config.signal.score_column)
        dates = score.index.get_level_values("datetime")
        mask = (dates >= pd.Timestamp(self.config.signal.start)) & (dates <= pd.Timestamp(self.config.signal.end))
        score = score.loc[mask]
        if score.empty:
            raise ValueError("no scores remain inside the configured signal date range")

        schedule: list[tuple[pd.Timestamp, pd.Timestamp, pd.Series]] = []
        for signal_date, group in score.groupby(level="datetime", sort=True):
            trade_date = self.market.next_trade_date(pd.Timestamp(signal_date), 1)
            if pd.isna(trade_date):
                continue
            day_score = group.droplevel("datetime")
            schedule.append((pd.Timestamp(signal_date).normalize(), pd.Timestamp(trade_date).normalize(), day_score))
        if not schedule:
            raise ValueError("no executable T+1 trade dates are available")
        pit_coverage = self.market.point_in_time_coverage([trade_date for _, trade_date, _ in schedule])
        if self.config.data.require_point_in_time_status and (
            not np.isfinite(pit_coverage) or pit_coverage < 1.0
        ):
            raise ValueError(f"point-in-time security-status coverage is incomplete: {pit_coverage:.2%}")

        cash = float(self.config.account.initial_cash)
        positions: dict[str, Position] = {}
        previous_after_trade_equity = float(self.config.account.initial_cash)
        daily_rows: list[dict[str, Any]] = []
        order_rows: list[dict[str, Any]] = []
        position_rows: list[dict[str, Any]] = []
        selection_rows: list[dict[str, Any]] = []
        candidate_rows: list[dict[str, Any]] = []

        for signal_ordinal, (signal_date, trade_date, day_score) in enumerate(schedule):
            cash, pretrade_equity, reconciliation, _marks = self._mark_to_date(trade_date, cash, positions)
            targets, ranks, scan, retained_count, is_rebalance = self._select_targets(
                signal_date,
                trade_date,
                day_score,
                positions=positions,
                signal_ordinal=signal_ordinal,
            )
            candidate_rows.extend(scan)
            reserve = max(
                float(self.config.account.reserve_cash),
                pretrade_equity * float(self.config.account.reserve_cash_ratio),
            )
            deployable = max(pretrade_equity - reserve, 0.0)
            slot_value = deployable / max(int(self.config.signal.target_slots), 1)
            lot = max(int(self.config.execution.lot_size), 1)
            desired: dict[str, int] = {}
            retained_symbols = set(targets[:retained_count])
            for instrument in targets:
                bar = self.market.bar(trade_date, instrument)
                current = int(positions.get(instrument).shares) if instrument in positions else 0
                if current > 0 and instrument in retained_symbols and not self.config.signal.resize_retained_positions:
                    shares = current
                elif bar.has_open:
                    shares = int(math.floor(slot_value / float(bar.open) / lot) * lot)
                    if current > 0 and shares <= 0:
                        shares = current
                else:
                    shares = current if current > 0 else lot
                desired[instrument] = int(shares)

            day_order_start = len(order_rows)
            for instrument in sorted(list(positions)):
                position = positions[instrument]
                wanted = int(desired.get(instrument, 0))
                requested = max(int(position.shares) - wanted, 0)
                if requested <= 0:
                    continue
                cash, row = self._execute_sell(
                    signal_date,
                    trade_date,
                    instrument,
                    requested,
                    position,
                    ranks.get(instrument),
                    cash,
                )
                order_rows.append(row)
                if position.shares <= 0:
                    positions.pop(instrument, None)

            for instrument in targets:
                current = int(positions[instrument].shares) if instrument in positions else 0
                requested = max(int(desired.get(instrument, 0)) - current, 0)
                if requested <= 0:
                    if current <= 0 and int(desired.get(instrument, 0)) <= 0:
                        bar = self.market.bar(trade_date, instrument)
                        quote = FillQuote(
                            status=OrderStatus.REJECTED,
                            reason=RejectReason.BELOW_ONE_LOT,
                            requested_shares=0,
                            filled_shares=0,
                            reference_price=float(bar.open),
                            execution_price=np.nan,
                            fill_kind="none",
                        )
                        order_rows.append(
                            self._order_row(
                                signal_date,
                                trade_date,
                                instrument,
                                Side.BUY,
                                quote,
                                ranks[instrument],
                                cash_after=cash,
                            )
                        )
                    continue
                cash, row = self._execute_buy(
                    signal_date,
                    trade_date,
                    instrument,
                    requested,
                    ranks[instrument],
                    cash,
                    reserve,
                    positions,
                )
                order_rows.append(row)

            holdings_value = float(sum(position.last_mark_value for position in positions.values()))
            after_trade_equity = float(cash + holdings_value)
            day_orders = order_rows[day_order_start:]
            day_fees = float(sum(row["total_fees"] for row in day_orders))
            day_slippage = float(sum(row["slippage_cost"] for row in day_orders))
            turnover = float(sum(row["filled_shares"] * row["reference_price"] for row in day_orders))
            net_ret = after_trade_equity / previous_after_trade_equity - 1.0
            daily_rows.append(
                {
                    "scenario": self.scenario,
                    "signal_date": signal_date,
                    "trade_date": trade_date,
                    "event": "rebalance",
                    "previous_after_trade_equity": previous_after_trade_equity,
                    "pretrade_equity": pretrade_equity,
                    "after_trade_equity": after_trade_equity,
                    "net_ret": net_ret,
                    "holding_pnl": pretrade_equity - previous_after_trade_equity,
                    "fees": day_fees,
                    "slippage_cost": day_slippage,
                    "turnover_notional": turnover,
                    "turnover_ratio": turnover / pretrade_equity if pretrade_equity > 0 else np.nan,
                    "cash": cash,
                    "cash_ratio": cash / after_trade_equity if after_trade_equity > 0 else np.nan,
                    "hold_count": int(len(positions)),
                    "target_count": int(len(targets)),
                    "filled_buys": int(sum(row["side"] == "BUY" and row["filled_shares"] > 0 for row in day_orders)),
                    "filled_sells": int(sum(row["side"] == "SELL" and row["filled_shares"] > 0 for row in day_orders)),
                    "blocked_orders": int(sum(row["status"] in {"BLOCKED", "REJECTED"} for row in day_orders)),
                    "corporate_action_reconciliation": reconciliation,
                    "scheduled_rebalance": bool(is_rebalance),
                    "retained_target_count": int(retained_count),
                }
            )
            selection_rows.append(
                {
                    "scenario": self.scenario,
                    "signal_date": signal_date,
                    "trade_date": trade_date,
                    "target_symbols": ";".join(targets),
                    "target_ranks": ";".join(str(ranks[value]) for value in targets),
                    "target_count": len(targets),
                    "slot_value": slot_value,
                    "reserve_cash_target": reserve,
                    "post_failure_replacement": False,
                    "scheduled_rebalance": bool(is_rebalance),
                    "retained_target_count": int(retained_count),
                    "selection_buffer_rank": int(self.config.signal.selection_buffer_rank),
                    "rebalance_interval_signals": int(self.config.signal.rebalance_interval_signals),
                    "resize_retained_positions": bool(self.config.signal.resize_retained_positions),
                }
            )
            for instrument, position in positions.items():
                status = self.market.status(trade_date, instrument)
                position_rows.append(
                    {
                        "scenario": self.scenario,
                        "signal_date": signal_date,
                        "trade_date": trade_date,
                        "instrument": instrument,
                        "stock_name": status.name,
                        "shares": int(position.shares),
                        "sellable_shares": int(position.sellable_shares),
                        "mark_value": float(position.last_mark_value),
                        "is_target": instrument in targets,
                    }
                )
            previous_after_trade_equity = after_trade_equity

        terminal_date = self.market.next_trade_date(schedule[-1][1], 1)
        terminal_residual_positions = 0
        if pd.notna(terminal_date):
            terminal_date = pd.Timestamp(terminal_date).normalize()
            cash, preterminal_equity, reconciliation, _marks = self._mark_to_date(terminal_date, cash, positions)
            day_order_start = len(order_rows)
            if self.config.account.liquidate_at_end:
                for instrument in sorted(list(positions)):
                    position = positions[instrument]
                    cash, row = self._execute_sell(
                        pd.NaT,
                        terminal_date,
                        instrument,
                        int(position.shares),
                        position,
                        None,
                        cash,
                    )
                    order_rows.append(row)
                    if position.shares <= 0:
                        positions.pop(instrument, None)
            residual_value = float(sum(position.last_mark_value for position in positions.values()))
            terminal_residual_positions = int(len(positions))
            final_equity = float(cash + residual_value)
            day_orders = order_rows[day_order_start:]
            day_fees = float(sum(row["total_fees"] for row in day_orders))
            day_slippage = float(sum(row["slippage_cost"] for row in day_orders))
            turnover = float(sum(row["filled_shares"] * row["reference_price"] for row in day_orders))
            daily_rows.append(
                {
                    "scenario": self.scenario,
                    "signal_date": pd.NaT,
                    "trade_date": terminal_date,
                    "event": "terminal_liquidation" if self.config.account.liquidate_at_end else "terminal_mark",
                    "previous_after_trade_equity": previous_after_trade_equity,
                    "pretrade_equity": preterminal_equity,
                    "after_trade_equity": final_equity,
                    "net_ret": final_equity / previous_after_trade_equity - 1.0,
                    "holding_pnl": preterminal_equity - previous_after_trade_equity,
                    "fees": day_fees,
                    "slippage_cost": day_slippage,
                    "turnover_notional": turnover,
                    "turnover_ratio": turnover / preterminal_equity if preterminal_equity > 0 else np.nan,
                    "cash": cash,
                    "cash_ratio": cash / final_equity if final_equity > 0 else np.nan,
                    "hold_count": len(positions),
                    "target_count": 0,
                    "filled_buys": 0,
                    "filled_sells": int(sum(row["side"] == "SELL" and row["filled_shares"] > 0 for row in day_orders)),
                    "blocked_orders": int(sum(row["status"] in {"BLOCKED", "REJECTED"} for row in day_orders)),
                    "corporate_action_reconciliation": reconciliation,
                }
            )

        daily = pd.DataFrame(daily_rows)
        orders = pd.DataFrame(order_rows)
        positions_frame = pd.DataFrame(position_rows)
        selections = pd.DataFrame(selection_rows)
        candidates = pd.DataFrame(candidate_rows)
        candidate_name_rows = (
            candidates.loc[candidates["selection_reason"].ne("outside_configured_universe")]
            if not candidates.empty
            else candidates
        )
        candidate_pairs = (
            list(
                zip(
                    pd.to_datetime(candidate_name_rows["trade_date"]),
                    candidate_name_rows["instrument"],
                    strict=True,
                )
            )
            if not candidate_name_rows.empty
            else []
        )
        target_pairs = [
            (pd.Timestamp(row["trade_date"]), instrument)
            for row in selection_rows
            for instrument in str(row["target_symbols"]).split(";")
            if instrument
        ]
        candidate_pit_coverage = self.market.point_in_time_pair_coverage(candidate_pairs)
        target_pit_coverage = self.market.point_in_time_pair_coverage(target_pairs)

        invariant_violations: list[str] = []
        cash_floor = float(pd.to_numeric(daily.get("cash"), errors="coerce").min()) if not daily.empty else cash
        if not np.isfinite(cash_floor) or cash_floor < -1e-6:
            invariant_violations.append(f"negative_or_invalid_cash:{cash_floor}")
        equity_values = pd.to_numeric(daily.get("after_trade_equity"), errors="coerce")
        if len(equity_values) and (not np.isfinite(equity_values).all() or (equity_values <= 0).any()):
            invariant_violations.append("nonpositive_or_invalid_equity")
        lot = max(int(self.config.execution.lot_size), 1)
        filled = (
            pd.to_numeric(orders["filled_shares"], errors="coerce").fillna(0).astype(int)
            if "filled_shares" in orders
            else pd.Series(dtype="int64")
        )
        order_lot_violations = int(((filled > 0) & (filled % lot != 0)).sum()) if not orders.empty else 0
        if order_lot_violations:
            invariant_violations.append(f"order_lot_violations:{order_lot_violations}")
        position_shares = (
            pd.to_numeric(positions_frame["shares"], errors="coerce").fillna(0).astype(int)
            if "shares" in positions_frame
            else pd.Series(dtype="int64")
        )
        position_lot_violations = (
            int(((position_shares > 0) & (position_shares % lot != 0)).sum())
            if not positions_frame.empty
            else 0
        )
        if position_lot_violations:
            invariant_violations.append(f"position_lot_violations:{position_lot_violations}")
        max_target_count = int(selections["target_count"].max()) if not selections.empty else 0
        if max_target_count > int(self.config.signal.target_slots):
            invariant_violations.append(f"target_count_exceeded:{max_target_count}")
        if self.config.data.require_point_in_time_status and (
            not np.isfinite(candidate_pit_coverage) or candidate_pit_coverage < 1.0
        ):
            invariant_violations.append(f"candidate_pit_coverage:{candidate_pit_coverage}")
        if invariant_violations:
            raise RuntimeError(f"TrueFill invariant failure: {invariant_violations}")

        audit = {
            "scenario": self.scenario,
            "signal_dates": int(len(schedule)),
            "first_signal_date": schedule[0][0],
            "last_signal_date": schedule[-1][0],
            "first_trade_date": schedule[0][1],
            "last_trade_date": schedule[-1][1],
            "terminal_date": terminal_date,
            "point_in_time_status_date_coverage": pit_coverage,
            "point_in_time_status_candidate_coverage": candidate_pit_coverage,
            "point_in_time_status_target_coverage": target_pit_coverage,
            "terminal_residual_positions": terminal_residual_positions,
            "lookahead_in_signal": False,
            "post_failure_replacement": False,
            "execution_outcome_uses_full_day_ohlc_amount": True,
            "invariants_passed": True,
            "invariant_violations": [],
            "minimum_cash": cash_floor,
            "maximum_target_count": max_target_count,
            "order_lot_violations": order_lot_violations,
            "position_lot_violations": position_lot_violations,
            "selection_buffer_rank": int(self.config.signal.selection_buffer_rank),
            "rebalance_interval_signals": int(self.config.signal.rebalance_interval_signals),
            "resize_retained_positions": bool(self.config.signal.resize_retained_positions),
            "scheduled_rebalances": int(
                sum(bool(row.get("scheduled_rebalance", True)) for row in selection_rows)
            ),
            "retained_target_slots": int(sum(int(row.get("retained_target_count", 0)) for row in selection_rows)),
        }
        return TrueFillResult(
            scenario=self.scenario,
            daily=daily,
            orders=orders,
            positions=positions_frame,
            selections=selections,
            candidate_scan=candidates,
            audit=audit,
        )
