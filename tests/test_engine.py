from __future__ import annotations

import numpy as np
import pandas as pd

from truefill.config import config_from_dict
from truefill.engine import TrueFillEngine
from truefill.fees import AShareFeeModel
from truefill.market import MarketDataPortal, SecurityStatusStore
from truefill.models import SecurityStatus, Side


class FakeNames:
    def __init__(self, by_key: dict[tuple[pd.Timestamp, str], SecurityStatus] | None = None):
        self.by_key = by_key or {}
        self.covered_dates = {key[0] for key in self.by_key}

    def get(self, date: pd.Timestamp, instrument: str) -> SecurityStatus:
        return self.by_key.get((pd.Timestamp(date).normalize(), str(instrument)), SecurityStatus(is_point_in_time=True))

    def pair_coverage(self, pairs: list[tuple[pd.Timestamp, str]]) -> float:
        pairs = list(pairs)
        if not pairs:
            return np.nan
        return float(np.mean([self.get(date, instrument).is_point_in_time for date, instrument in pairs]))


def make_market(
    dates: list[str],
    bars: dict[str, dict[str, list[float]]],
    names: FakeNames | None = None,
) -> MarketDataPortal:
    index = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    fields = {field: pd.DataFrame(index=index) for field in ["open", "high", "low", "close", "volume", "amount"]}
    qfq = pd.DataFrame(index=index)
    for instrument, values in bars.items():
        for field in fields:
            default = (
                values["open"]
                if field != "amount"
                else [1_000_000.0] * len(index)
            )
            fields[field][instrument] = values.get(field, default)
        qfq[instrument] = values.get("qfq_open", values["open"])
    return MarketDataPortal(index, fields, qfq, names or FakeNames())


def make_config(**overrides):
    payload = {
        "signal": {
            "start": "2026-01-02",
            "end": "2026-01-10",
            "target_slots": 1,
            "filter_star_st_or_delisting": True,
            "filter_all_st": False,
            "allowed_prefixes": ["SH", "SZ"],
            "excluded_code_prefixes": [],
            "post_failure_replacement": False,
        },
        "account": {"initial_cash": 10000.0, "liquidate_at_end": True},
        "execution": {
            "lot_size": 100,
            "settlement_days": 1,
            "buy_slippage_bps": 0.0,
            "sell_slippage_bps": 0.0,
            "block_one_word_limit_up": True,
            "block_one_word_limit_down": True,
            "opened_limit_min_amount_multiple": 0.0,
            "max_daily_amount_participation": 1.0,
            "allow_partial_fills": False,
        },
        "fees": {
            "commission_rate": 0.0,
            "minimum_commission": 0.0,
            "transfer_fee_rate": 0.0,
            "stamp_duty_rate_before_2023_08_28": 0.0,
            "stamp_duty_rate_from_2023_08_28": 0.0,
        },
    }
    for section, values in overrides.items():
        payload.setdefault(section, {}).update(values)
    return config_from_dict(payload)


def score_frame(rows: list[tuple[str, str, float]]) -> pd.Series:
    index = pd.MultiIndex.from_tuples(
        [(pd.Timestamp(date), instrument) for date, instrument, _ in rows],
        names=["datetime", "instrument"],
    )
    return pd.Series([value for _, _, value in rows], index=index, name="score")


def test_security_status_store_distinguishes_static_and_point_in_time_rows():
    store = SecurityStatusStore(
        pd.DataFrame(
            {
                "date": [None, "2026-01-06"],
                "instrument": ["SH600001", "SH600001"],
                "name": ["CURRENT NAME", "HISTORICAL NAME"],
            }
        )
    )

    static = store.get(pd.Timestamp("2026-01-05"), "SH600001")
    point_in_time = store.get(pd.Timestamp("2026-01-06"), "SH600001")
    assert static.name == "CURRENT NAME"
    assert static.is_point_in_time is False
    assert point_in_time.name == "HISTORICAL NAME"
    assert point_in_time.is_point_in_time is True
    assert store.pair_coverage([(pd.Timestamp("2026-01-05"), "SH600001")]) == 0.0


def test_t_signal_trades_next_open_and_realizes_next_open_return():
    market = make_market(
        ["2026-01-02", "2026-01-05", "2026-01-06"],
        {
            "SH600001": {
                "open": [10.0, 10.0, 11.0],
                "high": [10.0, 10.2, 11.1],
                "low": [10.0, 9.9, 10.9],
                "close": [10.0, 10.0, 11.0],
                "amount": [1_000_000.0] * 3,
                "qfq_open": [10.0, 10.0, 11.0],
            }
        },
    )
    result = TrueFillEngine(make_config(), market).run(score_frame([("2026-01-02", "SH600001", 1.0)]))
    assert result.orders.iloc[0]["trade_date"] == pd.Timestamp("2026-01-05")
    assert result.orders.iloc[0]["filled_shares"] == 1000
    assert np.isclose(result.daily.iloc[-1]["after_trade_equity"], 11000.0)
    assert np.isclose(result.daily["net_ret"].add(1.0).prod() - 1.0, 0.10)
    assert result.audit["invariants_passed"] is True
    assert result.audit["order_lot_violations"] == 0


def test_one_word_limit_up_blocks_top_name_without_replacement():
    market = make_market(
        ["2026-01-02", "2026-01-05", "2026-01-06"],
        {
            "SH600001": {
                "open": [10.0, 11.0, 11.0],
                "high": [10.0, 11.0, 11.0],
                "low": [10.0, 11.0, 11.0],
                "close": [10.0, 11.0, 11.0],
                "amount": [1_000_000.0] * 3,
            },
            "SH600002": {
                "open": [10.0, 10.0, 10.0],
                "high": [10.0, 10.1, 10.1],
                "low": [10.0, 9.9, 9.9],
                "close": [10.0, 10.0, 10.0],
                "amount": [1_000_000.0] * 3,
            },
        },
    )
    scores = score_frame(
        [
            ("2026-01-02", "SH600001", 2.0),
            ("2026-01-02", "SH600002", 1.0),
        ]
    )
    result = TrueFillEngine(make_config(), market).run(scores)
    buy = result.orders.loc[result.orders["side"].eq("BUY")].iloc[0]
    assert buy["instrument"] == "SH600001"
    assert buy["status"] == "BLOCKED"
    assert buy["reason"] == "one_word_limit_up"
    assert "SH600002" not in set(result.orders["instrument"])


def test_star_st_is_prefiltered_before_targets_are_frozen():
    trade_date = pd.Timestamp("2026-01-05")
    names = FakeNames(
        {
            (trade_date, "SH600001"): SecurityStatus("*ST TEST", True, True, True),
            (trade_date, "SH600002"): SecurityStatus("NORMAL", False, False, True),
        }
    )
    market = make_market(
        ["2026-01-02", "2026-01-05", "2026-01-06"],
        {
            symbol: {
                "open": [10.0, 10.0, 10.0],
                "high": [10.0, 10.1, 10.1],
                "low": [10.0, 9.9, 9.9],
                "close": [10.0, 10.0, 10.0],
                "amount": [1_000_000.0] * 3,
            }
            for symbol in ["SH600001", "SH600002"]
        },
        names,
    )
    scores = score_frame(
        [
            ("2026-01-02", "SH600001", 2.0),
            ("2026-01-02", "SH600002", 1.0),
        ]
    )
    result = TrueFillEngine(make_config(), market).run(scores)
    assert result.selections.iloc[0]["target_symbols"] == "SH600002"
    assert result.candidate_scan.iloc[0]["selection_reason"] == "star_st_or_delisting"


def test_one_word_limit_down_carries_position_instead_of_fabricating_sell():
    market = make_market(
        ["2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07"],
        {
            "SH600001": {
                "open": [10.0, 10.0, 9.0, 8.8],
                "high": [10.0, 10.2, 9.0, 9.0],
                "low": [10.0, 9.9, 9.0, 8.7],
                "close": [10.0, 10.0, 9.0, 8.8],
                "amount": [1_000_000.0] * 4,
                "qfq_open": [10.0, 10.0, 9.0, 8.8],
            },
            "SH600002": {
                "open": [10.0, 10.0, 10.0, 10.0],
                "high": [10.0, 10.1, 10.1, 10.1],
                "low": [10.0, 9.9, 9.9, 9.9],
                "close": [10.0, 10.0, 10.0, 10.0],
                "amount": [1_000_000.0] * 4,
            },
        },
    )
    scores = score_frame(
        [
            ("2026-01-02", "SH600001", 2.0),
            ("2026-01-05", "SH600002", 2.0),
            ("2026-01-05", "SH600001", 1.0),
        ]
    )
    result = TrueFillEngine(make_config(), market).run(scores)
    blocked = result.orders.loc[
        result.orders["side"].eq("SELL") & result.orders["reason"].eq("one_word_limit_down")
    ]
    assert len(blocked) == 1
    assert blocked.iloc[0]["filled_shares"] == 0
    assert result.audit["terminal_residual_positions"] == 0


def test_fee_model_applies_minimum_commission_transfer_and_sell_stamp():
    cfg = make_config(
        fees={
            "commission_rate": 0.00025,
            "minimum_commission": 5.0,
            "transfer_fee_rate": 0.00001,
            "stamp_duty_rate_from_2023_08_28": 0.0005,
        }
    )
    model = AShareFeeModel(cfg.fees)
    buy = model.calculate(Side.BUY, pd.Timestamp("2026-01-05"), 10000.0)
    sell = model.calculate(Side.SELL, pd.Timestamp("2026-01-05"), 10000.0)
    assert np.isclose(buy.commission, 5.0)
    assert np.isclose(buy.transfer_fee, 0.1)
    assert np.isclose(buy.stamp_duty, 0.0)
    assert np.isclose(sell.stamp_duty, 5.0)


def test_opened_limit_board_requires_configured_queue_amount():
    market = make_market(
        ["2026-01-02", "2026-01-05", "2026-01-06"],
        {
            "SH600001": {
                "open": [10.0, 11.0, 11.0],
                "high": [10.0, 11.0, 11.1],
                "low": [10.0, 10.5, 10.9],
                "close": [10.0, 10.8, 11.0],
                "amount": [1_000_000.0, 50_000.0, 1_000_000.0],
            }
        },
    )
    cfg = make_config(execution={"opened_limit_min_amount_multiple": 20.0})
    result = TrueFillEngine(cfg, market).run(score_frame([("2026-01-02", "SH600001", 1.0)]))
    buy = result.orders.loc[result.orders["side"].eq("BUY")].iloc[0]
    assert buy["status"] == "BLOCKED"
    assert buy["reason"] == "opened_limit_queue_insufficient"


def test_required_point_in_time_status_fails_closed():
    class MissingNames(FakeNames):
        def get(self, date: pd.Timestamp, instrument: str) -> SecurityStatus:
            return SecurityStatus(name="CURRENT NAME", is_point_in_time=False)

    market = make_market(
        ["2026-01-02", "2026-01-05", "2026-01-06"],
        {
            "SH600001": {
                "open": [10.0, 10.0, 10.0],
                "high": [10.0, 10.1, 10.1],
                "low": [10.0, 9.9, 9.9],
                "close": [10.0, 10.0, 10.0],
                "amount": [1_000_000.0] * 3,
            }
        },
        MissingNames(
            {
                (
                    pd.Timestamp("2026-01-05"),
                    "SH600999",
                ): SecurityStatus(name="OTHER", is_point_in_time=True)
            }
        ),
    )
    cfg = make_config(data={"require_point_in_time_status": True})
    with np.testing.assert_raises_regex(ValueError, "missing point-in-time security status"):
        TrueFillEngine(cfg, market).run(score_frame([("2026-01-02", "SH600001", 1.0)]))


def test_target_too_expensive_for_one_slot_is_logged_as_below_one_lot():
    market = make_market(
        ["2026-01-02", "2026-01-05", "2026-01-06"],
        {
            "SH600001": {
                "open": [200.0, 200.0, 200.0],
                "high": [201.0, 201.0, 201.0],
                "low": [199.0, 199.0, 199.0],
                "close": [200.0, 200.0, 200.0],
                "amount": [10_000_000.0] * 3,
            }
        },
    )
    result = TrueFillEngine(make_config(), market).run(score_frame([("2026-01-02", "SH600001", 1.0)]))
    buy = result.orders.loc[result.orders["side"].eq("BUY")].iloc[0]
    assert buy["status"] == "REJECTED"
    assert buy["reason"] == "below_one_lot"
    assert result.daily.iloc[0]["cash"] == 10000.0


def test_limit_detection_uses_last_valid_close_across_suspension():
    market = make_market(
        ["2026-01-01", "2026-01-02", "2026-01-05", "2026-01-06"],
        {
            "SH600001": {
                "open": [10.0, np.nan, 11.0, 11.0],
                "high": [10.0, np.nan, 11.0, 11.1],
                "low": [10.0, np.nan, 11.0, 10.9],
                "close": [10.0, np.nan, 11.0, 11.0],
                "amount": [1_000_000.0, 0.0, 1_000_000.0, 1_000_000.0],
            }
        },
    )
    result = TrueFillEngine(make_config(), market).run(score_frame([("2026-01-02", "SH600001", 1.0)]))
    buy = result.orders.loc[result.orders["side"].eq("BUY")].iloc[0]
    assert buy["reason"] == "one_word_limit_up"


def test_non_trading_signal_date_is_not_silently_shifted():
    market = make_market(
        ["2026-01-02", "2026-01-05", "2026-01-06"],
        {
            "SH600001": {
                "open": [10.0, 10.0, 10.0],
                "high": [10.1, 10.1, 10.1],
                "low": [9.9, 9.9, 9.9],
                "close": [10.0, 10.0, 10.0],
                "amount": [1_000_000.0] * 3,
            }
        },
    )
    with np.testing.assert_raises_regex(ValueError, "no executable T\\+1 trade dates"):
        TrueFillEngine(make_config(), market).run(score_frame([("2026-01-03", "SH600001", 1.0)]))


def test_rank_buffer_retains_an_incumbent_inside_the_buffer():
    market = make_market(
        ["2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07"],
        {
            symbol: {
                "open": [10.0] * 4,
                "high": [10.1] * 4,
                "low": [9.9] * 4,
                "close": [10.0] * 4,
                "amount": [1_000_000.0] * 4,
            }
            for symbol in ["SH600001", "SH600002"]
        },
    )
    scores = score_frame(
        [
            ("2026-01-02", "SH600001", 2.0),
            ("2026-01-02", "SH600002", 1.0),
            ("2026-01-05", "SH600001", 1.0),
            ("2026-01-05", "SH600002", 2.0),
        ]
    )
    cfg = make_config(signal={"selection_buffer_rank": 2, "resize_retained_positions": False})
    result = TrueFillEngine(cfg, market).run(scores)
    assert result.selections["target_symbols"].tolist() == ["SH600001", "SH600001"]
    assert result.selections["retained_target_count"].tolist() == [0, 1]
    assert not result.orders["signal_date"].eq(pd.Timestamp("2026-01-05")).any()


def test_periodic_rebalance_holds_between_scheduled_signal_dates():
    market = make_market(
        ["2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"],
        {
            symbol: {
                "open": [10.0] * 5,
                "high": [10.1] * 5,
                "low": [9.9] * 5,
                "close": [10.0] * 5,
                "amount": [1_000_000.0] * 5,
            }
            for symbol in ["SH600001", "SH600002"]
        },
    )
    scores = score_frame(
        [
            ("2026-01-02", "SH600001", 2.0),
            ("2026-01-02", "SH600002", 1.0),
            ("2026-01-05", "SH600001", 1.0),
            ("2026-01-05", "SH600002", 2.0),
            ("2026-01-06", "SH600001", 1.0),
            ("2026-01-06", "SH600002", 2.0),
        ]
    )
    cfg = make_config(signal={"rebalance_interval_signals": 2, "resize_retained_positions": False})
    result = TrueFillEngine(cfg, market).run(scores)
    assert result.selections["target_symbols"].tolist() == ["SH600001", "SH600001", "SH600002"]
    assert result.selections["scheduled_rebalance"].tolist() == [True, False, True]
    assert not result.orders["signal_date"].eq(pd.Timestamp("2026-01-05")).any()
