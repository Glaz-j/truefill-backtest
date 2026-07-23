from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .engine import TrueFillResult


def _compound(values: pd.Series) -> float:
    clean = pd.to_numeric(values, errors="coerce").fillna(0.0).clip(lower=-0.999999)
    return float(np.expm1(np.log1p(clean).sum())) if len(clean) else np.nan


def _max_drawdown(equity: pd.Series) -> float:
    values = pd.to_numeric(equity, errors="coerce").dropna()
    if values.empty:
        return np.nan
    return float((values / values.cummax() - 1.0).min())


def summarize_result(result: TrueFillResult, initial_cash: float) -> tuple[dict[str, Any], pd.DataFrame]:
    daily = result.daily.sort_values("trade_date").copy()
    returns = pd.to_numeric(daily["net_ret"], errors="coerce").dropna()
    final_equity = float(daily.iloc[-1]["after_trade_equity"]) if len(daily) else float(initial_cash)
    years = len(returns) / 252.0
    total_return = final_equity / float(initial_cash) - 1.0
    annualized = (1.0 + total_return) ** (1.0 / years) - 1.0 if years > 0 and total_return > -1.0 else np.nan
    sharpe = float(returns.mean() / (returns.std(ddof=1) + 1e-12) * np.sqrt(252)) if len(returns) > 1 else np.nan
    orders = result.orders
    reason_counts = (
        orders.loc[orders["status"].isin(["BLOCKED", "REJECTED"]), "reason"].value_counts()
        if len(orders)
        else pd.Series(dtype="int64")
    )
    summary: dict[str, Any] = {
        "scenario": result.scenario,
        "days": int(len(returns)),
        "initial_cash": float(initial_cash),
        "final_equity": final_equity,
        "final_cash": float(daily.iloc[-1]["cash"]) if len(daily) else float(initial_cash),
        "total_return": total_return,
        "annualized_return": annualized,
        "daily_sharpe": sharpe,
        "max_drawdown": _max_drawdown(daily["after_trade_equity"]),
        "avg_daily_return": float(returns.mean()) if len(returns) else np.nan,
        "positive_day_rate": float((returns > 0).mean()) if len(returns) else np.nan,
        "avg_cash_ratio": float(daily["cash_ratio"].mean()) if len(daily) else np.nan,
        "avg_hold_count": float(daily["hold_count"].mean()) if len(daily) else np.nan,
        "avg_turnover_ratio": float(daily["turnover_ratio"].mean()) if len(daily) else np.nan,
        "total_turnover_ratio": float(daily["turnover_ratio"].sum()) if len(daily) else np.nan,
        "scheduled_rebalances": result.audit.get("scheduled_rebalances"),
        "retained_target_slots": result.audit.get("retained_target_slots"),
        "total_fees": float(daily["fees"].sum()) if len(daily) else 0.0,
        "total_slippage_cost": float(daily["slippage_cost"].sum()) if len(daily) else 0.0,
        "orders": int(len(orders)),
        "filled_orders": int(orders["status"].isin(["FILLED", "PARTIAL"]).sum()) if len(orders) else 0,
        "blocked_or_rejected_orders": int(orders["status"].isin(["BLOCKED", "REJECTED"]).sum()) if len(orders) else 0,
        "point_in_time_status_date_coverage": result.audit.get("point_in_time_status_date_coverage"),
        "point_in_time_status_candidate_coverage": result.audit.get("point_in_time_status_candidate_coverage"),
        "point_in_time_status_target_coverage": result.audit.get("point_in_time_status_target_coverage"),
        "invariants_passed": result.audit.get("invariants_passed", False),
        "terminal_residual_positions": result.audit.get("terminal_residual_positions", 0),
    }
    for reason, count in reason_counts.items():
        summary[f"blocked_{reason}"] = int(count)

    monthly_rows: list[dict[str, Any]] = []
    month_key = pd.to_datetime(daily["trade_date"]).dt.to_period("M").astype(str)
    for month, group in daily.groupby(month_key, sort=True):
        ret = pd.to_numeric(group["net_ret"], errors="coerce").dropna()
        monthly_rows.append(
            {
                "scenario": result.scenario,
                "month": str(month),
                "days": int(len(ret)),
                "return": _compound(ret),
                "daily_mean": float(ret.mean()) if len(ret) else np.nan,
                "daily_sharpe": (
                    float(ret.mean() / (ret.std(ddof=1) + 1e-12) * np.sqrt(252))
                    if len(ret) > 1
                    else np.nan
                ),
                "fees": float(group["fees"].sum()),
                "slippage_cost": float(group["slippage_cost"].sum()),
                "avg_cash_ratio": float(group["cash_ratio"].mean()),
                "avg_hold_count": float(group["hold_count"].mean()),
                "blocked_orders": int(group["blocked_orders"].sum()),
            }
        )
    return summary, pd.DataFrame(monthly_rows)


def build_loss_waterfall(summary: pd.DataFrame, scenario_order: list[str]) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()
    by_name = summary.set_index("scenario")
    baseline_name = next((name for name in scenario_order if name in by_name.index), str(summary.iloc[0]["scenario"]))
    baseline = float(by_name.loc[baseline_name, "final_equity"])
    previous = np.nan
    rows: list[dict[str, Any]] = []
    for name in scenario_order:
        if name not in by_name.index:
            continue
        row = by_name.loc[name]
        equity = float(row["final_equity"])
        rows.append(
            {
                "scenario": name,
                "final_equity": equity,
                "total_return": float(row["total_return"]),
                "incremental_equity_change": equity - previous if np.isfinite(previous) else 0.0,
                "wealth_retained_vs_first": equity / baseline if baseline else np.nan,
                "daily_sharpe": float(row["daily_sharpe"]),
                "max_drawdown": float(row["max_drawdown"]),
                "avg_cash_ratio": float(row["avg_cash_ratio"]),
            }
        )
        previous = equity
    return pd.DataFrame(rows)
