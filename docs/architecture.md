# Architecture

## Decision Boundary

TrueFill separates portfolio intent from execution outcome:

```text
scores on T
  -> eligibility scan
  -> portfolio policy
  -> frozen target list
  -> T+1 open orders
  -> fill resolution
  -> account and attribution
```

Daily high, low, close, amount, limit state, and realized fill evidence are
unavailable to the selection stage. They may only resolve orders after targets
are frozen.

## Modules

### `config`

Immutable dataclasses for data, signal, account, execution, and fees. Scenario
overrides are deep-merged into a frozen base configuration.

### `market`

`MarketDataPortal` provides the trading calendar, unadjusted bars, optional
adjusted marks, previous closes, and point-in-time security status. The default
adapter accepts standard pandas frames and CSV/Parquet files.

### `engine`

`TrueFillEngine` owns target selection, cash, positions, settlement,
sell-before-buy ordering, terminal liquidation, and accounting invariants.
Execution and fee models can be injected.

### `execution`

The built-in `DailyOpenExecutionModel` applies slippage, A-share limit states,
opened-limit queue proxies, suspension checks, and daily-amount participation.

### `fees`

The built-in `AShareFeeModel` applies commission, minimum commission, transfer
fee, and date-aware sell-side stamp duty.

### `report`

Produces account metrics, monthly metrics, rejection attribution, and a
scenario loss waterfall.

## Marking and Corporate Actions

Orders and cash use unadjusted prices. If `qfq_open` is supplied, the engine
first propagates the previous position value by the adjusted-open ratio, then
reconciles that economic value to raw shares times raw open through cash. This
keeps equity continuous while preserving executable raw share counts.

## Extension Points

Other markets can inject objects implementing:

```python
execution_model.quote(side, bar, status, requested_shares) -> FillQuote
fee_model.calculate(side, date, notional) -> FeeBreakdown
```

Market adapters only need to construct a `MarketDataPortal`.

## Invariants

Every run checks:

- finite, nonnegative cash;
- finite, positive equity;
- filled orders and positions respect lot size;
- target count never exceeds configured slots;
- required point-in-time status coverage is complete;
- no post-failure replacement occurred.
