# Phase 1 Research Protocol

## Purpose

Phase 1 will establish a reproducible quantitative trading baseline before any AI or machine-learning components are introduced. The objective is not to produce an impressive backtest, but to determine whether an apparent edge survives increasingly difficult attempts to disprove it.

## Scope and data

- **Market universe:** SPY, QQQ, IWM, and DIA.
- **Timeframe:** 1-hour bars.
- Use appropriately adjusted price data and handle splits and dividends correctly.
- Prevent future information from entering features, signals, execution, or evaluation. Use point-in-time data whenever it is relevant.

## Phase 1 research session

Use the official NYSE regular-session schedule from `pandas_market_calendars`, including holidays and shortened sessions. Retain a clock-aligned hourly bar only when its full interval from bar start through one hour later is contained within that trading date's official `market_open` and `market_close`.

A normal 09:30-16:00 ET session usually contributes six complete bars starting at 10:00 through 15:00 ET. A shortened 09:30-13:00 ET session contributes only the bars starting at 10:00, 11:00, and 12:00 ET. Holidays and other full closures contribute no bars. The 09:00 ET Alpaca bar remains excluded because it begins before the regular session and mixes pre-market activity with the 09:30 open.

This exchange-calendar-aware rule is locked before the Phase 1 development dataset is rebuilt. Timestamps must remain timezone-aware, and session classification must use `America/New_York` rather than a fixed UTC offset so daylight saving time is handled correctly.

## Phase 1 cross-asset alignment policy

The source development data is preserved unchanged. Missing provider bars are
never fabricated, and no price or volume imputation is used in Phase 1. The
canonical multi-asset research panel contains only timestamps where SPY, QQQ,
IWM, and DIA are all present. Alignment happens before feature generation and
backtesting.

## Baseline strategy

For each instrument, calculate a 20-period exponential moving average (EMA) and a 100-period EMA. Hold a long position when the 20-period EMA is above the 100-period EMA; otherwise hold cash.

The strategy is long-or-cash only. It uses no leverage, short selling, or options. The 20/100 EMA lengths are fixed in advance and must not be tuned after results are observed.

## Signal and execution protocol

- Calculate the signal only after hourly bar *t* has fully closed.
- Execute the resulting trade at the open of the next available hourly bar, *t+1*.
- Apply the configured spread, slippage, and other transaction-cost assumptions to that execution price.

This one-bar separation is mandatory to prevent look-ahead bias.

## Phase 1 portfolio and execution rules

The initial research portfolio starts with USD 10,000 split into four
independent equal-capital sleeves: 25% each for SPY, QQQ, IWM, and DIA. Each
sleeve may hold only its assigned ETF or cash. There is no leverage or
shorting; unused sleeve capital remains cash. Fractional shares are allowed in
the research simulation.

A signal becomes known only after bar *t* closes. A target-state change is
executed at the open of that symbol's next available aligned hourly bar.
Cash-to-long invests the sleeve's available cash, and long-to-cash liquidates
the sleeve. Long-to-long and cash-to-cash create no trade. Warm-up rows without
an available signal create no order, so the initially empty sleeves remain
cash. Open positions are marked to market at each current bar close.

The initial baseline applies one basis point of spread allowance and one basis
point of slippage allowance on each side, for combined execution friction of
two basis points per side. Commission is USD 0. No foreign-exchange cost is
applied because the research account is denominated in USD. These assumptions
must remain configurable for later sensitivity analysis.

## Transaction costs

Include transaction costs from the first backtest. Spread, slippage, and commissions must be explicit, configurable assumptions and deducted from results. Add configurable brokerage and foreign-exchange costs later wherever the selected venue, account, or instrument makes them relevant. Record every cost configuration with the experiment.

## Experimental design

Use walk-forward testing for development and evaluation. The Phase 1 historical periods are locked as:

- **Development / walk-forward period:** 2016-01-01 through 2024-12-31.
- **Final holdout period:** 2025-01-01 through 2026-09-30.

Before the first backtest:

1. Lock the walk-forward schedule and all training, validation, and test windows.
2. Lock the primary evaluation statistic, transaction-cost assumptions, and execution convention.

The final holdout must not be inspected or used for tuning until the development process is frozen. Evaluate it only after that point. Report results for all four ETFs; do not select an ETF, parameter, or model after seeing which result looks best.

## Benchmarks and controls

Compare every applicable experiment with:

- Buy-and-hold SPY.
- An exposure-matched SPY benchmark with approximately the same time in market as the tested strategy.
- The fixed 20/100 EMA strategy defined above.

Create randomized-entry control strategies that approximately preserve the tested strategy's trade count, holding-duration distribution, and market exposure. Run enough null simulations, with the simulation count and random-seed policy fixed before execution, to estimate normal random variation. Treat an improvement as meaningful evidence only when it exceeds the 95th percentile of the relevant null distribution. This threshold is evidence for further investigation, not proof of a durable edge.

## Evaluation metrics

Report, at minimum:

- After-cost return
- CAGR
- Sharpe ratio
- Sortino ratio
- Maximum drawdown
- Volatility
- Time in market
- Return per unit of exposure
- Turnover
- Number of trades

Use consistent metric definitions and annualization conventions across the strategy, benchmarks, controls, walk-forward windows, and holdout.

## Experiment registry and multiple comparisons

Assign every experiment a sequential experiment ID before it runs. For each ID, record the hypothesis, configuration, data period, cost assumptions, and outcome. Failed and inconclusive experiments must remain documented, and the registry must state the total number of experiments performed. Never cherry-pick the best ETF, parameter, model, window, or reported result.

## AI and risk policy

No AI models are part of the initial baseline. Machine-learning, Jev, and LLM components may be introduced only after the baseline is established. More powerful models are not automatically better; every model must justify its inclusion through empirical improvement under this protocol.

Risk controls must remain deterministic and independent of AI models.
