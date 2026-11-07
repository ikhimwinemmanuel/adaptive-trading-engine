"""Read-only current-performance reporting for an ongoing forward study."""

from __future__ import annotations

from datetime import datetime

from trading_engine.backtest.metrics import daily_returns, maximum_drawdown, sharpe_ratio
from trading_engine.forward.engine import ForwardEngine, STRATEGIES


def current_report(engine: ForwardEngine) -> dict[str, object]:
    strategies = {}
    for name in STRATEGIES:
        broker = engine.brokers[name]
        points = engine.equity[name]
        equity = broker.initial_capital if not points else float(points[-1]["equity"])
        completed = [fill for fill in broker.fills if fill.side == "SELL"]
        returns = daily_returns((datetime.fromisoformat(p["timestamp"]),
                                 float(p["equity"])) for p in points)
        strategies[name] = {
            "current_equity": equity,
            "cumulative_return": equity / broker.initial_capital - 1.0,
            "completed_trades": len(completed),
            "win_rate": None if not completed else sum(float(f.realized_pnl) > 0 for f in completed) / len(completed),
            "exposure": 0.0 if not points else sum(float(p["exposure"]) for p in points) / len(points),
            "transaction_costs": broker.cumulative_transaction_costs,
            "max_drawdown_so_far": maximum_drawdown(float(p["equity"]) for p in points),
            "sharpe": sharpe_ratio(returns) if len(returns) >= 20 else None,
        }
    return {"experiment_id": "FORWARD-001", "ongoing": True,
            "winner_selected": False, "strategies": strategies}
