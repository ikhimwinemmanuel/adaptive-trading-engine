"""Broker integrations kept separate from strategy and simulation code."""

from trading_engine.broker.alpaca_paper import AlpacaPaperBroker, PaperBrokerError
from trading_engine.broker.models import AccountSnapshot, OrderSnapshot, PositionSnapshot
from trading_engine.broker.paper_execution import (
    ExecutionPaths, OrderIntent, PaperExecutionService,
)

__all__ = [
    "AccountSnapshot", "AlpacaPaperBroker", "OrderSnapshot",
    "ExecutionPaths", "OrderIntent", "PaperBrokerError", "PaperExecutionService",
    "PositionSnapshot",
]
