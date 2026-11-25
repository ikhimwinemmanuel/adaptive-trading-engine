"""Read-only verification of the FORWARD-003 Alpaca paper environment."""

from decimal import Decimal

from trading_engine.broker.alpaca_paper import AlpacaPaperBroker


def _money(value: Decimal) -> str:
    return f"${value:,.2f}"


def main() -> None:
    broker = AlpacaPaperBroker()
    account = broker.verify_paper_environment()
    positions = broker.get_positions()
    orders = broker.get_open_orders()
    print("ALPACA PAPER VERIFICATION")
    print("Status: OK")
    print("Environment: PAPER")
    print(f"Account status: {account.status}")
    print(f"Equity: {_money(account.equity)}")
    print(f"Buying power: {_money(account.buying_power)}")
    print(f"Open positions: {len(positions)}")
    print(f"Open orders: {len(orders)}")
    print("No orders submitted.")


if __name__ == "__main__":
    main()
