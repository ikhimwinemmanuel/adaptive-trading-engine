"""Fetch a small historical SPY sample for a manual connectivity check."""

from datetime import datetime, timezone

from alpaca.data.enums import DataFeed

from trading_engine.data.alpaca_client import AlpacaHistoricalDataClient


def main() -> None:
    client = AlpacaHistoricalDataClient()
    bars = client.fetch_bars(
        "SPY",
        start=datetime(2024, 1, 2, tzinfo=timezone.utc),
        end=datetime(2024, 1, 4, tzinfo=timezone.utc),
        feed=DataFeed.SIP,
    )

    for bar in bars:
        print(
            f"{bar.symbol} {bar.timestamp.isoformat()} "
            f"open={bar.open} high={bar.high} low={bar.low} "
            f"close={bar.close} volume={bar.volume}"
        )
    print(f"number of bars returned: {len(bars)}")


if __name__ == "__main__":
    main()
