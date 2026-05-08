"""
Quick sanity test for the Hyperliquid historical broker.

Run from the `from_scratch/` directory:
    python test_broker.py
"""

import asyncio
from datetime import datetime

from brokers.hyperliquid import Hyperliquid
from utils.data_loader import load_ohlcv_pickle


async def main() -> None:
    # 1. Load your real historical data.
    data = load_ohlcv_pickle("ohlcvs.pickle", ["BTC", "ETH", "SOL"])
    print(f"Loaded symbols: {list(data)}")
    for sym, df in data.items():
        print(f"  {sym}: {len(df)} rows, "
              f"{df.index[0].date()} -> {df.index[-1].date()}")
    print()

    # 2. Construct broker and init.
    hl = Hyperliquid(mode="historical", historical_data=data)
    await hl.init_client()

    # 3. Fetch a slice through the broker interface.
    btc = await hl.get_market_data(
        "BTC", datetime(2021, 1, 1), datetime(2021, 1, 31)
    )
    print(f"BTC Jan 2021 slice: {len(btc)} rows")
    print(btc.head(3))
    print()

    # 4. Fake some trades.
    print("starting balance:", await hl.get_balance())
    await hl.place_order("BTC", 0.5, price=40000.0)
    await hl.place_order("BTC", 0.3, price=41000.0)
    await hl.place_order("BTC", -0.2, price=42000.0)
    print("positions:", await hl.get_positions())
    print("balance:  ", await hl.get_balance())

    await hl.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
