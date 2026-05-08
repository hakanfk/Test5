import asyncio

from brokers.hyperliquid import Hyperliquid
async def main():
    hl = Hyperliquid(mode='live', testnet=True)
    await hl.init_client()
    from datetime import datetime, timedelta
    end = datetime.now()
    df = await hl.get_market_data('BTC', end - timedelta(days=2), end, '1h')
    print(df.tail())

asyncio.run(main())
