"""
Standalone emergency close — flatten every open position on Hyperliquid.

Use when the engine left positions open (e.g., Ctrl+C interrupted the
shutdown handler before it could flatten, or a crash exited mid-session).

Reads credentials from config/config.json (or env vars), connects to the
exchange, fetches the actual positions list from the API, places a
market order of opposite sign for each non-zero position, then exits.

Run from the from_scratch/ directory:

    python close_all.py             # uses testnet flag from config
    python close_all.py --mainnet   # force mainnet regardless of config
    python close_all.py --testnet   # force testnet regardless of config
    python close_all.py --dry-run   # show what would close, don't trade

This script is intentionally short and dependency-light so it works even
if some other module is broken.
"""

import argparse
import asyncio
import json
import logging
from pathlib import Path

from brokers.hyperliquid import Hyperliquid
from utils.secrets import resolve_credentials


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("close_all")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="config/config.json")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--mainnet", action="store_true",
                   help="Force mainnet regardless of config flag.")
    g.add_argument("--testnet", action="store_true",
                   help="Force testnet regardless of config flag.")
    p.add_argument("--dry-run", action="store_true",
                   help="List positions without placing close orders.")
    return p.parse_args()


async def main():
    args = parse_args()

    with open(args.config) as f:
        config = json.load(f)
    broker_cfg = config["broker"]

    if args.mainnet:
        testnet = False
    elif args.testnet:
        testnet = True
    else:
        testnet = broker_cfg.get("testnet", True)

    api_key, secret_key = resolve_credentials(broker_cfg)
    broker = Hyperliquid(
        api_key=api_key,
        secret_key=secret_key,
        testnet=testnet,
        rate_limit_per_second=broker_cfg.get("rate_limit_per_second", 10),
        mode="live",
    )

    try:
        await broker.init_client()

        logger.info(f"Fetching positions from {'TESTNET' if testnet else 'MAINNET'}...")
        positions = await broker.get_positions()

        non_zero = {sym: size for sym, size in positions.items() if size != 0}
        if not non_zero:
            logger.info("No open positions found. Nothing to do.")
            return

        balance = await broker.get_balance()
        logger.info(f"Current balance: ${balance:.4f}")
        logger.info(f"{len(non_zero)} open position(s):")
        for sym, size in non_zero.items():
            logger.info(f"  {sym}: {size:+.6f} units (will submit {-size:+.6f})")

        if args.dry_run:
            logger.warning("--dry-run set: NOT placing orders. Re-run without --dry-run to flatten.")
            return

        for sym, size in non_zero.items():
            try:
                logger.info(f"Closing {sym}...")
                result = await broker.place_order(
                    symbol=sym,
                    size=-size,
                    order_type="market",
                )
                logger.info(f"  result: {result}")
            except Exception as e:
                logger.error(f"  FAILED to close {sym}: {e}", exc_info=True)
                logger.error(f"  Manual close required for {sym} on the exchange UI.")

        # Re-fetch and report.
        try:
            final = await broker.get_positions()
            still_open = {s: v for s, v in final.items() if v != 0}
            if still_open:
                logger.warning(f"Still open after close attempts: {still_open}")
                logger.warning("Close manually on https://app.hyperliquid.xyz/trade")
            else:
                logger.info("All positions confirmed flat.")
            final_balance = await broker.get_balance()
            logger.info(f"Final balance: ${final_balance:.4f}")
        except Exception as e:
            logger.warning(f"Could not verify final state: {e}")

    finally:
        try:
            await broker.cleanup()
        except Exception:
            pass


if __name__ == "__main__":
    asyncio.run(main())
