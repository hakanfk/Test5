"""
Hyperliquid broker — two modes: historical (replay a preloaded dict) and live (SDK).

mode="historical":
  - Receives {symbol: df} at construction; returns slices from it.
  - place_order updates an in-memory positions dict; no network calls.
  - Balance and positions tracked locally.

mode="live":
  - Talks to the real Hyperliquid exchange via hyperliquid-python-sdk.
  - Read-only if no creds; full trading if api_key + secret_key set.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time as _time
from datetime import datetime
from typing import Any, Callable

import pandas as pd

from brokers.base import Broker
from utils.metrics import metrics

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Raw WebSocket subscriber.
#
# The Hyperliquid SDK's bundled WebsocketManager has been seen to drop
# connections on macOS + Python 3.13 even when raw `websocket-client`
# connections work fine.  This class is a thin replacement: opens its
# own WS, sends subscribe frames, routes incoming messages to per-sub
# callbacks, auto-reconnects with 2s backoff.
# ---------------------------------------------------------------------------

class _WSStreamer:
    """Lightweight raw-WebSocket subscriber for Hyperliquid."""

    def __init__(self, base_url: str):
        # Convert https://api.hyperliquid.xyz → wss://api.hyperliquid.xyz/ws
        self._url = (
            base_url.replace("https://", "wss://").rstrip("/")
            + "/ws"
        )
        self._ws = None
        self._thread: threading.Thread | None = None
        self._running = False
        # Used to wake the ping worker out of its sleep on close().
        self._stop_event = threading.Event()
        # List of (subscription_dict, callback) tuples.
        self._subs: list[tuple[dict, Callable]] = []

    # -- lifecycle ---------------------------------------------------

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        logger.info(f"Raw WS streamer starting → {self._url}")

    def close(self) -> None:
        self._running = False
        # Wake the ping worker so it doesn't keep the process alive
        # for up to a full ping interval after shutdown.
        self._stop_event.set()
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass

    # -- subscriptions -----------------------------------------------

    def add_subscription(
        self, subscription: dict, callback: Callable
    ) -> None:
        """
        Register a subscription + callback.  If the WS is already open
        we send the subscribe frame immediately; otherwise it'll be
        sent on the next on_open.
        """
        self._subs.append((subscription, callback))
        ws = self._ws
        try:
            if ws is not None and getattr(ws, 'sock', None):
                if getattr(ws.sock, 'connected', False):
                    ws.send(json.dumps({
                        "method": "subscribe",
                        "subscription": subscription,
                    }))
        except Exception as e:
            logger.warning(f"Could not send subscribe immediately: {e}")

    # -- internal ----------------------------------------------------

    def _ping_worker(self) -> None:
        """
        Application-level keep-alive.

        Hyperliquid expects a periodic JSON ping on its subscription
        socket; without it the server (and any AWS/Cloudflare proxy in
        between) will silently drop a connection that has been idle for
        ~30-60 seconds.  We send `{"method": "ping"}` every 50 seconds
        (matching the official SDK's WebsocketManager interval) —
        Hyperliquid replies with `{"channel": "pong"}`, handled in
        _on_message.

        Uses Event.wait() rather than time.sleep so close() can wake it
        immediately.
        """
        # Event.wait(timeout) returns True if the event is set during the
        # wait; we use that as the exit condition so a clean close()
        # interrupts a sleeping ping immediately.
        while not self._stop_event.wait(50):
            if not self._running:
                break
            ws = self._ws
            try:
                if (ws is not None and getattr(ws, 'sock', None)
                        and getattr(ws.sock, 'connected', False)):
                    logger.debug("Raw WS sending ping")
                    ws.send(json.dumps({"method": "ping"}))
            except Exception:
                # The main run_forever loop will detect the dead socket
                # and reconnect — no need to make noise here.
                pass

    def _run_loop(self) -> None:
        """Connect; run_forever blocks; reconnect 2s after a disconnect."""
        import websocket  # local import — only needed when WS is enabled

        # Spawn the JSON ping worker once.  It outlives any single
        # WebSocketApp instance and keeps pinging whichever ws is current.
        ping_thread = threading.Thread(
            target=self._ping_worker, daemon=True, name="ws-ping"
        )
        ping_thread.start()

        while self._running:
            self._ws = websocket.WebSocketApp(
                self._url,
                on_open=self._on_open,
                on_message=self._on_message,
                on_error=self._on_error,
                on_close=self._on_close,
            )
            try:
                # Protocol-level ping (opcode 0x9) every 30s, with a 10s
                # window for the pong before the lib calls the connection
                # dead.  Defends against the network layer (Cloudflare /
                # AWS load-balancers) closing idle TCP connections.
                self._ws.run_forever(ping_interval=30, ping_timeout=10)
            except Exception as e:
                logger.error(f"Raw WS run_forever crashed: {e}")
            if self._running:
                logger.info("Raw WS reconnecting in 2s ...")
                _time.sleep(2)

    def _on_open(self, ws) -> None:
        logger.info(f"Raw WS connected to {self._url}")
        # Re-send every queued subscription on (re)connect.
        for sub_dict, _cb in self._subs:
            try:
                ws.send(json.dumps({
                    "method": "subscribe",
                    "subscription": sub_dict,
                }))
            except Exception as e:
                logger.error(f"Failed to resend subscribe {sub_dict}: {e}")

    def _on_message(self, ws, msg) -> None:
        # Hyperliquid sends a plain-text greeting on connect; not JSON.
        if msg == "Websocket connection established.":
            logger.debug("Raw WS greeting received")
            return
        try:
            obj = json.loads(msg)
        except json.JSONDecodeError:
            return
        channel = obj.get('channel')
        # Pong responses to our keep-alive pings have channel="pong";
        # acknowledge and drop without dispatching.
        if channel == "pong":
            logger.debug("Raw WS received pong")
            return
        data = obj.get('data') or {}
        for sub_dict, cb in self._subs:
            if sub_dict.get('type') != channel:
                continue
            sub_coin = sub_dict.get('coin')
            msg_coin = data.get('coin') if isinstance(data, dict) else None
            # Subscription was symbol-specific?  Filter on coin.
            if sub_coin is not None and sub_coin != msg_coin:
                continue
            try:
                cb(obj)
            except Exception as e:
                logger.error(f"WS callback error for {sub_dict}: {e}")

    def _on_error(self, ws, err) -> None:
        logger.warning(f"Raw WS error: {err}")

    def _on_close(self, ws, code, reason) -> None:
        logger.info(f"Raw WS closed (code={code}, reason={reason!r})")


class Hyperliquid(Broker):
    """Broker for Hyperliquid — historical replay or live SDK."""

    def __init__(
        self,
        api_key: str | None = None,        # Live mode: wallet address (0x...)
        secret_key: str | None = None,     # Live mode: wallet private key (0x...)
        testnet: bool = True,
        rate_limit_per_second: int = 10,
        mode: str = "historical",
        starting_balance: float = 10000.0,
        historical_data: dict[str, pd.DataFrame] | None = None,
        ws_enabled: bool = False,           # opt-in: enable WS subscriptions
    ):
        if mode not in ("historical", "live"):
            raise ValueError(
                f"mode must be 'historical' or 'live', got {mode!r}"
            )
        if mode == "historical" and not historical_data:
            raise ValueError("historical mode requires non-empty historical_data")

        self.api_key = api_key
        self.secret_key = secret_key
        self.testnet = testnet
        self.rate_limit = rate_limit_per_second
        self._mode = mode
        self._balance = starting_balance
        self._positions: dict[str, float] = {}
        self._historical_data: dict[str, pd.DataFrame] = historical_data or {}
        self._ws_enabled = ws_enabled

        # Per-asset size precision (szDecimals).  Populated by init_client()
        # in live mode; used by _live_place_order to round order sizes so
        # Hyperliquid doesn't reject them with "Order has invalid size".
        self._sz_decimals: dict[str, int] = {}

        # Optional shared market-data cache.  Callers (the live engine, the
        # smoke test) may write `{symbol: {'mid': ..., 'price': ...}}` here
        # before placing an order so _live_place_order can compute realized
        # slippage against the expected mid.  Empty by default — slippage
        # measurement just gets skipped if no entry exists.
        self.market_data_cache: dict[str, dict] = {}

        # Raw WS streamer (replaces the SDK's broken WebsocketManager).
        # Created in init_client only when ws_enabled is True.
        self._ws_streamer: _WSStreamer | None = None

        # Live SDK clients — populated by init_client() when mode='live'.
        self.info: Any = None
        self.exchange: Any = None

        # Simple per-second rate limiter for live API calls.
        self._last_request_time = datetime.now()
        self._request_count = 0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def init_client(self) -> None:
        """Connect to the SDK and probe reachability. No-op in historical mode."""
        if self._mode == "historical":
            return

        try:
            import eth_account
            from hyperliquid.exchange import Exchange
            from hyperliquid.info import Info
            from hyperliquid.utils import constants
        except ImportError as e:
            raise ImportError(
                "Hyperliquid SDK not installed. "
                "Install with: pip install hyperliquid-python-sdk eth-account"
            ) from e

        # Pick the right URL — original code ignored testnet flag; we don't.
        base_url = (
            constants.TESTNET_API_URL if self.testnet
            else constants.MAINNET_API_URL
        )

        # Always tell the SDK to skip its own WebSocket — its bundled
        # WebsocketManager has been seen to drop on macOS Python 3.13
        # even when raw websocket-client connections work.  We run our
        # own _WSStreamer instead (started below if ws_enabled).
        self.info = Info(base_url, skip_ws=True)

        # Spin up our raw WS streamer if the user opted in.
        if self._ws_enabled:
            self._ws_streamer = _WSStreamer(base_url)
            self._ws_streamer.start()
            logger.info("Raw WS streamer enabled (replaces SDK WebsocketManager)")
        else:
            logger.info("WebSocket disabled — using HTTP polling only")

        # Private trading client (only if creds provided).
        if self.api_key and self.secret_key:
            wallet = eth_account.Account.from_key(self.secret_key)
            self.exchange = Exchange(
                wallet,
                base_url,
                account_address=self.api_key,
            )
            logger.info(
                "Hyperliquid Exchange client initialized "
                f"(testnet={self.testnet}, trading enabled)"
            )
        else:
            self.exchange = None
            logger.warning(
                "Hyperliquid in read-only mode "
                "(api_key/secret_key not provided)"
            )

        # Cheap reachability probe — fail fast if URL or network is broken.
        # Reuse the result to populate per-asset size precision rules so
        # _live_place_order can round to the right number of decimals.
        try:
            meta = await asyncio.to_thread(self.info.meta)
        except Exception as e:
            raise RuntimeError(
                f"Hyperliquid Info client failed initial probe: {e}"
            ) from e

        self._sz_decimals = {
            asset['name']: int(asset.get('szDecimals', 5))
            for asset in meta.get('universe', [])
        }
        logger.info(
            f"Hyperliquid live broker ready (base_url={base_url}, "
            f"{len(self._sz_decimals)} assets known)"
        )

    async def cleanup(self) -> None:
        """Release SDK clients and shut down the raw WS streamer."""
        if self._mode == "historical":
            return
        if self._ws_streamer is not None:
            try:
                self._ws_streamer.close()
            except Exception:
                pass
            self._ws_streamer = None
        self.info = None
        self.exchange = None
        logger.info("Hyperliquid live broker closed")

    # ------------------------------------------------------------------
    # Rate limit helper
    # ------------------------------------------------------------------

    async def _rate_limit(self) -> None:
        """Sleep if we've already hit our per-second request quota."""
        now = datetime.now()
        elapsed = (now - self._last_request_time).total_seconds()

        if elapsed < 1.0:
            self._request_count += 1
            if self._request_count >= self.rate_limit:
                await asyncio.sleep(1.0 - elapsed)
                self._request_count = 0
                self._last_request_time = datetime.now()
        else:
            self._request_count = 0
            self._last_request_time = now

    # ------------------------------------------------------------------
    # Market data
    # ------------------------------------------------------------------

    async def get_market_data(
        self,
        symbol: str,
        start: datetime,
        end: datetime,
        granularity: str = "1d",
    ) -> pd.DataFrame:
        """OHLCV slice — preloaded data (historical) or SDK candles (live)."""
        if self._mode == "live":
            return await self._live_get_market_data(symbol, start, end, granularity)

        if symbol not in self._historical_data:
            raise KeyError(
                f"No historical data for {symbol!r}. "
                f"Loaded symbols: {list(self._historical_data)}"
            )
        df = self._historical_data[symbol]
        return df.loc[start:end].copy()

    async def _live_get_market_data(
        self,
        symbol: str,
        start: datetime,
        end: datetime,
        granularity: str,
    ) -> pd.DataFrame:
        """Fetch candles via SDK and reshape into our OHLCV DataFrame format."""
        await self._rate_limit()

        interval_map = {
            "1m": "1m", "5m": "5m", "15m": "15m",
            "1h": "1h", "4h": "4h", "1d": "1d",
        }
        interval = interval_map.get(granularity, "1h")
        start_ms = int(start.timestamp() * 1000)
        end_ms = int(end.timestamp() * 1000)

        candles = await asyncio.to_thread(
            self.info.candles_snapshot,
            name=symbol,
            interval=interval,
            startTime=start_ms,
            endTime=end_ms,
        )

        if not candles:
            logger.warning(f"No candles returned for {symbol}")
            return pd.DataFrame(
                columns=["open", "high", "low", "close", "volume"]
            )

        # Hyperliquid candle dicts:
        # {'t': open_ms, 'T': close_ms, 's': symbol, 'i': interval,
        #  'o': open, 'h': high, 'l': low, 'c': close, 'v': volume, 'n': trades}
        df = pd.DataFrame(candles)

        # Defensive — handle both dict-form and array-form responses.
        if "t" in df.columns:
            df = df.rename(columns={
                "t": "time", "o": "open", "h": "high",
                "l": "low",  "c": "close", "v": "volume",
            })
        else:
            df = df.iloc[:, :6]
            df.columns = ["time", "open", "high", "low", "close", "volume"]

        df["date"] = pd.to_datetime(df["time"], unit="ms")
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = (
            df[["date", "open", "high", "low", "close", "volume"]]
            .dropna()
            .set_index("date")
        )
        return df

    async def get_l2_snapshot(self, symbol: str, depth: int = 20) -> dict:
        """Top-of-book + adjacent levels.  Live mode only."""
        if self._mode != "live":
            raise NotImplementedError("get_l2_snapshot requires live mode")

        await self._rate_limit()
        # SDK uses name= not coin=; passing positionally to be version-tolerant.
        l2 = await asyncio.to_thread(self.info.l2_snapshot, symbol)

        # levels[0] = bids, levels[1] = asks.  Each level: {'px', 'sz', 'n'}.
        bids = [
            [float(level["px"]), float(level["sz"])]
            for level in l2["levels"][0][:depth]
        ]
        asks = [
            [float(level["px"]), float(level["sz"])]
            for level in l2["levels"][1][:depth]
        ]
        return {
            "bids": bids,
            "asks": asks,
            "timestamp": datetime.now(),
        }

    async def get_funding_rate(self, symbol: str) -> float:
        """Current 8h funding rate.  Live mode only."""
        if self._mode != "live":
            raise NotImplementedError("get_funding_rate requires live mode")

        await self._rate_limit()
        meta_and_ctxs = await asyncio.to_thread(self.info.meta_and_asset_ctxs)

        # meta_and_ctxs = [{'universe': [...]}, [assetCtx, assetCtx, ...]]
        universe = meta_and_ctxs[0]["universe"]
        asset_ctxs = meta_and_ctxs[1]
        for i, asset in enumerate(universe):
            if asset["name"] == symbol:
                return float(asset_ctxs[i].get("funding", 0.0))
        return 0.0

    # ------------------------------------------------------------------
    # Account state
    # ------------------------------------------------------------------

    async def get_balance(self) -> float:
        """Equity in USD.  Simulated (historical) or pulled from exchange (live)."""
        if self._mode == "historical":
            return self._balance

        if not self.api_key:
            raise RuntimeError(
                "Live get_balance requires api_key (wallet address)"
            )
        if self.info is None:
            raise RuntimeError(
                "Broker not initialized — call init_client() first"
            )
        await self._rate_limit()
        # Call the raw /info endpoint instead of self.info.user_state(...) —
        # newer SDK versions add a `dex=` kwarg that some endpoints reject
        # with HTTP 422 "Failed to deserialize the JSON body".  This direct
        # POST sends only the fields the API actually expects.
        user_state = await asyncio.to_thread(
            self.info.post,
            "/info",
            {"type": "clearinghouseState", "user": self.api_key},
        )
        return float(user_state["marginSummary"]["accountValue"])

    async def get_account_balance(self) -> float:
        """Alias for get_balance — matches the name live_trading.py expects."""
        return await self.get_balance()

    async def get_positions(self) -> dict[str, float]:
        """Open positions: {symbol: signed units}."""
        if self._mode == "historical":
            return dict(self._positions)

        if not self.api_key:
            return {}
        if self.info is None:
            # Broker not initialized — emergency_close paths can land here
            # if init_client failed.  Return empty rather than crashing.
            return {}
        await self._rate_limit()
        # Same direct-POST pattern as get_balance — avoids SDK version's
        # `dex=` kwarg that mainnet sometimes rejects.
        user_state = await asyncio.to_thread(
            self.info.post,
            "/info",
            {"type": "clearinghouseState", "user": self.api_key},
        )
        positions: dict[str, float] = {}
        for pos in user_state.get("assetPositions", []):
            coin = pos["position"]["coin"]
            size = float(pos["position"]["szi"])
            if size != 0:
                positions[coin] = size
        return positions

    # ------------------------------------------------------------------
    # Order placement
    # ------------------------------------------------------------------

    async def place_order(
        self,
        symbol: str,
        size: float,
        order_type: str = "market",
        price: float | None = None,
    ) -> dict[str, Any]:
        """
        Submit an order.

        Args:
            symbol     : instrument, e.g. "BTC"
            size       : signed quantity; positive = buy, negative = sell
            order_type : "market" or "limit"
            price      : required for limit orders;
                         in historical mode required for market orders too
                         (the simulated fill price)
        """
        if order_type not in ("market", "limit"):
            raise ValueError(f"Unknown order_type {order_type!r}")
        if size == 0:
            raise ValueError("order size must be non-zero")

        if self._mode == "historical":
            return await self._historical_place_order(
                symbol, size, order_type, price
            )

        return await self._live_place_order(symbol, size, order_type, price)

    async def _historical_place_order(
        self,
        symbol: str,
        size: float,
        order_type: str,
        price: float | None,
    ) -> dict[str, Any]:
        """Simulate a fill — caller supplies the fill price."""
        if price is None:
            raise ValueError(
                "historical mode requires price (the simulated fill price)"
            )
        self._positions[symbol] = self._positions.get(symbol, 0.0) + size
        return {
            "symbol": symbol,
            "size": size,
            "order_type": order_type,
            "fill_price": price,
            "status": "filled",
        }

    async def _live_place_order(
        self,
        symbol: str,
        size: float,
        order_type: str,
        price: float | None,
    ) -> dict[str, Any]:
        """Place a real order via the Hyperliquid SDK."""
        if self.exchange is None:
            raise RuntimeError(
                "Live trading requires api_key + secret_key "
                "(Exchange not initialized)"
            )

        await self._rate_limit()

        # Coerce numpy types to native Python — msgpack inside the SDK's
        # signing path can't serialize numpy.bool_ / numpy.float64, and
        # the strategy emits sizes as numpy.float64 by default.
        size = float(size)
        is_buy = bool(size > 0)
        abs_size = abs(size)

        # Round to the asset's allowed size precision.  Hyperliquid rejects
        # "Order has invalid size" if you submit more decimals than szDecimals.
        sz_dec = self._sz_decimals.get(symbol, 5)
        abs_size = float(round(abs_size, sz_dec))
        if abs_size <= 0:
            raise ValueError(
                f"order size for {symbol} rounds to 0 at szDecimals={sz_dec}"
            )

        # Capture expected mid BEFORE submission so we can measure slippage
        # against it once the fill price comes back.  The cache may not
        # have an entry for this symbol — slippage just gets skipped then.
        cached = getattr(self, "market_data_cache", {}).get(symbol, {})
        expected_mid = cached.get("mid") or cached.get("price")

        timer_key = f"order.place_{order_type}"
        with metrics.timer(timer_key):
            if order_type == "market":
                # market_open() places an aggressive IOC limit order for us.
                # 5% slippage tolerance — adjust if needed.
                result = await asyncio.to_thread(
                    self.exchange.market_open,
                    symbol,        # name
                    is_buy,
                    abs_size,
                    None,          # px=None → SDK auto-prices off mid
                    0.05,          # slippage tolerance (5%)
                )
            else:  # limit
                if price is None:
                    raise ValueError("limit order requires price")
                # GTC limit order_type spec.
                order_type_spec = {"limit": {"tif": "Gtc"}}
                result = await asyncio.to_thread(
                    self.exchange.order,
                    symbol,
                    is_buy,
                    abs_size,
                    float(price),
                    order_type_spec,
                    False,         # reduce_only
                )

        # Best-effort fill-price extraction so we can record realized
        # slippage in basis points.  The Hyperliquid SDK returns nested
        # dicts; the avgPx of the first filled status is what we want.
        fill_price = None
        try:
            if isinstance(result, dict):
                statuses = (result.get("response", {})
                                  .get("data", {})
                                  .get("statuses", []))
                for st in statuses:
                    if "filled" in st:
                        fill_price = float(st["filled"]["avgPx"])
                        break
                    if "resting" in st:
                        # Limit order didn't fill yet — no slippage to record.
                        fill_price = None
                        break
        except (KeyError, TypeError, ValueError):
            fill_price = None

        if expected_mid and fill_price:
            # Signed slippage in bps:
            #   buy:  positive means we paid above mid (worse)
            #   sell: positive means we sold below mid (worse)
            direction = 1 if is_buy else -1
            slip_bps = direction * (fill_price - expected_mid) / expected_mid * 1e4
            metrics.observe("slippage_bps", slip_bps)
            logger.info(
                f"Live order filled: {symbol} size={size:+.5f} "
                f"type={order_type} expected_mid={expected_mid:.4f} "
                f"fill={fill_price:.4f} slip={slip_bps:+.2f}bps"
            )
        else:
            logger.info(
                f"Live order placed: {symbol} size={size:+.5f} "
                f"type={order_type}"
            )

        if isinstance(result, dict):
            return result
        return {"raw": str(result), "status": "submitted"}

    # ------------------------------------------------------------------
    # WebSocket subscriptions (live mode only)
    # ------------------------------------------------------------------
    #
    # Callbacks fire in the SDK's WebSocket thread, NOT the asyncio loop.
    # Keep them fast — no awaits, no blocking I/O.  Writing to a dict is
    # GIL-atomic, so updating self.market_data_cache from the callback is
    # safe.

    def _check_ws_ready(self) -> None:
        if self._mode != "live":
            raise NotImplementedError("WebSocket subscriptions require live mode")
        if self._ws_streamer is None:
            raise RuntimeError(
                "WS streamer not running — pass ws_enabled=True to "
                "Hyperliquid() (or set ws_enabled in broker config) "
                "and call init_client() first."
            )

    def subscribe_l2(self, symbol: str, callback) -> None:
        """
        Subscribe to real-time L2 orderbook updates for `symbol`.

        Each message: {"channel": "l2Book", "data": {
            "coin": str, "time": int, "levels": [[bids], [asks]]
        }}, where each level is {"px": str, "sz": str, "n": int}.
        """
        self._check_ws_ready()
        self._ws_streamer.add_subscription(
            {"type": "l2Book", "coin": symbol}, callback
        )

    def subscribe_user_events(self, callback) -> None:
        """Subscribe to user fill / funding / liquidation events."""
        self._check_ws_ready()
        if not self.api_key:
            raise RuntimeError("user_events requires api_key (wallet address)")
        self._ws_streamer.add_subscription(
            {"type": "userEvents", "user": self.api_key}, callback
        )

    def subscribe_trades(self, symbol: str, callback) -> None:
        """Subscribe to public trade prints for one instrument."""
        self._check_ws_ready()
        self._ws_streamer.add_subscription(
            {"type": "trades", "coin": symbol}, callback
        )
