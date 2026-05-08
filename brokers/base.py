"""
Abstract broker interface.

Defines the contract every broker implementation must satisfy.  Strategies and
the main trading loop depend on this interface, NOT on any concrete broker —
so swapping Hyperliquid for Binance, a paper broker, or a mock in tests is a
one-line change in `main.py`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any

import pandas as pd


class Broker(ABC):
    """
    Base class every concrete broker must inherit from.

    Methods marked @abstractmethod MUST be implemented by subclasses.
    Python will raise TypeError at construction if any are missing.
    """

    @abstractmethod
    async def init_client(self) -> None:
        """
        Connect, authenticate, load markets metadata.

        Called once at startup.  Subclasses that need an HTTP session or
        websocket connection should create it here.
        """
        ...

    @abstractmethod
    async def get_market_data(
        self,
        symbol: str,
        start: datetime,
        end: datetime,
        granularity: str = "1h",
    ) -> pd.DataFrame:
        """
        Fetch historical OHLCV for one symbol over [start, end].

        Args:
            symbol      : instrument identifier (e.g. "BTC", "ETH")
            start       : inclusive start datetime (UTC)
            end         : inclusive end datetime   (UTC)
            granularity : candle size: "1m", "5m", "1h", "1d", ...

        Returns:
            DataFrame indexed by datetime with columns
            [open, high, low, close, volume].  Empty if the broker has no
            data for the range (never None).
        """
        ...

    @abstractmethod
    async def get_balance(self) -> float:
        """
        Return available account capital in USD (or equivalent).

        Used by the live trading loop to size positions against real capital.
        """
        ...

    @abstractmethod
    async def get_positions(self) -> dict[str, float]:
        """
        Current open positions as {symbol: signed_size_in_units}.

        Positive size = long, negative = short, 0 = flat.
        Used to reconcile strategy intent against exchange reality.
        """
        ...

    @abstractmethod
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
            symbol     : instrument to trade
            size       : signed size in units; positive = buy, negative = sell
            order_type : "market" or "limit"
            price      : required for limit orders, ignored for market

        Returns:
            Broker-specific confirmation dict.  Should at minimum include
            the order id and filled quantity/price when available.
        """
        ...

    @abstractmethod
    async def cleanup(self) -> None:
        """
        Close sockets/sessions cleanly.  Called once at shutdown.

        Subclasses that don't need this can implement it as `pass`.
        """
        ...
