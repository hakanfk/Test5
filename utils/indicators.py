"""
Technical indicators.

We'll build this up one function at a time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, period: int) -> pd.Series:
    """
    Simple Moving Average.

    Returns the arithmetic mean of the last `period` values at each point.
    The first `period - 1` outputs are NaN because we don't have enough data
    yet to compute a full window.
    """
    return series.rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    """
    Exponential Moving Average.

    Like SMA, but recent values weigh more than old ones.  Reacts faster to
    price changes than SMA of the same period.

    Uses the standard finance convention alpha = 2 / (period + 1), which
    pandas exposes via `span=period`.
    """
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """
    Relative Strength Index, bounded 0-100.

    Measures how much an asset went up vs down over the last `period` bars.
      - RSI > 70: "overbought" (may reverse down)
      - RSI < 30: "oversold"   (may reverse up)

    Uses Wilder smoothing (EMA with alpha = 1/period), the 1978 convention
    that every charting platform follows.  Default period=14 is Wilder's too.
    """
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)  # avoid divide-by-zero; RSI=100 if avg_loss=0
    return 100 - (100 / (1 + rs))


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    
    prev_close = close.shift(1)
    return pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis = 1,
    ).max(axis = 1)


def atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    
    tr = true_range(high, low, close)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int=14)->pd.Series:

    up_move = high.diff()
    down_move = -low.diff()   # positive only when today's low is lower than yesterday's

    plus_dm = up_move.where((up_move > down_move)& (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

    plus_dm = pd.Series(plus_dm, index=high.index)
    minus_dm = pd.Series(minus_dm, index=low.index)

    tr = true_range(high, low, close)
    atr = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    plus_di = 100*plus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr
    minus_di = 100*minus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr
    
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def bollinger_bands(
    series: pd.Series,
    period: int = 20,
    num_std: float = 2.0,
) -> pd.DataFrame:
    """
    Bollinger Bands.

    Returns a DataFrame with four columns:
      - middle : SMA(period)
      - upper  : middle + num_std * rolling_std(period)
      - lower  : middle - num_std * rolling_std(period)
      - pct_b  : (price - lower) / (upper - lower)
                 Normalized position inside the band.
                 0 = at lower band, 0.5 = middle, 1 = at upper band.
                 Values outside [0, 1] mean price has broken the band.

    Default (20, 2.0) is the original 1980s Bollinger convention.
    """
    middle = series.rolling(window=period, min_periods=period).mean()
    std = series.rolling(window=period, min_periods=period).std()

    upper = middle + num_std * std
    lower = middle - num_std * std

    width = (upper - lower).replace(0, np.nan)
    pct_b = (series - lower) / width

    return pd.DataFrame({
        'middle': middle,
        'upper': upper,
        'lower': lower,
        'pct_b': pct_b,
    })




# ---------------------------------------------------------------------------
# Returns / volatility helpers (used by data_utils and the core vol targeter)
# ---------------------------------------------------------------------------

def pct_returns(series: pd.Series) -> pd.Series:
    """
    Percentage returns: (p_t - p_{t-1}) / p_{t-1}.

    First value is NaN (no previous price).  Use this for daily P&L-style
    return series.
    """
    return series.pct_change()


def rolling_vol(returns: pd.Series, period: int = 30) -> pd.Series:
    """
    Rolling standard deviation of a returns series (un-annualized).

    Pass in a returns series (from pct_returns or log_returns), not prices.
    Multiply by sqrt(N) to annualize (e.g. sqrt(365) for daily crypto data).
    """
    return returns.rolling(window=period, min_periods=period).std()


# ---------------------------------------------------------------------------
# Aliases matching the original project's API (kwarg `n` instead of `period`).
# Strategies import these names directly.
# ---------------------------------------------------------------------------

def ema_series(series: pd.Series, n: int) -> pd.Series:
    """Alias for ema() — matches original project's signature."""
    return ema(series, period=n)


def adx_series(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    n: int = 14,
) -> pd.Series:
    """Alias for adx() — matches original project's signature."""
    return adx(high, low, close, period=n)

