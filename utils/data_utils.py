"""
Data preparation helpers.

Two jobs:
  1. combine_ohlcv_dfs — flatten {symbol: df} into one wide DataFrame where
     every column is prefixed by the symbol (e.g. "BTC close").
  2. extend_dataframe  — add derived columns (returns, rolling vol, active flag)
     that the simulation loop and every strategy rely on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from utils.indicators import pct_returns, rolling_vol


def combine_ohlcv_dfs(dfs_dict: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Combine per-instrument OHLCV DataFrames into one wide DataFrame.

    Args:
        dfs_dict: {symbol: df} where each df has columns open/high/low/close/volume
                  and is indexed by datetime.
    
    """
    renamed = []
    for symbol, df in dfs_dict.items():
        prefixed = df.add_prefix(f"{symbol} ")
        renamed.append(prefixed)
    
    return pd.concat(renamed, axis=1)

def extend_dataframe(instruments: list[str], combined_df: pd.DataFrame, vol_window: int=30,) -> pd.DataFrame:
    """
    Add derived columns (returns, rolling vol, active flag) that the simulation loop and every strategy rely on.

    For each instrument, adds:
      - "{symbol} returns" : pct change of close price
      - "{symbol} vol"     : rolling volatility of returns (using vol_window)
      - "{symbol} active"  : boolean, True if we have a valid price for this day

    Args:
        instruments: list of symbols (e.g. ["BTC", "ETH"])
        combined_df: output of combine_ohlcv_dfs, with columns like "BTC close", "ETH close", etc.
        vol_window: lookback window for rolling volatility calculation
    """
    df = combined_df.copy()

    for inst in instruments:
        close = df[f"{inst} close"]
        volume = df[f"{inst} volume"]

        pct = pct_returns(close)
        log_r = np.log(close / close.shift(1))

        df[f"{inst} % ret"] = pct
        df[f"{inst} log_ret"] = log_r

        df[f"{inst} % ret vol"] = rolling_vol(pct, period=vol_window)

        df[f"{inst} active"] = close.notna() & (volume > 0)

    return df
