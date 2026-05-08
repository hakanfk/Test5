"""
Data loaders for historical OHLCV data.

Each loader returns {symbol: DataFrame} where each DataFrame has
open/high/low/close/volume columns and a tz-naive DatetimeIndex.
Brokers accept this dict directly — they don't know where it came from.
"""

from __future__ import annotations

import pickle

import pandas as pd

def load_ohlcv_pickle(
        path: str,
        symbols: list[str],
) -> dict[str, pd.DataFrame]:
    """
    Load OHLCV DataFrames from a pickle file that contains a list.

    The pickle must contain a plain Python list of DataFrames, each with
    columns [open, high, low, close, volume] and a DatetimeIndex.
    `symbols[i]` names DataFrame i in the list.

    Args:
        path    : path to the .pickle file
        symbols : ordered symbol names, one per DataFrame

    Returns:
        {symbol: df} — tz-naive index, sorted chronologically.
    """

    with open(path, "rb") as f:
        raw = pickle.load(f)

    if not isinstance(raw, list):
        raise TypeError(
            f"Expected pickle to contain a list of DataFrames, "
            f"got {type(raw).__name__}"
        )
    
    if len(symbols) > len(raw):
        raise ValueError(
            f"symbols has {len(symbols)} names but pickle only "
            f"has {len(raw)} DataFrames"
        )
    out: dict[str, pd.DataFrame] = {}
    for i, sym in enumerate(symbols):
        df = raw[i]
        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                f"Item {i} of pickle is {type(df).__name__}, not DataFrame"
            )
        # Strip timezone so slicing with naive datetimes works.
        if df.index.tz is not None:
            df = df.tz_convert("UTC").tz_localize(None)
        out[sym] = df.sort_index()
    return out

