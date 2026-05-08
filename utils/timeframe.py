"""
TimeFrame — single source of truth for bar-frequency-derived constants.

Strategies, the simulation loop, the live runner, and the metrics calculator
all read from a TimeFrame instance instead of hardcoding 365 / 'D' / 60s.

Usage:
    tf = TimeFrame("5m")
    tf.bars_per_year       # 105120
    tf.seconds_per_bar     # 300
    tf.pandas_freq         # "5min"
    tf.granularity         # "5m"  (the original string)
    tf.half_life_lambda(N) # EWMA decay constant for an N-bar half-life
"""

from __future__ import annotations


class TimeFrame:
    """Canonical bar-frequency object.  Construct once, read everywhere."""

    _SECONDS_PER_BAR = {
        "1m":   60,
        "5m":   300,
        "15m":  900,
        "1h":   3600,
        "4h":   14400,
        "1d":   86400,
    }
    _PANDAS_FREQ = {
        "1m":  "1min",
        "5m":  "5min",
        "15m": "15min",
        "1h":  "1H",
        "4h":  "4H",
        "1d":  "D",
    }

    def __init__(self, granularity: str):
        if granularity not in self._SECONDS_PER_BAR:
            raise ValueError(
                f"Unsupported granularity {granularity!r}.  "
                f"Supported: {list(self._SECONDS_PER_BAR)}"
            )
        self.granularity = granularity
        self.seconds_per_bar = self._SECONDS_PER_BAR[granularity]
        self.bars_per_year = (365 * 86400) / self.seconds_per_bar
        self.pandas_freq = self._PANDAS_FREQ[granularity]

    def half_life_lambda(self, half_life_bars: int) -> float:
        """
        EWMA decay constant for a given half-life in bars.

        For lambda = `half_life_lambda(11)` the EWMA loses half its weight
        after 11 bars.
        """
        if half_life_bars <= 0:
            raise ValueError("half_life_bars must be positive")
        return 1 - 0.5 ** (1 / half_life_bars)

    def bars_for_days(self, days: float) -> int:
        """Number of bars in `days` calendar days."""
        return max(1, int(days * 86400 / self.seconds_per_bar))

    def __repr__(self) -> str:
        return (
            f"TimeFrame({self.granularity!r}, "
            f"bars_per_year={self.bars_per_year:.0f}, "
            f"seconds_per_bar={self.seconds_per_bar})"
        )
