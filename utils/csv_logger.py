"""
Append-only CSV logging for live-trading sessions.

Per session, opens four files in logs/<timestamp>/ :

  - session.log     : full Python log (DEBUG level)
  - trades.csv      : every order placed, with side / size / price / source
  - equity.csv      : equity sample once per loop iteration
  - decisions.csv   : every risk-manager intervention

The CsvLogger never raises into the trading loop — every write is wrapped
so an I/O failure (full disk, permission flap) only logs a warning and
does not crash the engine.  CSV files are flushed after each row so a
mid-session crash still leaves the data on disk.
"""

from __future__ import annotations

import csv
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Optional


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CSV column schemas — keep stable; downstream notebooks rely on them.
# ---------------------------------------------------------------------------

TRADES_HEADER = [
    "time", "iteration", "symbol", "side", "size",
    "expected_mid", "fill_price", "slippage_bps", "source",
]

EQUITY_HEADER = [
    "time", "iteration", "equity", "drawdown_pct",
    "risk_level", "is_shutdown", "trades_executed", "signals_generated",
]

DECISIONS_HEADER = [
    "time", "iteration", "type", "risk_level", "reason",
    "original", "modified",
]


class CsvLogger:
    """One per LiveTradingEngine — owns three CSV files + a session log."""

    def __init__(self, logs_root: Path | str = "logs",
                 session_id: Optional[str] = None) -> None:
        self.session_id = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dir = Path(logs_root) / self.session_id
        self.dir.mkdir(parents=True, exist_ok=True)

        self._trades_path    = self.dir / "trades.csv"
        self._equity_path    = self.dir / "equity.csv"
        self._decisions_path = self.dir / "decisions.csv"
        self._session_log    = self.dir / "session.log"

        # Open write handles for the lifetime of the session.
        self._trades_f    = self._open_with_header(self._trades_path,    TRADES_HEADER)
        self._equity_f    = self._open_with_header(self._equity_path,    EQUITY_HEADER)
        self._decisions_f = self._open_with_header(self._decisions_path, DECISIONS_HEADER)

        self._trades_w    = csv.writer(self._trades_f)
        self._equity_w    = csv.writer(self._equity_f)
        self._decisions_w = csv.writer(self._decisions_f)

        # Tee Python logging into a per-session file at DEBUG so the
        # full picture is recoverable after the fact.
        self._file_handler = logging.FileHandler(self._session_log)
        self._file_handler.setLevel(logging.DEBUG)
        self._file_handler.setFormatter(logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        ))
        logging.getLogger().addHandler(self._file_handler)

        logger.info(f"CSV logging session: {self.dir}")

    # ----- CSV helpers --------------------------------------------------

    @staticmethod
    def _open_with_header(path: Path, header: list[str]):
        """Open CSV in append mode; write header if file is empty/new."""
        is_new = (not path.exists()) or path.stat().st_size == 0
        f = open(path, "a", newline="", encoding="utf-8")
        if is_new:
            csv.writer(f).writerow(header)
            f.flush()
        return f

    def _safe_write(self, writer: csv.writer, file_handle, row: list[Any]) -> None:
        try:
            writer.writerow(row)
            file_handle.flush()
        except Exception as e:
            logger.warning(f"CSV write failed ({writer}): {e}")

    # ----- Public API ---------------------------------------------------

    def log_trade(
        self,
        iteration: int,
        symbol: str,
        side: str,
        size: float,
        expected_mid: Optional[float] = None,
        fill_price: Optional[float] = None,
        slippage_bps: Optional[float] = None,
        source: str = "live",
    ) -> None:
        self._safe_write(self._trades_w, self._trades_f, [
            datetime.now().isoformat(timespec="seconds"),
            iteration,
            symbol,
            side,
            f"{size:.8f}",
            "" if expected_mid  is None else f"{expected_mid:.6f}",
            "" if fill_price    is None else f"{fill_price:.6f}",
            "" if slippage_bps  is None else f"{slippage_bps:.4f}",
            source,
        ])

    def log_equity(
        self,
        iteration: int,
        equity: float,
        drawdown_pct: float,
        risk_level: str,
        is_shutdown: bool,
        trades_executed: int,
        signals_generated: int,
    ) -> None:
        self._safe_write(self._equity_w, self._equity_f, [
            datetime.now().isoformat(timespec="seconds"),
            iteration,
            f"{equity:.4f}",
            f"{drawdown_pct:.4f}",
            risk_level,
            int(is_shutdown),
            trades_executed,
            signals_generated,
        ])

    def log_decision(
        self,
        iteration: int,
        decision_type: str,
        risk_level: str,
        reason: str,
        original: Any,
        modified: Any,
    ) -> None:
        self._safe_write(self._decisions_w, self._decisions_f, [
            datetime.now().isoformat(timespec="seconds"),
            iteration,
            decision_type,
            risk_level,
            reason,
            str(original),
            str(modified),
        ])

    def close(self) -> None:
        """Idempotent — call from finally-blocks safely."""
        for f in (self._trades_f, self._equity_f, self._decisions_f):
            try:
                f.flush()
                f.close()
            except Exception:
                pass
        try:
            logging.getLogger().removeHandler(self._file_handler)
            self._file_handler.close()
        except Exception:
            pass
