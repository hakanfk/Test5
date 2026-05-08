"""
Live trading dashboard — Streamlit app.

Reads state/live_state.json (produced by live_trading.py every iteration)
and renders a live-updating UI: equity curve, positions, recent trades,
risk-manager state, market data, fees.

Run from from_scratch/ AFTER live_trading.py is already running:
    streamlit run dashboard.py

It auto-refreshes every 2 seconds.  Closing the browser doesn't stop the
trading loop — the two are decoupled processes communicating via a JSON
file.
"""

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st


STATE_FILE = Path("state/live_state.json")
REFRESH_SECONDS = 2


# --------------------------------------------------------------------- helpers

def load_state() -> dict | None:
    """Read the JSON snapshot.  Returns None if it doesn't exist yet."""
    if not STATE_FILE.exists():
        return None
    try:
        return json.loads(STATE_FILE.read_text())
    except (json.JSONDecodeError, OSError):
        # The trading loop may be mid-write; just retry next refresh.
        return None


def fmt_pct(x: float) -> str:
    return f"{x:+.2f}%" if x is not None else "—"


def fmt_usd(x: float) -> str:
    return f"${x:,.2f}" if x is not None else "—"


# --------------------------------------------------------------------- UI

st.set_page_config(
    page_title="Hyperliquid Live Dashboard",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Auto-refresh the whole page.
st.markdown(
    f'<meta http-equiv="refresh" content="{REFRESH_SECONDS}">',
    unsafe_allow_html=True,
)

st.title("📈 Hyperliquid Live Trading Dashboard")

state = load_state()

if state is None:
    st.warning(
        "No state file found at `state/live_state.json`.  Start "
        "`python live_trading.py` first; this dashboard will pick up the "
        "JSON it writes each iteration."
    )
    st.stop()

# Header — last update + iteration count.
last_ts = state.get("timestamp", "?")
iteration = state.get("iteration", 0)
engine = state.get("engine", {})

c1, c2, c3, c4 = st.columns(4)
c1.metric("Last update", last_ts.split("T")[-1] if "T" in last_ts else last_ts)
c2.metric("Iteration", iteration)
c3.metric("Trades executed", engine.get("trades_executed", 0))
c4.metric("Signals generated", engine.get("signals_generated", 0))

# ============================ Equity + Risk ==========================
st.subheader("Equity & Risk")

equity = state.get("equity", {})
risk = state.get("risk", {})

cur_eq = equity.get("current", 0)
hist = equity.get("history", [])
starting_eq = hist[0]["value"] if hist else cur_eq
pnl_pct = (cur_eq / starting_eq - 1) * 100 if starting_eq > 0 else 0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Equity", fmt_usd(cur_eq), fmt_pct(pnl_pct))
c2.metric("Risk level", str(risk.get("risk_level", "?")).upper())
c3.metric("Drawdown", f"{risk.get('current_drawdown', 0):.2f}%")
c4.metric("Daily loss", f"{risk.get('daily_loss', 0):.2f}%")

if risk.get("is_shutdown"):
    st.error(f"🚨 RISK SHUTDOWN — {risk.get('shutdown_reason', '?')}")

# Equity sparkline.
if hist:
    df_eq = pd.DataFrame(hist)
    df_eq["time"] = pd.to_datetime(df_eq["time"])
    df_eq = df_eq.set_index("time")
    st.line_chart(df_eq["value"], height=200)
else:
    st.info("Equity history will populate as the loop runs.")

# ============================ Positions ===============================
st.subheader("Open Positions")

positions = state.get("positions", {})
market_data = state.get("market_data", {})

if positions:
    rows = []
    for sym, size in positions.items():
        mkt = market_data.get(sym, {})
        mid = mkt.get("mid")
        notional = abs(size) * mid if mid else None
        rows.append({
            "Symbol": sym,
            "Size": f"{size:+.5f}",
            "Mid": fmt_usd(mid) if mid else "—",
            "Notional": fmt_usd(notional) if notional else "—",
            "Side": "LONG" if size > 0 else "SHORT",
        })
    st.table(pd.DataFrame(rows))
else:
    st.info("No open positions.")

# ============================ Market data =============================
st.subheader("Market Data")

if market_data:
    rows = []
    for sym, mkt in market_data.items():
        rows.append({
            "Symbol": sym,
            "Bid": fmt_usd(mkt.get("bid")),
            "Ask": fmt_usd(mkt.get("ask")),
            "Spread": (
                f"{(mkt['spread']/mkt['mid']*10000):.1f} bps"
                if mkt.get("mid") else "—"
            ),
            "Funding": (
                f"{mkt.get('funding', 0)*100:+.4f}%"
                if mkt.get("funding") is not None else "—"
            ),
            "Source": mkt.get("source", "—"),
            "Updated": (mkt.get("timestamp") or "—").split("T")[-1],
        })
    st.table(pd.DataFrame(rows))
else:
    st.info("No market data yet.")

# ============================ Recent trades ===========================
st.subheader("Recent Trades")

trades = state.get("recent_trades", [])
if trades:
    df_t = pd.DataFrame(trades)
    df_t["time"] = df_t["time"].str.split("T").str[-1]
    df_t["size"] = df_t["size"].apply(lambda x: f"{x:+.5f}")
    df_t = df_t[["time", "symbol", "side", "size", "source"]]
    df_t = df_t.iloc[::-1]  # newest first
    st.dataframe(df_t, use_container_width=True, height=300)
else:
    st.info("No trades placed yet.")

# ============================ Strategies ==============================
st.subheader("Active Strategies")

strats = state.get("strategies", [])
if strats:
    st.write(", ".join(strats))
else:
    st.info("No strategies initialized.")

# Footer.
st.caption(f"Auto-refresh every {REFRESH_SECONDS}s · "
           f"timeframe: {engine.get('timeframe', '?')}")
