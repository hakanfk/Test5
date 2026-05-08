"""
Diagnose Hyperliquid WebSocket connectivity.

Bypasses the SDK entirely.  Opens a raw WebSocket connection to the
Hyperliquid testnet endpoint and tries to subscribe to BTC's L2 book.
Reports exactly what happens at each step:
  - Did the TCP/TLS handshake succeed?
  - Did the server accept our subscribe request?
  - Did messages start flowing?

Run from the from_scratch/ directory:
    python test_websocket.py
"""

import json
import sys
import threading
import time

try:
    import websocket  # websocket-client
except ImportError:
    print("ERROR: websocket-client not installed.")
    print("Install with: pip install websocket-client")
    sys.exit(1)


URL_TESTNET = "wss://api.hyperliquid-testnet.xyz/ws"
URL_MAINNET = "wss://api.hyperliquid.xyz/ws"


# Shared state for the callbacks.
state = {
    'opened': False,
    'subscribed': False,
    'msg_count': 0,
    'last_error': None,
    'last_close': None,
}


def on_open(ws):
    state['opened'] = True
    print(f"[OPEN ] WebSocket TCP/TLS handshake succeeded.")
    sub = {
        "method": "subscribe",
        "subscription": {"type": "l2Book", "coin": "BTC"},
    }
    print(f"[SEND ] {json.dumps(sub)}")
    ws.send(json.dumps(sub))


def on_message(ws, msg):
    state['msg_count'] += 1
    if state['msg_count'] == 1:
        print(f"[MSG 1] First message received (len={len(msg)})")
        print(f"        Preview: {msg[:200]}")
        state['subscribed'] = True
    elif state['msg_count'] <= 3:
        print(f"[MSG {state['msg_count']}] (len={len(msg)})")


def on_error(ws, err):
    state['last_error'] = err
    print(f"[ERROR] {type(err).__name__}: {err}")


def on_close(ws, code, reason):
    state['last_close'] = (code, reason)
    print(f"[CLOSE] code={code}, reason={reason!r}")


def main():
    url = URL_TESTNET
    if len(sys.argv) > 1 and sys.argv[1] == '--mainnet':
        url = URL_MAINNET

    # Show library and runtime versions for the bug report.
    print("=" * 60)
    print(f"websocket-client version: {websocket.__version__}")
    print(f"Python version:           {sys.version.split()[0]}")
    print(f"Target URL:               {url}")
    print("=" * 60)

    ws = websocket.WebSocketApp(
        url,
        on_open=on_open,
        on_message=on_message,
        on_error=on_error,
        on_close=on_close,
    )

    # Run in a background thread so we can time out cleanly.
    thread = threading.Thread(target=ws.run_forever, daemon=True)
    thread.start()

    # Wait up to 8 seconds for activity.
    time.sleep(8)
    try:
        ws.close()
    except Exception:
        pass

    print("=" * 60)
    print("RESULT:")
    print(f"  TLS/handshake opened:  {state['opened']}")
    print(f"  Subscribed (got msg):  {state['subscribed']}")
    print(f"  Total messages:        {state['msg_count']}")
    print(f"  Last error:            {state['last_error']}")
    print(f"  Last close:            {state['last_close']}")
    print("=" * 60)

    if state['opened'] and state['msg_count'] > 0:
        print("VERDICT: WebSocket works fine standalone — the SDK is doing")
        print("         something different that's failing.  Likely a header,")
        print("         subscription format, or threading issue inside the SDK.")
    elif state['opened']:
        print("VERDICT: TLS handshake works but server didn't send any messages.")
        print("         Either subscription was malformed or server stopped.")
    elif state['last_error']:
        print("VERDICT: Connection failed at the network/TLS layer.")
        print("         Check websocket-client version (try `pip install -U websocket-client`)")
        print("         or try with VPN if you suspect geo-block.")
    else:
        print("VERDICT: Inconclusive — no error and no open.  Check above output.")


if __name__ == "__main__":
    main()
