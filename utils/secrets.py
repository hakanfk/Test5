"""
Resolve Hyperliquid credentials from env vars or config, with env winning.

Order of precedence:
  1. HYPERLIQUID_API_KEY    / HYPERLIQUID_SECRET_KEY  environment variables
  2. broker.api_key         / broker.secret_key       in config.json

Either source is fine; env vars are recommended for shared / cloned repos so
secrets never sit in a tracked file.
"""

import os
from pathlib import Path
from typing import Tuple

# Auto-load a .env file from the project root if python-dotenv is available.
# This lets `HYPERLIQUID_API_KEY=…` in .env be picked up without the user
# having to `source` it manually.
try:
    from dotenv import load_dotenv
    _ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
    if _ENV_PATH.exists():
        load_dotenv(_ENV_PATH, override=False)
except ImportError:
    pass


def resolve_credentials(broker_config: dict, required: bool = True) -> Tuple[str, str]:
    """Return (api_key, secret_key), preferring env vars over config.

    Set required=False for historical/backtest mode where empty strings
    are acceptable (no orders will be placed).
    """
    api_key = (os.environ.get("HYPERLIQUID_API_KEY")
               or broker_config.get("api_key") or "").strip()
    secret_key = (os.environ.get("HYPERLIQUID_SECRET_KEY")
                  or broker_config.get("secret_key") or "").strip()

    if required and (not api_key or not secret_key):
        raise RuntimeError(
            "Missing Hyperliquid credentials. Set HYPERLIQUID_API_KEY and "
            "HYPERLIQUID_SECRET_KEY in your environment, or fill them into "
            "config/config.json (gitignored)."
        )
    return api_key, secret_key
