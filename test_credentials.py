"""
Diagnose the 422 / 'Failed to deserialize' error when calling Hyperliquid's
/info endpoint with clearinghouseState.

This script:
  1. Derives the wallet address from the private key in config.
  2. Compares it to the api_key field — flags if they DON'T match.
  3. Sends a raw HTTP POST (bypassing the SDK entirely) to /info
     with clearinghouseState for both the configured address AND the
     derived address.
  4. Prints what each one returns, so we can see exactly what the server
     says.

No async, no SDK — just `requests`.  Run from from_scratch/:
    python test_credentials.py
"""

import json
import sys
from pathlib import Path

import requests
from eth_account import Account


CONFIG_PATH = Path('config/config.json')
MAINNET = 'https://api.hyperliquid.xyz/info'
TESTNET = 'https://api.hyperliquid-testnet.xyz/info'


def main():
    with open(CONFIG_PATH) as f:
        config = json.load(f)
    broker = config['broker']

    api_key = (broker.get('api_key') or '').strip()
    secret_key = (broker.get('secret_key') or '').strip()
    testnet = broker.get('testnet', True)
    base_url = TESTNET if testnet else MAINNET

    print("=" * 60)
    print(f"Endpoint:   {base_url}")
    print(f"Testnet:    {testnet}")
    print(f"api_key (wallet address): {api_key}")
    print(f"secret_key length:        {len(secret_key)} chars (expected 66 with 0x)")
    print("=" * 60)

    # ------- 1. Derive wallet address from private key -------
    if not secret_key:
        print("ERROR: no secret_key in config.")
        sys.exit(1)
    try:
        derived = Account.from_key(secret_key).address
    except Exception as e:
        print(f"ERROR: Could not derive address from secret_key: {e}")
        sys.exit(1)

    print(f"\nDerived address from private key: {derived}")
    print(f"Configured api_key:                {api_key}")

    api_lower = api_key.lower()
    derived_lower = derived.lower()
    if api_lower == derived_lower:
        print("OK  api_key matches the address derived from secret_key.")
    else:
        print("✗   MISMATCH: api_key does NOT match the wallet that signs orders!")
        print("    Either:")
        print("      a) api_key is wrong (use the address derived above), or")
        print("      b) secret_key is wrong (use the key for the api_key wallet).")
        # We'll still try both addresses below to see which (if either) the
        # exchange actually recognizes.

    # ------- 2. Raw HTTP test for both addresses -------
    addresses_to_try = [api_key]
    if api_lower != derived_lower:
        addresses_to_try.append(derived)

    for addr in addresses_to_try:
        print()
        print("-" * 60)
        print(f"Testing /info clearinghouseState with: {addr}")
        body = {"type": "clearinghouseState", "user": addr}
        print(f"Request body: {json.dumps(body)}")
        try:
            r = requests.post(
                base_url,
                json=body,
                timeout=10,
                headers={"Content-Type": "application/json"},
            )
            print(f"HTTP {r.status_code}")
            print(f"Response (first 500 chars): {r.text[:500]}")
        except Exception as e:
            print(f"REQUEST ERROR: {e}")

    # ------- 3. Bonus: is the user even known to the exchange? -------
    print()
    print("-" * 60)
    print("Bonus: 'meta' (no user-specific data) — should always succeed.")
    try:
        r = requests.post(
            base_url,
            json={"type": "meta"},
            timeout=10,
            headers={"Content-Type": "application/json"},
        )
        print(f"HTTP {r.status_code}")
        if r.status_code == 200:
            j = r.json()
            print(f"Universe count: {len(j.get('universe', []))}")
        else:
            print(f"Body: {r.text[:300]}")
    except Exception as e:
        print(f"REQUEST ERROR: {e}")


if __name__ == '__main__':
    main()
