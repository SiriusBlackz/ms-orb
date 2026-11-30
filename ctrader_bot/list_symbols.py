#!/usr/bin/env python3
"""List the broker's cTrader symbols whose name or description matches a term.

Used to find the exact symbol names for SYMBOL_MAP on a new account, e.g.

    python3 list_symbols.py TSLA TESLA SPACE SPCX

Reads the same .env / token file as the bot, so run it from the bot's
directory and only while that instance's bot is NOT running (it would share,
and could rotate, the same tokens). Read-only: it places no orders.
"""

import logging
import os
import sys

# Resolve no instruments at connect time; this tool only reads the symbol list.
os.environ["INSTRUMENTS"] = "__NONE__"

from ctrader_client import CTraderConnection, PT, VOLUME_SCALE  # noqa: E402


def main() -> int:
    terms = [t.upper() for t in sys.argv[1:]]
    if not terms:
        print("Usage: python3 list_symbols.py TERM [TERM ...]")
        return 2
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    conn = CTraderConnection()
    conn.start()
    if not conn.ready.wait(timeout=45):
        print("Could not connect/authorise — check account ID, tokens and environment in .env")
        return 1

    listed = conn.call(conn._request(
        PT["SYMBOLS_LIST_REQ"], {"ctidTraderAccountId": conn.account_id},
        expect=PT["SYMBOLS_LIST_RES"])).get("symbol", [])
    print(f"Account {conn.account_id}: {len(listed)} symbols listed")

    hits = [s for s in listed
            if any(t in (s.get("symbolName", "") + " " + s.get("description", "")).upper()
                   for t in terms)]
    if not hits:
        print(f"No symbol matches {terms}")
        return 0

    details = {}
    ids = [int(s["symbolId"]) for s in hits][:60]
    try:
        payload = conn.call(conn._request(
            PT["SYMBOL_BY_ID_REQ"],
            {"ctidTraderAccountId": conn.account_id, "symbolId": ids},
            expect=PT["SYMBOL_BY_ID_RES"]))
        details = {int(d["symbolId"]): d for d in payload.get("symbol", [])}
    except Exception as e:  # details are a bonus; names are what matters
        print(f"(could not fetch symbol details: {e})")

    print(f"{'name':<22} {'enabled':<8} {'digits':<7} {'min units':<10} {'step units':<11} description")
    for s in sorted(hits, key=lambda s: s.get("symbolName", "")):
        d = details.get(int(s["symbolId"]), {})
        min_u = int(d["minVolume"]) / VOLUME_SCALE if "minVolume" in d else ""
        step_u = int(d["stepVolume"]) / VOLUME_SCALE if "stepVolume" in d else ""
        print(f"{s.get('symbolName', ''):<22} {str(s.get('enabled', '')):<8} "
              f"{str(d.get('digits', '')):<7} {str(min_u):<10} {str(step_u):<11} "
              f"{s.get('description', '')}")
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)  # the IO thread is a daemon loop; exit without waiting on it
