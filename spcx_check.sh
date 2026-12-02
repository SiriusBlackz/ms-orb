#!/usr/bin/env bash
# Read-only: what is the contract the IBKR bot trades as SPCX, and can the paper
# account short it? Asks the droplet's gateway (clientId 95, read-only connection);
# sends no orders and changes nothing. Works with the market closed, but the
# shortable figures may only arrive during market hours.
# Usage: bash spcx_check.sh [SYMBOL]      (default SPCX; one password prompt)
SYMBOL="${1:-SPCX}"
ssh root@146.190.76.14 'bash -s' -- "$SYMBOL" <<'EOF'
SYMBOL="$1"
cd /opt/ms-orb-ibkr || exit 1
echo "=== Contract the bot qualified (latest log line) ==="
grep "Contract qualified: $SYMBOL" /var/log/ms-orb-ibkr.log | tail -1 | cut -c1-160
./venv/bin/python3 - "$SYMBOL" <<'PY'
import logging, math, sys
from ib_insync import IB, Stock

symbol = sys.argv[1]
logging.getLogger("ib_insync").setLevel(logging.CRITICAL)
ok = lambda x: x is not None and not (isinstance(x, float) and math.isnan(x))

ib = IB()
ib.errorEvent += lambda reqId, code, msg, contract: (
    None if code in (2104, 2106, 2107, 2108, 2158) else print(f"  IB message {code}: {msg[:160]}"))
ib.connect("127.0.0.1", 4002, clientId=95, timeout=20, readonly=True)
print("=== Account ===")
print(", ".join(ib.managedAccounts()))

print(f"=== Every US stock contract IB returns for {symbol} ===")
details = ib.reqContractDetails(Stock(symbol, "SMART", "USD"))
if not details:
    print("none - IB does not know this symbol as a USD stock on SMART")
for d in details:
    c = d.contract
    print(f"conId {c.conId} | {c.symbol} | primary exchange {c.primaryExchange} | {c.currency}")
    print(f"  company name : {d.longName}")
    print(f"  type         : {d.stockType} | {d.industry} / {d.category} / {d.subcategory}")
    print(f"  min tick     : {d.minTick} | time zone {d.timeZoneId}")
    print(f"  regular hours: {(d.liquidHours or '')[:70]}")
    ids = ", ".join(f"{t.tag}={t.value}" for t in (d.secIdList or []))
    if ids:
        print(f"  ids          : {ids}")
    print(f"  order types  : {'MKT' in (d.orderTypes or '').split(',')} (MKT) "
          f"{'STP' in (d.orderTypes or '').split(',')} (STP) {'LMT' in (d.orderTypes or '').split(',')} (LMT)")

print(f"=== Other securities matching the name {symbol} ===")
try:
    for m in (ib.reqMatchingSymbols(symbol) or [])[:8]:
        c = m.contract
        print(f"conId {c.conId} | {c.symbol} | {c.secType} | {c.primaryExchange} | {c.currency}")
except Exception as e:
    print("lookup failed:", e)

if details:
    c = details[0].contract
    print(f"=== Quote and shortability for conId {c.conId} ===")
    ib.reqMarketDataType(4)
    shortable = []
    tk = ib.reqMktData(c, "236", False, False)     # 236 = shortable shares
    tk.updateEvent += lambda t: shortable.extend(
        x.price for x in t.ticks if x.tickType == 46)   # 46 = shortable level
    ib.sleep(10)
    names = {1: "real-time", 2: "real-time (frozen, market closed)",
             3: "DELAYED 15 min", 4: "DELAYED (frozen, market closed)"}
    print(f"data type: {names.get(tk.marketDataType, tk.marketDataType)}")
    print(f"bid={tk.bid} ask={tk.ask} last={tk.last} close={tk.close}")
    print(f"shortable shares reported: {tk.shortableShares if ok(tk.shortableShares) else 'not reported'}")
    if shortable:
        lvl = shortable[-1]
        text = ("shares available to short" if lvl > 2.5 else
                "short only with a locate (may be refused)" if lvl > 1.5 else
                "NOT available to short")
        print(f"shortable level: {lvl} = {text}")
    else:
        print("shortable level: not reported (try again during market hours)")
    ib.cancelMktData(c)

    print("=== Last 5 daily bars (price check against the company you expect) ===")
    try:
        bars = ib.reqHistoricalData(c, "", "5 D", "1 day", "TRADES", True, formatDate=1, timeout=20)
        for b in bars:
            print(f"{b.date}  open {b.open}  high {b.high}  low {b.low}  close {b.close}  volume {int(b.volume)}")
        if not bars:
            print("no bars returned")
    except Exception as e:
        print("history request failed:", e)

    print("=== Latest session in 5-minute bars: opening range and first close outside it ===")
    try:
        m5 = ib.reqHistoricalData(c, "", "1 D", "5 mins", "TRADES", True, formatDate=1, timeout=20)
        rng = m5[:6]                      # 09:30-10:00 New York
        if len(m5) > 6:
            hi, lo = max(b.high for b in rng), min(b.low for b in rng)
            print(f"session {m5[0].date:%Y-%m-%d} | range high {hi} low {lo} | {len(m5)} bars")
            hit = next((b for b in m5[6:] if b.close > hi or b.close < lo), None)
            if hit:
                side = "above the high" if hit.close > hi else "below the low"
                # time of day from the distance to the first bar (09:30), whatever zone IB reports in
                mins = int((hit.date - m5[0].date).total_seconds() // 60) + 570
                inside = "inside" if mins < 12 * 60 + 55 else "AFTER"
                print(f"first close {side}: bar starting {mins // 60:02d}:{mins % 60:02d} New York, close {hit.close} "
                      f"({inside} the 10:00-13:00 entry window)")
            else:
                print("no 5-minute bar closed outside the range")
        else:
            print("not enough bars yet")
    except Exception as e:
        print("5-minute history request failed:", e)
ib.disconnect()
PY
EOF
