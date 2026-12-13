#!/usr/bin/env bash
# Close a leftover TSLA position on the IBKR paper account through the droplet's
# gateway (own clientId 96, the bot keeps running and unblocks itself once flat).
#
#   bash tsla_flatten.sh            read-only: position, working orders, quote
#   bash tsla_flatten.sh go         close the position if it is exactly 160 shares
#   SHARES=<n> bash tsla_flatten.sh go     same for a different expected size
#   SYMBOL=SPCX SHARES=10349 bash tsla_flatten.sh [go]    another symbol (long or short)
#
# Safety: refuses unless the position equals the expected size, refuses while any
# TSLA order is working (that would be a live bracket of the bot), refuses when
# the bot's last status shows TSLA IN_TRADE or PENDING_ORDER.
# 09:30-16:00 New York: market order. 04:00-09:30 and 16:00-20:00: marketable
# limit order (0.3% through the quote) allowed outside regular hours. Otherwise refuses.
# Waits 60s for the fill; an unfilled order is cancelled again.
MODE="${1:-show}"
SHARES="${SHARES:-160}"
SYMBOL="${SYMBOL:-TSLA}"
ssh root@146.190.76.14 'bash -s' -- "$MODE" "$SHARES" "$SYMBOL" <<'EOF'
MODE="$1"; SHARES="$2"; SYMBOL="$3"
cd /opt/ms-orb-ibkr || exit 1
echo "=== Bot's last $SYMBOL status line ==="
grep "$SYMBOL | NY | State:" /var/log/ms-orb-ibkr.log | tail -1 | cut -c1-160
BOTSTATE=$(grep "$SYMBOL | NY | State:" /var/log/ms-orb-ibkr.log | tail -1 | sed -E 's/.*State: ([A-Z_]+).*/\1/')
./venv/bin/python3 - "$MODE" "$SHARES" "$BOTSTATE" "$SYMBOL" <<'PY'
import logging, math, sys
from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo
from ib_insync import IB, Stock, MarketOrder, LimitOrder

mode, expected, botstate = sys.argv[1], int(sys.argv[2]), sys.argv[3]
logging.getLogger("ib_insync").setLevel(logging.CRITICAL)
SYMBOL = sys.argv[4]
PREFIX = "" if SYMBOL == "TSLA" else f"SYMBOL={SYMBOL} "
have = lambda x: x is not None and not (isinstance(x, float) and math.isnan(x)) and x > 0

ib = IB()
ib.errorEvent += lambda reqId, code, msg, contract: (
    None if code in (2104, 2106, 2107, 2108, 2158) else print(f"  IB message {code}: {msg[:160]}"))
ib.connect("127.0.0.1", 4002, clientId=96, timeout=20, readonly=(mode != "go"))
print("=== Account ===")
print(", ".join(ib.managedAccounts()))

def position():
    ib.sleep(1)
    for p in ib.positions():
        if p.contract.symbol == SYMBOL:
            return int(p.position), p.avgCost
    return 0, 0.0

units, avg = position()
print(f"=== {SYMBOL} position ===")
print(f"{units} shares, average cost {avg:.4f}")

ib.reqAllOpenOrders()
ib.sleep(2)
working = [t for t in ib.trades()
           if t.contract.symbol == SYMBOL
           and t.orderStatus.status in ("PendingSubmit", "PreSubmitted", "Submitted", "ApiPending")]
print(f"=== Working {SYMBOL} orders (all clients): {len(working)} ===")
for t in working:
    o = t.order
    print(f"  id {o.orderId} client {o.clientId} {o.action} {o.totalQuantity} {o.orderType} "
          f"lmt={o.lmtPrice} aux={o.auxPrice} status={t.orderStatus.status} filled={t.orderStatus.filled}")

c = Stock(SYMBOL, "SMART", "USD")
ib.qualifyContracts(c)
ib.reqMarketDataType(4)
tk = ib.reqMktData(c, "", False, False)
ib.sleep(6)
print("=== Quote ===")
print(f"bid={tk.bid} ask={tk.ask} last={tk.last} close={tk.close}")

now = datetime.now(ZoneInfo("America/New_York"))
t = now.time()
weekday = now.weekday() < 5
rth = weekday and dtime(9, 30) <= t < dtime(16, 0)
ext = weekday and not rth and dtime(4, 0) <= t < dtime(20, 0)
print(f"=== New York time {now:%a %Y-%m-%d %H:%M} | "
      f"{'regular hours' if rth else 'extended hours' if ext else 'market closed'} ===")

def stop(msg):
    print(msg)
    ib.disconnect()
    sys.exit(0)

if mode != "go":
    stop(f"Read-only run: nothing sent. Close the position with:  "
         f"{PREFIX}SHARES={abs(units)} bash tsla_flatten.sh go")

print("=== Closing ===")
if units == 0:
    stop("Already flat: nothing to do.")
if abs(units) != expected:
    stop(f"REFUSED: position is {units} shares, expected {expected}. "
         f"If {units} is right, run:  {PREFIX}SHARES={abs(units)} bash tsla_flatten.sh go")
if working:
    stop(f"REFUSED: {SYMBOL} orders are working (listed above). Not touching a live bracket.")
if botstate in ("IN_TRADE", "PENDING_ORDER"):
    stop(f"REFUSED: the bot's last status shows {SYMBOL} {botstate}.")
if not (rth or ext):
    stop("REFUSED: outside 04:00-20:00 New York on a weekday; no order would fill now.")

action = "SELL" if units > 0 else "BUY"
qty = abs(units)
if rth:
    order = MarketOrder(action, qty)
    desc = "market"
else:
    ref = tk.bid if action == "SELL" else tk.ask
    if not have(ref):
        stop("REFUSED: no bid/ask outside regular hours, cannot price a limit order. "
             "Run again 09:30-16:00 New York.")
    px = round(ref * (0.997 if action == "SELL" else 1.003), 2)
    order = LimitOrder(action, qty, px)
    order.outsideRth = True
    desc = f"limit {px} (outside regular hours)"
order.tif = "DAY"
print(f"Sending {action} {qty} {SYMBOL} {desc}")
trade = ib.placeOrder(c, order)
# The order status alone is not trusted: gateway 10.50 sends notice 10349 on new
# orders and ib_insync then shows a live order as Cancelled. The position decides.
def pos_now():
    for p in ib.positions():
        if p.contract.symbol == SYMBOL:
            return int(p.position)
    return 0

waited = 0.0
while waited < 60 and trade.orderStatus.status != "Filled" and pos_now() != 0:
    ib.sleep(0.5)
    waited += 0.5
ib.sleep(1)
st = trade.orderStatus
print(f"Order status: {st.status} | filled {st.filled} | remaining {st.remaining} | average {st.avgFillPrice}")
if pos_now() != 0:
    ib.cancelOrder(order)
    ib.sleep(3)
    st = trade.orderStatus
    print(f"Position not closed in 60s: order cancelled. Status now {st.status}, filled {st.filled}")
for f in trade.fills:
    print(f"  fill {f.execution.side} {f.execution.shares} @ {f.execution.price} at {f.execution.time:%H:%M:%S} UTC")
units, avg = position()
print(f"=== {SYMBOL} position now: {units} shares ===")
print("FLAT. The bot logs 'account is flat again - trading unblocked' within a few minutes."
      if units == 0 else "NOT FLAT: run the script again without arguments and check.")
ib.disconnect()
PY
EOF
