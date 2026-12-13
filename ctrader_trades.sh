#!/usr/bin/env bash
# Read-only: trades a cTrader bot instance recorded since a date, totals per
# instrument, and when its orders started failing. Changes nothing on the droplet.
#   bash ctrader_trades.sh                    FTMO trial #2 (from 2026-11-17)
#   bash ctrader_trades.sh orb 2026-12-10     other instance / other start date
# Asks for the root password once. Times are UTC.
INST="${1:-}"; [ "$INST" = "main" ] && INST=""
SINCE="${2:-2026-11-17}"
SVC="ms-orb-ctrader${INST:+-$INST}"
case "$SVC" in ms-orb-ctrader|ms-orb-ctrader-orb) ;; *) echo "Unknown instance '$1'"; exit 1;; esac
ssh root@146.190.76.14 "SVC=$SVC SINCE=$SINCE bash -s" <<'EOF'
LOG=/var/log/$SVC.log
cd /opt/$SVC || exit 1
echo "=== $SVC | trades since $SINCE ==="
./venv/bin/python3 - "$SINCE" <<'PY'
import sqlite3, sys
since = sys.argv[1]
con = sqlite3.connect("file:trades.db?mode=ro", uri=True)
rows = con.execute(
    "SELECT instrument, direction, entry_time, entry_price, stop_loss, take_profit, units, "
    "exit_time, exit_price, exit_reason, pnl, rr_achieved FROM trades "
    "WHERE entry_time >= ? ORDER BY entry_time", (since,)).fetchall()
f = lambda v, n=2: "-" if v is None else f"{v:.{n}f}"
print("instrument,dir,entry_time,entry,sl,tp,units,exit_time,exit,reason,pnl,R")
for r in rows:
    print(",".join([r[0], r[1], str(r[2])[:16], f(r[3]), f(r[4]), f(r[5]), f(r[6]),
                    str(r[7])[:16] if r[7] else "-", f(r[8]), r[9] or "OPEN/NOT LOGGED", f(r[10]), f(r[11], 3)]))
print()
print("=== Totals per instrument (closed trades only) ===")
print("instrument,trades,closed,wins,stops,targets,time_exits,pnl,sum_R")
for inst in sorted({r[0] for r in rows}) + ["ALL"]:
    sel = [r for r in rows if inst == "ALL" or r[0] == inst]
    cl = [r for r in sel if r[10] is not None]
    cnt = lambda reason: sum(1 for r in cl if (r[9] or "").startswith(reason))
    print(",".join(map(str, [inst, len(sel), len(cl), sum(1 for r in cl if r[10] > 0),
                             cnt("stop"), cnt("target"), cnt("time"),
                             f(sum(r[10] for r in cl)), f(sum(r[11] or 0 for r in cl), 2)])))
PY
echo
echo "=== ORDER FAILED lines per day ==="
grep "ORDER FAILED" "$LOG" | cut -c1-10 | sort | uniq -c
echo "=== Last 3 order/fill lines that were not failures ==="
grep -E "ORDER PLACED|FILLED|Position closed detected|EXIT LOGGED" "$LOG" | tail -3 | cut -c1-220
echo "=== First 3 ORDER FAILED lines ==="
grep "ORDER FAILED" "$LOG" | head -3 | cut -c1-220
echo "=== Balance lines (last 3) ==="
grep -iE "balance" "$LOG" | grep -v "State:" | tail -3 | cut -c1-200
EOF
