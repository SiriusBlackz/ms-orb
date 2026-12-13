#!/usr/bin/env bash
# Read-only status check of the TSLA (IBKR paper) bot since its 2026-11-22 redeploy.
# Usage: bash tsla_status.sh   (normal terminal; asks for the root password once)
# Changes nothing on the droplet. Log timestamps: see the "droplet time" line.
ssh root@146.190.76.14 'bash -s' <<'EOF'
export LC_ALL=C
LOG=/var/log/ms-orb-ibkr.log
T=$(mktemp); trap 'rm -f "$T"' EXIT
# only lines from the redeploy onwards
tail -c 60000000 "$LOG" | awk 'substr($0,1,10) >= "2026-11-22"' > "$T"

echo "=== Droplet time ==="
date -u; date
echo "=== Service ==="
systemctl is-active ms-orb-ibkr
systemctl show ms-orb-ibkr -p ActiveEnterTimestamp -p NRestarts
echo "=== IB Gateway container ==="
docker ps --format '{{.Names}} | {{.Image}} | {{.Status}}' < /dev/null
echo "=== Log file: last write, lines since 2026-11-22 ==="
ls -l --time-style=long-iso "$LOG"; wc -l < "$T"
echo "=== Startup settings (latest) ==="
grep -E "Instruments:|rules \||Contract|DISABLED|Risk per trade|Max position|Connection:|Account|NetLiq|Balance" "$T" | tail -12 | cut -c1-220
echo "=== Startup reconciliation / blocks ==="
grep -E "TRADING BLOCKED|ADOPT|Adopt|adopt|reconcil|Reconcil|stale order|Read-Only|Error 321" "$T" | tail -8 | cut -c1-240
echo "=== CANDLE LAG per day: bars, max lag (s), bars over 180s ==="
grep "CANDLE LAG" "$T" | sed -E 's/^([0-9-]{10}).*bar closed ([0-9]+)s ago.*/\1 \2/' \
  | awk '{n[$1]++; if($2>m[$1])m[$1]=$2; if($2>180)o[$1]++} END{for(d in n)print d, n[d], m[d], o[d]+0}' | sort
echo "=== Session events: range, signals, orders, fills, exits (last 60) ==="
grep -E "SIGNAL|ORDER|FILLED|SLIPPAGE|EXIT|Exit|exit|Range|RANGE|SESSION_CLOSED|IN_TRADE|WATCHING|skip|Skip|SKIP|stale|Stale" "$T" \
  | grep -v "State:" | grep -v "CANDLE LAG" | cut -c1-260 | tail -60
echo "=== WARNING/ERROR lines per day ==="
grep -E "\| *(WARNING|ERROR|CRITICAL) *\|" "$T" | cut -c1-10 | sort | uniq -c
echo "=== Most frequent WARNING/ERROR messages ==="
grep -E "\| *(WARNING|ERROR|CRITICAL) *\|" "$T" | cut -d'|' -f3- | cut -c1-180 \
  | sed -E 's/[0-9]+/N/g' | sort | uniq -c | sort -rn | head -10
echo "=== Latest status block ==="
grep -A 3 "=== Status" "$T" | tail -4 | cut -c1-240
echo "=== Last 5 log lines ==="
tail -5 "$T" | cut -c1-240
echo "=== Trades in ibkr_trades.db ==="
cd /opt/ms-orb-ibkr
python3 - <<'PY'
import sqlite3
con = sqlite3.connect("file:ibkr_trades.db?mode=ro", uri=True)
try:
    rows = con.execute(
        "SELECT instrument, direction, entry_time, entry_price, stop_loss, take_profit, units, "
        "exit_time, exit_price, exit_reason, pnl, rr_achieved, opening_range_high, opening_range_low "
        "FROM trades ORDER BY entry_time").fetchall()
except Exception as e:
    print("error:", e); rows = []
print(f"{len(rows)} trades")
print("instrument,direction,entry_time,entry,sl,tp,units,exit_time,exit,reason,pnl,rr,or_high,or_low")
for r in rows:
    print(",".join("" if v is None else str(v) for v in r))
PY
EOF
