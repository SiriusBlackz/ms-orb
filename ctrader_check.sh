#!/usr/bin/env bash
# Read-only status check of a cTrader bot instance. Changes nothing on the droplet.
#   bash ctrader_check.sh        FTMO trial bot (ms-orb-ctrader, XAU + NAS Tokyo)
#   bash ctrader_check.sh orb    TSLA + SpaceX NY bot (ms-orb-ctrader-orb)
# Asks for the root password once. Log timestamps are UTC
# (Tokyo range starts 23:00 UTC; NY range 14:30 UTC in winter, 13:30 in summer).
SVC="ms-orb-ctrader${1:+-$1}"
case "$SVC" in ms-orb-ctrader|ms-orb-ctrader-orb) ;; *) echo "Unknown instance '$1'"; exit 1;; esac
ssh root@146.190.76.14 "SVC=$SVC bash -s" <<'EOF'
LOG=/var/log/$SVC.log
echo "=== Instance: $SVC ==="
ct() { tail -n 200000 "$LOG"; }

echo "=== Droplet time (UTC) ==="
date -u
echo "=== Service ==="
systemctl is-active "$SVC"
systemctl show "$SVC" -p ActiveEnterTimestamp -p NRestarts
echo "=== Log file: size and last write ==="
ls -l --time-style=long-iso "$LOG"
echo "=== Startup settings (latest) ==="
ct | grep -E "Risk per trade|RR Target|Max trades per session|Environment:|Balance|Instruments|Sessions|Stop mode|STOP_MODE|HTF" | tail -6 | cut -c1-200
echo "=== Broker volume limits (minVol / step) ==="
ct | grep -i "minVol" | tail -4 | cut -c1-240
echo "=== Signals, orders, fills, exits, skips (last 40) ==="
ct | grep -E "SIGNAL|ORDER PLACED|ORDER FILLED|ORDER FAILED|EXIT LOGGED|Position closed|Position size is 0" \
  | grep -v "State:" | cut -c1-240 | tail -40
echo "=== 'Position size is 0' skips: count per day ==="
ct | grep "Position size is 0" | cut -c1-10 | sort | uniq -c
echo "=== WARNING/ERROR lines per day (last 10 days) ==="
ct | grep -E "\| (WARNING|ERROR) " | cut -c1-10 | sort | uniq -c | tail -10
echo "=== Most frequent WARNING/ERROR messages ==="
ct | grep -E "\| (WARNING|ERROR) " | cut -d'|' -f3- | cut -c1-200 | sort | uniq -c | sort -rn | head -8
echo "=== Latest status block ==="
ct | grep -A 8 "=== Status" | cut -c1-240 | tail -9
echo "=== Last 5 log lines ==="
ct | tail -5 | cut -c1-240
EOF
