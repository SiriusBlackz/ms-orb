#!/usr/bin/env bash
# Read-only diagnosis: why the IB Gateway API stopped answering (TSLA bot crash-looping
# since 2026-11-24 04:01 UTC). Usage: bash tsla_gateway_diag.sh   (normal terminal,
# root password once). Changes nothing on the droplet.
ssh root@146.190.76.14 'bash -s' <<'EOF'
export LC_ALL=C
LOG=/var/log/ms-orb-ibkr.log
echo "=== Droplet time / disk ==="
date -u
df -h / | tail -1
ls -la /var/log/ms-orb-ibkr.log /var/log/ib-gateway-watchdog.log 2>&1

echo "=== Containers (all) ==="
docker ps -a --format '{{.Names}} | {{.Image}} | {{.Status}}' < /dev/null

echo "=== Watchdog timer ==="
systemctl is-active ib-gateway-watchdog.timer
systemctl list-timers ib-gateway-watchdog.timer --no-pager 2>&1 | head -3
echo "=== Watchdog log: line count per day (last 10 days) ==="
cut -c1-10 /var/log/ib-gateway-watchdog.log | sort | uniq -c | tail -10
echo "=== Watchdog log: last 15 lines ==="
tail -15 /var/log/ib-gateway-watchdog.log | cut -c1-220

echo "=== Java (gateway) process inside the container ==="
C=$(docker ps --format '{{.Names}}' < /dev/null | grep -i gateway | head -1)
echo "container: $C"
docker exec "$C" sh -c 'ps aux 2>/dev/null | grep -iE "java|ibc|socat" | grep -v grep | cut -c1-160' < /dev/null

echo "=== Gateway log around the failure (2026-11-24 03:30-04:10 UTC) ==="
docker logs -t --since 2026-11-24T03:30:00Z --until 2026-11-24T04:10:00Z "$C" < /dev/null 2>&1 | cut -c1-260 | tail -40
echo "=== Gateway log: login / 2FA / restart / error lines, last 40 ==="
docker logs -t "$C" < /dev/null 2>&1 \
  | grep -iE "login|2fa|second factor|restart|exit|shutdown|fail|error|competing|session|password|expired|unsupported|version|read-only" \
  | cut -c1-260 | tail -40
echo "=== Gateway log: last 25 lines ==="
docker logs -t --tail 25 "$C" < /dev/null 2>&1 | cut -c1-260

T=$(mktemp); trap 'rm -f "$T"' EXIT
tail -c 60000000 "$LOG" | awk 'substr($0,1,10) >= "2026-11-23" && substr($0,1,13) <= "2026-11-24 04"' > "$T"
echo "=== Bot on Mon 2026-11-23: first 6 data-timeout lines ==="
grep -E "reqHistoricalData: Timeout|No historical data query" "$T" | head -6 | cut -c1-230
echo "=== Bot on Mon 2026-11-23: data timeouts per hour (UTC) ==="
grep "reqHistoricalData: Timeout" "$T" | cut -c1-13 | sort | uniq -c
echo "=== Bot: candle / range / lag lines seen on 2026-11-23 (first 8) ==="
grep -iE "candle|range|lag|stale|delayed|market data" "$T" | grep -v "State:" | head -8 | cut -c1-230
echo "=== Bot: IB error codes on 2026-11-23/24 (count, text) ==="
grep -E "Error [0-9]+, reqId" "$T" | sed -E 's/.*(Error [0-9]+), reqId -?[0-9]+: (.{0,120}).*/\1: \2/' | sort | uniq -c | sort -rn | head -10
echo "=== Bot: the 30 lines before it stopped (2026-11-24 ~04:01 UTC) ==="
n=$(grep -n "IBKR trading bot stopped" "$T" | tail -1 | cut -d: -f1)
[ -n "$n" ] && sed -n "$((n-30)),${n}p" "$T" | grep -v "reqHistoricalData\|No historical data" | cut -c1-230
EOF
