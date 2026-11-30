#!/usr/bin/env bash
# Bring the TSLA (IBKR paper) bot back after the 2026-11-24 gateway outage and
# stop it recurring. Run on the Mac in a normal terminal:
#     bash tsla_recover.sh        (one password prompt, about 3.5 minutes)
#
# What it changes on the droplet:
#   1. Installs the fixed gateway watchdog (it was restarting a container name
#      that no longer exists) and a new timer that restarts the gateway at
#      08:30 New York, Mon-Fri.
#   2. Compresses the 920 MB bot log to a dated .gz and starts a fresh one.
#   3. Restarts the gateway (fresh login), then the bot, and shows the result.
# It places no orders and does not touch ibkr_trades.db.
set -euo pipefail
cd "$(dirname "$0")"
D=ibkr_bot/deploy

{
  # ship the two repo files inside the remote script (single ssh, single password)
  echo "mkdir -p /opt/ms-orb-ibkr/deploy"
  for f in gateway_watchdog.sh setup_watchdog.sh; do
    echo "cat > /opt/ms-orb-ibkr/deploy/$f <<'MSORB_FILE_END'"
    cat "$D/$f"
    echo "MSORB_FILE_END"
  done
  cat <<'EOF'
export LC_ALL=C
LOG=/var/log/ms-orb-ibkr.log

echo "=== 1. installing watchdog + daily restart timer ==="
bash /opt/ms-orb-ibkr/deploy/setup_watchdog.sh < /dev/null
rm -f /var/run/ib-gateway-watchdog.fails
systemctl list-timers 'ib-gateway-*' --no-pager | head -4

echo "=== 2. stopping bot, archiving its log ==="
systemctl stop ms-orb-ibkr
ARCH="$LOG.$(date -u +%Y%m%d-%H%M%S).gz"
if gzip -c "$LOG" > "$ARCH"; then
  : > "$LOG"
  ls -la "$ARCH" "$LOG"
else
  echo "archive failed, log left as it was"; rm -f "$ARCH"
fi

echo "=== 3. restarting gateway, waiting 100s for login ==="
cd /opt/ms-orb-ibkr/deploy || exit 1
docker compose restart < /dev/null
sleep 100
echo "--- gateway login lines (want 'Login has completed', no 'Unrecognized Username') ---"
docker compose logs --no-color --since 3m < /dev/null 2>&1 \
  | grep -iE "Login has completed|Unrecognized|Re-login|second factor|2FA|Read-Only|read-only|Existing session|locked|expired" \
  | cut -c1-220 | tail -12

echo "=== 4. watchdog probe (real API handshake) ==="
if /usr/local/bin/ib-gateway-watchdog.sh < /dev/null; then echo "watchdog script ran"; fi
tail -3 /var/log/ib-gateway-watchdog.log | cut -c1-200
echo "(no new PROBE FAILED line above with the current time = the API answered)"

echo "=== 5. starting bot, waiting 45s ==="
systemctl start ms-orb-ibkr
sleep 45
echo "service: $(systemctl is-active ms-orb-ibkr)"
echo "--- bot log since start ---"
cut -c1-230 "$LOG" | tail -45
date -u
EOF
} | ssh root@146.190.76.14 'bash -s'
