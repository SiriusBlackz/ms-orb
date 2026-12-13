#!/usr/bin/env bash
# Set MAX_POSITION_NOTIONAL_MULT in the TSLA + SpaceX instance's .env and restart it.
# Usage: bash ctrader_bot/deploy/orb_set_cap.sh [mult]     (default 2 = 2x balance; 0 = no cap)
# Deploy the code first (INSTANCE=orb SERVER=146.190.76.14 bash ctrader_bot/deploy/deploy.sh):
# older code ignores the setting. One password prompt. Touches no other setting.
# Refuses while the bot's last status shows an open trade or a pending order.
set -euo pipefail
SERVER="${SERVER:-146.190.76.14}"
MULT="${1:-2}"
[[ "$MULT" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "Multiple must be a number like 2 or 1.5"; exit 1; }

ssh "root@$SERVER" 'bash -s' <<EOF
set -euo pipefail
SVC=ms-orb-ctrader-orb
LOG=/var/log/\$SVC.log
cd /opt/\$SVC
BUSY=\$(tail -n 400 "\$LOG" | grep "State:" | tail -2 | grep -E "IN_TRADE|PENDING_ORDER" || true)
if [ -n "\$BUSY" ]; then
  echo "REFUSED: the bot is in a trade or has a pending order:"; echo "\$BUSY" | cut -c1-160
  exit 0
fi
grep -q "cap_position_size" strategy.py || { echo "REFUSED: the code on the droplet has no size cap yet - deploy first."; exit 0; }
cp -p .env ".env.bak.\$(date +%Y%m%d-%H%M%S)"
echo "Before: \$(grep '^MAX_POSITION_NOTIONAL_MULT=' .env || echo 'not set')"
sed -i -e '/^MAX_POSITION_NOTIONAL_MULT=/d' .env
[ -z "\$(tail -c1 .env)" ] || echo >> .env
echo "MAX_POSITION_NOTIONAL_MULT=$MULT" >> .env
chown msorbbot:msorbbot .env
echo "After:  \$(grep '^MAX_POSITION_NOTIONAL_MULT=' .env)"
systemctl restart \$SVC
echo "Restarted; waiting 20s..."
sleep 20
systemctl is-active \$SVC || true
tail -60 "\$LOG" | grep -E "Max position notional|Risk per trade|authorized|Balance|ERROR|WARNING" | tail -8 | cut -c1-200
EOF
