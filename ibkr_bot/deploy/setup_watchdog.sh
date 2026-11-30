#!/usr/bin/env bash
# Install the IB Gateway watchdog (systemd service + 5-minute timer).
# Run on the droplet as root from this directory:  bash setup_watchdog.sh
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"

install -m 755 "$DIR/gateway_watchdog.sh" /usr/local/bin/ib-gateway-watchdog.sh
touch /var/log/ib-gateway-watchdog.log

cat > /etc/systemd/system/ib-gateway-watchdog.service <<'EOF'
[Unit]
Description=IB Gateway API watchdog (probe + restart on failure)
After=docker.service

[Service]
Type=oneshot
ExecStart=/usr/local/bin/ib-gateway-watchdog.sh
# Optional heartbeat URL (healthchecks.io etc.):
# Environment=GW_PING_URL=https://hc-ping.com/your-uuid
EOF

cat > /etc/systemd/system/ib-gateway-watchdog.timer <<'EOF'
[Unit]
Description=Run IB Gateway watchdog every 5 minutes

[Timer]
OnBootSec=3min
OnUnitActiveSec=5min

[Install]
WantedBy=timers.target
EOF

# Daily pre-session gateway restart (fresh login + fresh data connections).
# Two failures seen 2026-11-23: (1) after IB's ~05:00 UTC reset the gateway
# stayed API-alive but every historical-data request timed out for the whole
# NY session, which the handshake probe above cannot see; (2) the gateway's
# own 23:59 nightly auto-restart got stuck on an "Unrecognized Username or
# Password" dialog. A full container restart before the NY open clears both.
cat > /etc/systemd/system/ib-gateway-daily-restart.service <<'EOF'
[Unit]
Description=IB Gateway daily pre-session restart (fresh login)
After=docker.service

[Service]
Type=oneshot
ExecStart=/usr/bin/docker compose --project-directory /opt/ms-orb-ibkr/deploy restart
EOF

cat > /etc/systemd/system/ib-gateway-daily-restart.timer <<'EOF'
[Unit]
Description=Restart IB Gateway at 08:30 New York, Mon-Fri

[Timer]
OnCalendar=Mon..Fri 08:30 America/New_York

[Install]
WantedBy=timers.target
EOF

systemctl daemon-reload
systemctl enable --now ib-gateway-watchdog.timer
systemctl enable --now ib-gateway-daily-restart.timer

echo "Watchdog installed. Check: systemctl list-timers ib-gateway-watchdog.timer"
echo "Log: tail -f /var/log/ib-gateway-watchdog.log"
