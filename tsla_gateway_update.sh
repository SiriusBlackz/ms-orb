#!/usr/bin/env bash
# Update the IB Gateway docker image on the droplet (IB desupports the old
# gateway version on 2026-12-15). Run on the Mac in a normal terminal:
#
#   bash tsla_gateway_update.sh            read-only: show the running version
#   bash tsla_gateway_update.sh go         pull the newer image and switch to it (~4 min)
#   bash tsla_gateway_update.sh rollback   go back to the image saved by the last "go"
#
# "go" and "rollback" stop the bot, recreate the gateway container, wait for
# the login, probe the API, then start the bot again. They refuse to run on a
# weekday between 08:00 and 16:05 New York or while the bot holds a trade.
# They place no orders and do not touch ibkr_trades.db, .env or tws_settings.
MODE="${1:-check}"
case "$MODE" in check|go|rollback) ;; *) echo "usage: bash $0 [go|rollback]"; exit 1 ;; esac

ssh root@146.190.76.14 "MODE=$MODE bash -s" <<'EOF'
export LC_ALL=C
LOG=/var/log/ms-orb-ibkr.log
IMG=ghcr.io/gnzsnz/ib-gateway:stable
KEEP=ib-gateway-rollback:previous
cd /opt/ms-orb-ibkr/deploy || exit 1

show_version() {
  C=$(docker compose ps -q ib-gateway < /dev/null)
  echo "container: $(docker inspect --format '{{.Name}} | started {{.State.StartedAt}}' "$C" < /dev/null)"
  echo "image id:  $(docker inspect --format '{{.Image}}' "$C" < /dev/null | cut -c8-19)"
  echo "image built: $(docker image inspect --format '{{.Created}}' "$IMG" < /dev/null)"
  echo "image version label: $(docker image inspect --format '{{index .Config.Labels "org.opencontainers.image.version"}}' "$IMG" < /dev/null)"
  echo "--- version settings inside the container ---"
  docker compose exec -T ib-gateway env < /dev/null | grep -iE "VERSION|TRADING_MODE|READ_ONLY_API" | sort
}

echo "=== time ==="
date -u; TZ=America/New_York date
echo "=== gateway now ==="
show_version
echo "=== bot ==="
echo "service: $(systemctl is-active ms-orb-ibkr)"
grep "State:" "$LOG" | tail -1 | cut -c1-200

if [ "$MODE" = check ]; then
  echo "=== saved rollback image (if any) ==="
  docker image ls "$KEEP" < /dev/null
  echo "(read-only check, nothing changed)"
  exit 0
fi

# ---- safety: not during the NY session, not while in a trade ----
DOW=$(TZ=America/New_York date +%u); HM=$(TZ=America/New_York date +%H%M)
if [ "$DOW" -le 5 ] && [ "$HM" -ge 0800 ] && [ "$HM" -le 1605 ]; then
  echo "REFUSED: weekday 08:00-16:05 New York. Run it after the session."; exit 1
fi
if grep "State:" "$LOG" | tail -1 | grep -qE "IN_TRADE|PENDING_ORDER"; then
  echo "REFUSED: the bot is in a trade or has an order pending."; exit 1
fi

OLD=$(docker image inspect --format '{{.Id}}' "$IMG" < /dev/null)
if [ "$MODE" = go ]; then
  echo "=== pulling $IMG ==="
  docker compose pull < /dev/null 2>&1 | tail -3
  NEW=$(docker image inspect --format '{{.Id}}' "$IMG" < /dev/null)
  if [ "$OLD" = "$NEW" ]; then
    echo "Already on the newest 'stable' image. Nothing changed."; exit 0
  fi
  docker tag "$OLD" "$KEEP" < /dev/null
  echo "old image kept as $KEEP"
else
  if ! docker image inspect "$KEEP" > /dev/null 2>&1 < /dev/null; then
    echo "No saved rollback image. Nothing changed."; exit 1
  fi
  echo "=== pointing $IMG back at the saved image ==="
  docker tag "$KEEP" "$IMG" < /dev/null
fi

echo "=== stopping bot and watchdog timer ==="
systemctl stop ms-orb-ibkr
systemctl stop ib-gateway-watchdog.timer
rm -f /var/run/ib-gateway-watchdog.fails

echo "=== recreating gateway container, waiting 120s for login ==="
docker compose up -d < /dev/null 2>&1 | tail -3
sleep 120
echo "--- gateway login lines (want 'Login has completed') ---"
docker compose logs --no-color --since 3m < /dev/null 2>&1 \
  | grep -iE "Login has completed|Unrecognized|Re-login|second factor|2FA|Read-Only|read-only|Existing session|locked|expired|desupport|no longer supported|upgrade" \
  | cut -c1-220 | tail -12

echo "=== gateway after ==="
show_version

echo "=== watchdog probe (real API handshake) ==="
/usr/local/bin/ib-gateway-watchdog.sh < /dev/null; echo "probe exit code: $?"
tail -3 /var/log/ib-gateway-watchdog.log | cut -c1-200
echo "(no new PROBE FAILED line with the current time = the API answered)"
systemctl start ib-gateway-watchdog.timer

echo "=== starting bot, waiting 45s ==="
systemctl start ms-orb-ibkr
sleep 45
echo "service: $(systemctl is-active ms-orb-ibkr)"
echo "--- bot log since this start ---"
awk '/MS-ORB IBKR Trading Bot Starting/{buf=""} {buf=buf $0 "\n"} END{printf "%s", buf}' "$LOG" \
  | cut -c1-230 | tail -30
echo "--- errors in that start (want none, especially no 'Read-Only' / Error 321) ---"
awk '/MS-ORB IBKR Trading Bot Starting/{buf=""} {buf=buf $0 "\n"} END{printf "%s", buf}' "$LOG" \
  | grep -E "ERROR|WARNING" | cut -c1-230 | tail -10
date -u
EOF
