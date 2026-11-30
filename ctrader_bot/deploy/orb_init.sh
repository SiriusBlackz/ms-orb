#!/usr/bin/env bash
# One-time setup of the SECOND cTrader bot instance on the droplet:
#   ms-orb-ctrader-orb  ->  /opt/ms-orb-ctrader-orb   (log /var/log/ms-orb-ctrader-orb.log)
# Original M5 MS-ORB rules (breakout-candle stop, RR 5, 1 trade per session, no
# HTF filter) on TSLA + SpaceX, NY session, on its OWN demo account.
#
# Run on the Mac in a normal terminal:   bash ctrader_bot/deploy/orb_init.sh
# One password prompt. It does NOT start the bot: it ends by listing the
# broker's matching symbol names, which you then pass to orb_start.sh.
# It never touches the existing ms-orb-ctrader (FTMO trial) instance, other
# than reading the Open API client ID/secret from its .env.
set -euo pipefail

SERVER="${SERVER:-146.190.76.14}"
APP_DIR="/opt/ms-orb-ctrader-orb"
SERVICE_NAME="ms-orb-ctrader-orb"
LOG_FILE="/var/log/ms-orb-ctrader-orb.log"
BOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

echo "New demo account for the TSLA + SpaceX bot."
echo "Get the tokens first with:  cd ctrader_bot && python3 get_token.py"
echo "(log in with the cTrader ID that owns the NEW demo account)"
echo
read -r -p "ctidTraderAccountId of the new demo account: " ACCOUNT
read -r -p "Server: 'demo' for a broker demo, 'live' for an FTMO/prop trial [demo]: " ENVIRONMENT
ENVIRONMENT="${ENVIRONMENT:-demo}"
read -r -p "Risk per trade [0.01]: " RISK; RISK="${RISK:-0.01}"
read -r -s -p "Access token (hidden): " ACCESS; echo
read -r -s -p "Refresh token (hidden): " REFRESH; echo

ASSIGN=""
add() {
    local k="$1" v
    v="$(printf '%s' "$2" | tr -d '[:space:]')"
    if [ -z "$v" ]; then echo "No value for $k — nothing changed."; exit 1; fi
    if ! [[ "$v" =~ ^[A-Za-z0-9_.-]+$ ]]; then
        echo "$k contains unexpected characters — nothing changed."; exit 1
    fi
    ASSIGN+="$(printf 'V_%s=%q' "$k" "$v")"$'\n'
}
add ACCOUNT "$ACCOUNT"
add ENVIRONMENT "$ENVIRONMENT"
add RISK "$RISK"
add ACCESS "$ACCESS"
add REFRESH "$REFRESH"
case "$ENVIRONMENT" in demo|live) ;; *) echo "Server must be demo or live — nothing changed."; exit 1;; esac

echo
echo "Will create $SERVICE_NAME on $SERVER:"
echo "  account $ACCOUNT ($ENVIRONMENT server), risk $RISK, tokens hidden"
echo "  rules: NY session, breakout-candle stop, RR 5, 1 trade per session, no HTF filter"
echo "  SpaceX is set long-only (FTMO blocks SPCX shorts during the IPO lock-up);"
echo "  remove LONG_ONLY_INSTRUMENTS from $APP_DIR/.env once shorts are allowed."
read -r -p "Go ahead? [y/N] " ok
[ "$ok" = "y" ] || [ "$ok" = "Y" ] || { echo "Cancelled; nothing changed."; exit 0; }

# Swapping trials: the old XAU/NAS bot shares this cTrader login, so it must not
# keep running (two bots on one login invalidate each other's tokens).
echo
read -r -p "Stop and disable the XAU/NAS bot (ms-orb-ctrader)? Say y when swapping FTMO trials. [y/N] " stop_old
STOP_OLD=no
if [ "$stop_old" = "y" ] || [ "$stop_old" = "Y" ]; then STOP_OLD=yes; fi

# one ssh connection (one password) shared by every step below
CM_DIR="$(mktemp -d)"
SSH_OPTS=(-o ControlMaster=auto -o "ControlPath=$CM_DIR/cm" -o ControlPersist=120)
cleanup() { ssh "${SSH_OPTS[@]}" -O exit "root@$SERVER" 2>/dev/null || true; rm -rf "$CM_DIR"; }
trap cleanup EXIT

echo "[1/4] Creating instance directory, venv, .env and service..."
ssh "${SSH_OPTS[@]}" "root@$SERVER" 'bash -s' <<EOF
set -euo pipefail
$ASSIGN
APP_DIR=$APP_DIR
SRC_ENV=/opt/ms-orb-ctrader/.env
if [ "$STOP_OLD" = yes ]; then
  systemctl disable --now ms-orb-ctrader 2>&1 | tail -1 || true
  echo "ms-orb-ctrader: \$(systemctl is-active ms-orb-ctrader || true), \$(systemctl is-enabled ms-orb-ctrader 2>/dev/null || true)"
fi
mkdir -p "\$APP_DIR"
touch $LOG_FILE
chown msorbbot:msorbbot "\$APP_DIR" $LOG_FILE
[ -x "\$APP_DIR/venv/bin/python3" ] || sudo -u msorbbot python3 -m venv "\$APP_DIR/venv" < /dev/null
systemctl stop $SERVICE_NAME 2>/dev/null || true
cd "\$APP_DIR"
if [ -f .env ]; then cp -p .env ".env.bak.\$(date +%Y%m%d-%H%M%S)"; echo "Backed up the existing .env"; fi
rm -f ctrader_tokens.json
{
  grep -E '^CTRADER_CLIENT_(ID|SECRET)=' "\$SRC_ENV" || true
  cat <<ENVEOF
CTRADER_ACCESS_TOKEN=\$V_ACCESS
CTRADER_REFRESH_TOKEN=\$V_REFRESH
CTRADER_ACCOUNT_ID=\$V_ACCOUNT
CTRADER_ENVIRONMENT=\$V_ENVIRONMENT
INSTRUMENTS=TSLA,SPCX
SYMBOL_MAP=TSLA=TSLA,SPCX=SPCX
ENABLED_SESSIONS=NY
STOP_MODE=candle
HTF_ALIGN=false
FIRST_BREAKOUT_ONLY=false
RR_TARGET=5.0
MAX_TRADES_PER_SESSION=1
RISK_PER_TRADE=\$V_RISK
LONG_ONLY_INSTRUMENTS=SPCX
ENVEOF
} > .env
[ "\$(grep -c '^CTRADER_CLIENT_' .env)" = 2 ] || { echo "Could not read the client ID/secret from \$SRC_ENV"; exit 1; }
chmod 600 .env
chown msorbbot:msorbbot .env
echo "Wrote .env. Non-secret settings:"
grep -vE 'TOKEN|SECRET|CLIENT_ID' .env
EOF

echo "[2/4] Syncing code..."
rsync -az --delete -e "ssh ${SSH_OPTS[*]}" \
    --exclude '.env' --exclude '.env.bak.*' --exclude 'venv/' --exclude '__pycache__' \
    --exclude '*.pyc' --exclude '.pytest_cache' --exclude 'deploy/' --exclude '*.db' \
    --exclude 'ctrader_tokens.json' --exclude 'logs/' --exclude '.git' --exclude '.DS_Store' \
    "$BOT_DIR/" "root@$SERVER:$APP_DIR/"
scp -q -o "ControlPath=$CM_DIR/cm" "$BOT_DIR/deploy/$SERVICE_NAME.service" \
    "root@$SERVER:/etc/systemd/system/$SERVICE_NAME.service"

echo "[3/4] Installing Python packages and the service (not started)..."
ssh "${SSH_OPTS[@]}" "root@$SERVER" "chown -R msorbbot:msorbbot $APP_DIR \
  && sudo -u msorbbot $APP_DIR/venv/bin/pip install -q -r $APP_DIR/requirements.txt 2>&1 | grep -v 'pip' ; \
  systemctl daemon-reload && systemctl enable -q $SERVICE_NAME && echo 'service installed and enabled'"

echo "[4/4] Connecting to the new account and listing matching symbols..."
ssh "${SSH_OPTS[@]}" "root@$SERVER" \
  "cd $APP_DIR && sudo -u msorbbot venv/bin/python3 list_symbols.py TSLA TESLA SPACE SPCX < /dev/null" || true

cat <<'EOF'

Next: pick the exact names from the 'name' column above and start the bot:
    bash ctrader_bot/deploy/orb_start.sh TSLA=<name> SPCX=<name>
If SpaceX is not listed, start with TSLA only:
    bash ctrader_bot/deploy/orb_start.sh TSLA=<name>
EOF
