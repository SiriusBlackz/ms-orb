#!/usr/bin/env bash
# One run for the open droplet steps of 2026-12-13. Run from a normal Mac terminal.
#
#   bash orb_run.sh            deploy ctrader_bot to ms-orb-ctrader-orb, set the size cap
#                              to 2x balance, then pull the status files (steps 1 + 2)
#   bash orb_run.sh results    read-only: only pull the status files (step 3, before the
#                              FTMO trial ends ~2026-12-24)
#   CAP=1.5 bash orb_run.sh    same as the first form with another cap
#
# Asks for the droplet password once (the connection is shared by every step; if the
# sharing fails you are simply asked again per step).
# Output files, in this folder: orb_deploy.txt, ctrader_orb_trades.txt,
# ctrader_orb_check.txt, ibkr_status.txt
set -uo pipefail
cd "$(dirname "$0")"
SERVER=146.190.76.14
MODE="${1:-all}"
CAP="${CAP:-2}"
case "$MODE" in all|results) ;; *) echo "Usage: bash orb_run.sh [results]"; exit 1;; esac

# The deploy restarts the bot: never during the NY session (Mon-Fri 09:25-16:00 New York).
if [ "$MODE" = all ]; then
  DOW=$(TZ=America/New_York date +%u); HM=$(TZ=America/New_York date +%H%M)
  if [ "$DOW" -le 5 ] && [ "$((10#$HM))" -ge 925 ] && [ "$((10#$HM))" -lt 1600 ]; then
    echo "REFUSED: NY session is open ($(TZ=America/New_York date '+%a %H:%M') New York)."
    echo "Run after 16:00 New York, or 'bash orb_run.sh results' for the read-only part."
    exit 1
  fi
fi

# One password: every ssh/rsync below goes through a shared connection.
SHIM=$(mktemp -d); SOCK="$HOME/.ssh/orb-run-%C"; mkdir -p "$HOME/.ssh"
cat > "$SHIM/ssh" <<EOF
#!/bin/sh
exec /usr/bin/ssh -o ControlMaster=auto -o ControlPath=$SOCK -o ControlPersist=300 "\$@"
EOF
chmod +x "$SHIM/ssh"; export PATH="$SHIM:$PATH"
trap '/usr/bin/ssh -o ControlPath=$SOCK -O exit root@$SERVER 2>/dev/null; rm -rf "$SHIM"' EXIT
echo ">>> Connecting to the droplet (password)..."
ssh "root@$SERVER" true || { echo "Could not connect."; exit 1; }

if [ "$MODE" = all ]; then
  echo ">>> 1/5 Deploying ctrader_bot to ms-orb-ctrader-orb"
  INSTANCE=orb SERVER=$SERVER bash ctrader_bot/deploy/deploy.sh 2>&1 | tee orb_deploy.txt
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "DEPLOY FAILED - stopping. See orb_deploy.txt"; exit 1; fi
  echo ">>> 2/5 Setting the size cap to ${CAP}x balance"
  bash ctrader_bot/deploy/orb_set_cap.sh "$CAP" 2>&1 | tee -a orb_deploy.txt
fi
echo ">>> 3/5 cTrader TSLA + SpaceX trades since 2026-12-10"
bash ctrader_trades.sh orb 2026-12-10 > ctrader_orb_trades.txt 2>&1
echo ">>> 4/5 cTrader TSLA + SpaceX bot status"
bash ctrader_check.sh orb > ctrader_orb_check.txt 2>&1
echo ">>> 5/5 IBKR bot status"
bash tsla_status.sh > ibkr_status.txt 2>&1

echo
echo "Done. Files written:"
ls -l orb_deploy.txt ctrader_orb_trades.txt ctrader_orb_check.txt ibkr_status.txt 2>/dev/null
echo "Tell Claude: 'the files are there'."
