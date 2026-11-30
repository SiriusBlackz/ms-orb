#!/usr/bin/env bash
# Set the broker symbol names for the ms-orb-ctrader-orb instance and (re)start it.
# Run on the Mac in a normal terminal, after orb_init.sh:
#     bash ctrader_bot/deploy/orb_start.sh TSLA=<broker name> SPCX=<broker name>
# The instruments traded are exactly the ones named here (TSLA only is fine).
# One password prompt. Touches only /opt/ms-orb-ctrader-orb.
set -euo pipefail

SERVER="${SERVER:-146.190.76.14}"
[ "$#" -ge 1 ] || { echo "Usage: bash $0 TSLA=<broker name> [SPCX=<broker name>]"; exit 1; }

MAP=""; INSTR=""
for pair in "$@"; do
    if ! [[ "$pair" =~ ^[A-Z0-9_]+=[A-Za-z0-9_.#-]+$ ]]; then
        echo "Bad argument '$pair' — expected KEY=BrokerName with no spaces (dots are fine)."; exit 1
    fi
    MAP+="${MAP:+,}$pair"; INSTR+="${INSTR:+,}${pair%%=*}"
done

echo "Instruments: $INSTR"
echo "Symbol map:  $MAP"
read -r -p "Apply and start ms-orb-ctrader-orb on $SERVER? [y/N] " ok
[ "$ok" = "y" ] || [ "$ok" = "Y" ] || { echo "Cancelled; nothing changed."; exit 0; }

ssh "root@$SERVER" 'bash -s' <<EOF
set -euo pipefail
cd /opt/ms-orb-ctrader-orb
systemctl stop ms-orb-ctrader-orb 2>/dev/null || true
sed -i -e 's|^INSTRUMENTS=.*|INSTRUMENTS=$INSTR|' -e 's|^SYMBOL_MAP=.*|SYMBOL_MAP=$MAP|' .env
echo "Settings now:"
grep -vE 'TOKEN|SECRET|CLIENT_ID' .env
START_LINE=\$(( \$(wc -l < /var/log/ms-orb-ctrader-orb.log) + 1 ))
systemctl start ms-orb-ctrader-orb
echo "Started; waiting 30s for the bot to connect..."
sleep 30
echo "service: \$(systemctl is-active ms-orb-ctrader-orb || true)"
echo "--- log since start ---"
tail -n +"\$START_LINE" /var/log/ms-orb-ctrader-orb.log | cut -c1-240 | tail -45
EOF
