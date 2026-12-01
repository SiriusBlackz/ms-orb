#!/usr/bin/env bash
# Read-only: add up today's TSLA fills as IB reported them at the bot's latest
# start (commission reports + executions) and compare with ibkr_trades.db.
# Usage: bash tsla_fills_check.sh     (normal terminal, one password prompt)
ssh root@146.190.76.14 'bash -s' <<'EOF'
export LC_ALL=C
LOG=/var/log/ms-orb-ibkr.log
T=$(mktemp); trap 'rm -f "$T"' EXIT
awk '/MS-ORB IBKR Trading Bot Starting/{buf=""} {buf=buf $0 "\n"} END{printf "%s", buf}' "$LOG" > "$T"

echo "=== commission reports at latest start (one per execution id) ==="
grep "commissionReport: CommissionReport" "$T" \
  | sed -E "s/.*execId='([^']+)', commission=([0-9.e+-]+).*realizedPNL=([0-9.e+-]+).*/\1 \2 \3/" \
  | sort -u -k1,1 \
  | awk '{n++; c+=$2; if($3<1e300){p+=$3; if($3!=0)k++}}
         END{printf "executions: %d (closing: %d)\ncommission total: $%.2f\nrealized PnL (IB, after commission): $%.2f\n", n, k, c, p}'

echo "=== executions at latest start: shares and average price per side ==="
grep -E "execDetails" "$T" \
  | sed -nE "s/.*execId='([^']+)'.*side='([A-Z]+)'.*shares=([0-9.]+), price=([0-9.]+).*/\1 \2 \3 \4/p" \
  | sort -u -k1,1 \
  | awk '{s[$2]+=$3; v[$2]+=$3*$4} END{for(k in s)printf "%s: %d shares, average %.4f\n", k, s[k], v[k]/s[k]}'
echo "(no lines above = the log does not record execution prices)"

echo "=== bot record ==="
python3 - <<'PY'
import sqlite3
con = sqlite3.connect("file:/opt/ms-orb-ibkr/ibkr_trades.db?mode=ro", uri=True)
r = con.execute("SELECT entry_price, exit_price, units, pnl, rr_achieved FROM trades ORDER BY entry_time DESC LIMIT 1").fetchone()
print("entry %.4f  exit %.4f  units %d  pnl $%.2f  rr %.3f" % r)
PY
echo "=== NAV lines today ==="
grep "NAV:" "$LOG" | tail -6 | cut -c1-160
EOF
