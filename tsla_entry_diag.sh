#!/usr/bin/env bash
# Read-only: what happened around a failed/partial IBKR entry, plus the fills of a
# given earlier day. Reads /var/log/ms-orb-ibkr.log only; changes nothing.
# Usage: bash tsla_entry_diag.sh [entry-minute "YYYY-MM-DD HH:MM" UTC] [fills day YYYY-MM-DD]
#   defaults: the 2026-12-02 15:15 TSLA entry, and the fills of 2026-12-01
WHEN="${1:-2026-12-02 15:15}"
FILLDAY="${2:-2026-12-01}"
# ssh re-splits arguments on spaces, so the day and the time travel separately
ssh root@146.190.76.14 'bash -s' -- "${WHEN%% *}" "${WHEN##* }" "$FILLDAY" <<'EOF'
export LC_ALL=C
DAY="$1"; HM="$2"; FILLDAY="$3"
LOG=/var/log/ms-orb-ibkr.log
H="${HM%%:*}"; M="${HM##*:}"
M2=$(printf '%02d' $((10#$M + 1)))

echo "=== Every log line $DAY $H:$M and $H:$M2 UTC (cut to 420 chars) ==="
grep -E "^$DAY $H:($M|$M2):" "$LOG" | grep -v "CANDLE LAG" | cut -c1-420

echo "=== Later that day: orders, executions, position changes for TSLA after $H:$M2 (last 25) ==="
grep -E "^$DAY " "$LOG" | awk -v t="$H:$M2:59" 'substr($0,12,8) > t' \
  | grep -E "execDetails|orderStatus|openOrder|UNEXPLAINED|flatten|Flatten|partially|Close order|position: Position|unblocked" \
  | grep -v "State:" | cut -c1-300 | tail -25

echo "=== Startup check (latest): instruments, rules, contracts ==="
grep -E "Instruments:|rules \||Contract|DISABLED|SIZE CAPPED" "$LOG" | tail -8 | cut -c1-260

echo "=== SPCX on $DAY: non-status lines (last 15) ==="
grep -E "^$DAY " "$LOG" | grep "SPCX" | grep -v "State:" | grep -v "initialized for" | grep -v "CANDLE LAG" | cut -c1-260 | tail -15

echo "=== Executions on $FILLDAY, one per execution id ==="
grep -E "^$FILLDAY " "$LOG" | grep "execDetails" \
  | sed -nE "s/^([0-9-]+ [0-9:]+).*execId='([^']+)'.*side='([A-Z]+)'.*shares=([0-9.]+), price=([0-9.]+).*/\2 \3 \4 \5 \1/p" \
  | sort -u -k1,1 > /tmp/.fills.$$
awk '{s[$2]+=$3; v[$2]+=$3*$4; n[$2]++} END{for(k in s)printf "%s: %d shares in %d fills, average %.4f, value $%.2f\n", k, s[k], n[k], v[k]/s[k], v[k]}' /tmp/.fills.$$
echo "--- first and last fill time per side ---"
awk '{k=$2; t=$6; if(!(k in a)||t<a[k])a[k]=t; if(!(k in b)||t>b[k])b[k]=t} END{for(k in a)print k, a[k], "->", b[k]}' /tmp/.fills.$$
rm -f /tmp/.fills.$$
echo "=== Commission and realized PnL reported by IB on $FILLDAY ==="
grep -E "^$FILLDAY " "$LOG" | grep "commissionReport: CommissionReport" \
  | sed -E "s/.*execId='([^']+)', commission=([0-9.e+-]+).*realizedPNL=([0-9.e+-]+).*/\1 \2 \3/" \
  | sort -u -k1,1 \
  | awk '{n++; c+=$2; if($3<1e300)p+=$3} END{printf "executions: %d\ncommission total: $%.2f\nrealized PnL (IB, after commission): $%.2f\n", n, c, p}'
EOF
