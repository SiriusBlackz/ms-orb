# MS-ORB Trading Bot

Live trading bots implementing the **Multi-Session Opening Range Breakout** (MS-ORB)
strategy across OANDA (FX/commodities/indices), IBKR (US equities) and cTrader (FTMO prop-firm trial).

## Repo layout

- `oanda_bot/` — OANDA bot, multi-instrument (`XAU_USD`, `NAS100_USD`), Tokyo + NY sessions (London disabled 2026-07-21). **Deployed** as `ms-orb-oanda`.
- `oanda_bot_filtered/` — variant with extra filters. **Deployed** as `ms-orb-filtered` (at `/opt/ms-orb-oanda-filtered/`).
- `oanda_bot_orderflow/` — **CVD+ramp order flow variant**. Filters breakouts by range-period CVD alignment + pre-breakout volume ramp. **Not deployed** (local + git only).
- `oanda_bot_configa/` — OANDA **Config-A** forward-test variant (first breakout only, HTF EMA100-aligned, 1.5×ATR14 stop, 3:1). Deployed 2026-07-05 as `ms-orb-configa`; droplet status not re-verified since.
- `ctrader_bot/` — cTrader (FTMO) bot, Config A on `XAU_USD` + `NAS100_USD`, **Tokyo only**. **Deployed** as `ms-orb-ctrader`; FTMO trial #2 (10k, 1% risk) ran 2026-11-17 → 2026-12-01 and **has expired** (FTMO free trials last 14 days). Result from `bash ctrader_trades.sh` (2026-12-10): 16 strategy trades, 6 wins / 10 losses, **+7.7R, +$660 gross** (XAU 9 trades +3.74R, NAS 7 trades +3.99R), longest losing run 7, deepest closed-trade drawdown ~6% peak-to-trough (−2.7% vs start). A 17th row (NAS 2026-12-01 23:35, −$4, closed 23s after fill) is the account expiring, not a stop. Recorded `pnl` is gross: balance was +$249 on 2026-11-30 against +$350 recorded (~$100 costs over 15 trades). Final FTMO balance not confirmed. After expiry the service kept running with every order `ORDER FAILED` (empty reason) and re-signalling each bar; `ms-orb-ctrader` was **stopped and disabled 2026-12-10**; its `trades.db` and log remain in `/opt/ms-orb-ctrader/`. Do not run a local copy while the droplet one runs (token rotation conflict).
  - The same code also runs as a **second instance, `ms-orb-ctrader-orb`** (built 2026-11-30, **deployed and started 2026-12-10 15:44 UTC** on FTMO trial #3, account 49892550, $100k, 1% risk, `live` server; symbols `TSLA` / `SPCX`, 1-share minimum and step; trial ends ~2026-12-24): TSLA + SpaceX (`SPCX`), NY session, **original M5 rules** (breakout-candle stop, RR 5, 1 trade per session, no HTF filter), SpaceX long-only. Everything is set in that instance's `.env` (`INSTRUMENTS`, `SYMBOL_MAP`, `ENABLED_SESSIONS=NY`, `STOP_MODE=candle`, `HTF_ALIGN=false`, `FIRST_BREAKOUT_ONLY=false`, `RR_TARGET=5.0`, `LONG_ONLY_INSTRUMENTS=SPCX`). It replaced the XAU/NAS instance (FTMO allows one free trial at a time, and two instances on one cTrader login would invalidate each other's tokens). Tests: `test_session_manager.py`, `test_ctrader_client.py`.
- `ibkr_bot/` — IBKR bot, NY session only, one trader per symbol in `INSTRUMENTS` (default `TSLA,SPCX`). **TSLA: Config A** (RR 3, ATR stop — not the candle-stop/RR 5 rules below). **SPCX (SpaceX): original rules**, both directions (candle stop, RR 5, 1 trade/session, no HTF filter; fixed in `config.py` `INSTRUMENT_RULES`, not env-driven) — deployed 2026-12-01 (IB resolved `SPCX` to conId 890493863; first session 2026-12-02), not backtested. Position size is capped at `MAX_POSITION_NOTIONAL_MULT` (default 2×) account value; a symbol IB cannot resolve is logged `DISABLED` and skipped. **Deployed** as `ms-orb-ibkr`; rewritten 2026-11-17 (fill-based order handling, exit detection from fills, startup reconciliation, stale-data guard) and redeployed 2026-11-22 on a fresh IBKR paper account. Tests: `test_order_flow.py`, `test_session_manager.py`.
- `research/` — one-off research scripts and dated result folders (walk-forward, seasonality, forensics, FTMO Monte Carlo). See `research/README.md`.
- `ms_orb_filter.pine` — TradingView Pine indicator (volume/ADX filter) used for manual chart overlay. Not consumed by the bots.

### Backtests (all in `oanda_bot/`)

- `backtest.py` + `backtest_filters.py` — **authoritative** strategy backtest. Live bots must stay synchronized with this.
- `backtest_orderflow.py` — Order flow metrics backtest (CVD, body ratio, volume skew, ramp, absorption, divergence). Source of the CVD+ramp filter.
- `backtest_fakeout.py` — Strategy 1: Fade failed breakouts (40% win rate but not profitable)
- `backtest_pullback.py` — Strategy 2: Breakout pullback entries (failed — tight stops)
- `backtest_momentum.py` — Strategy 3: Session momentum bias (failed — tight stops)
- `backtest_h1_orb.py` — H1 multi-timeframe ORB (failed — doesn't suit session structure)
- `backtest_crypto_orb.py` — Crypto ORB on BTC/ETH/SOL via Binance data (BTC profitable at +94R)
- `backtest_research.py` — **WR-vs-RR research harness.** Mines every breakout into a no-look-ahead feature vector + outcome under multiple stop widths/exits; stop-width × OOS greedy-filter frontier, no-target trailing runner, cross-sectional selection, walk-forward. Writes `cache/research_signals.csv`.
- `ml_classifier.py` — sklearn gradient-boosting trade-selection model on `research_signals.csv` (walk-forward CV, leakage-free, per-instrument costs). Verdict: features have weak signal (AUC ~0.55), no hidden alpha. Requires `scikit-learn`.

## Architecture (shared across all bots)

| File | Responsibility |
|---|---|
| `config.py` | Session times (NY-local), instrument config, env-driven trading params |
| `{oanda,ibkr}_client.py` | Broker API wrapper — `Candle`, `Price`, `Position`, `OrderResult` dataclasses |
| `strategy.py` | `RangeRecorder`, `BreakoutDetector`, `BreakoutSignal` (broker-agnostic) |
| `session_manager.py` | State machine per (instrument × session) |
| `trade_logger.py` | SQLite logging (`trades.db`, identical schema across bots) |
| `main.py` | `TradingBot` orchestrator, polling loop |

### Session state machine (`session_manager.py`)

```
WAITING_FOR_SESSION
        │  range_start ≤ now < range_end
        ▼
RECORDING_RANGE
        │  now ≥ range_end → finalize range
        ▼
WATCHING_FOR_BREAKOUT
        │  5-min close breaks range → signal
        ▼
PENDING_ORDER (limit order live)
        │  fill confirmed
        ▼
IN_TRADE
        │  SL/TP/time exit
        ▼
SESSION_CLOSED
        │  next day's range_start → reset()
        └──────────────→ (loops back to RECORDING_RANGE)
```

On startup, `SessionManager.recover_session_state()` back-fills the opening range
from historical M5 candles if the bot was started *after* `range_end` but still
within `session_close`, so the session can still trade that day.

## Strategy rules (canonical — match the backtest)

These are the base rules run by `oanda_bot/` and `oanda_bot_filtered/`. The Config-A bots
(`ibkr_bot/`, `ctrader_bot/`, `oanda_bot_configa/`) share the range and trigger logic but use
first breakout only, HTF EMA100 alignment, a 1.5×ATR14 stop and `RR_TARGET=3.0` (their `config.py`).

- **Opening range**: first 30 minutes of each session (6 × M5 candles). Membership is decided by each **candle's own NY-local start time** in `[range_start, range_end)` via `SessionManager._candle_in_range_window()` — *never* by wall-clock, so the pre-range candle that completes exactly at `range_start` (e.g. 17:55–18:00 for Tokyo) cannot leak in.
- **Entry trigger**: a 5-minute candle *closes* above `range_high` (LONG) or below `range_low` (SHORT)
- **Entry price**: `candle.close` of the breakout candle. Placed as a **LIMIT** order (not market), so a shallow breakout sits just barely above the range edge.
- **Stop loss**: `candle.low` (LONG) / `candle.high` (SHORT) — **breakout-candle-based, not range-based**. Because the breakout candle's wick usually dips back into the range before closing out of it, **SL typically lands inside the range box**. This is by design and matches `backtest.py`.
- **Take profit**: `entry ± risk × RR_TARGET` (default `RR_TARGET=5.0`)
- **Risk**: 1% of account balance per trade (`RISK_PER_TRADE=0.01`)
- **Max trades per session**: 1 (`MAX_TRADES_PER_SESSION=1`, default since 2026-07-21 — the second entry was gross-flat but cost ~−86R/yr net of spread over 12mo; first-only = −45R vs −131R net, Tokyo+NY-only first-only = **+50.7R net, PF 1.06**)
- **Re-entry (disabled by default via the cap of 1, machinery retained)**: allowed ONLY after a stop-out (then same-direction re-break, or opposite-direction break), and only while under the trade cap. A **target or time exit closes the session** for that instrument — no re-entry. `handle_trade_exit()`/`_close_trade()` gate both the state transition and `reset_direction()` on `reason == "stop"` (matches `backtest.py`). Verified by `oanda_bot/test_session_manager.py`. Revert to two entries with env `MAX_TRADES_PER_SESSION=2`.
- **Sessions traded**: Tokyo + NY only. **London disabled 2026-07-21** (negative gross AND net over 12mo: −95R net even first-entry-only, driven by XAU London). Controlled by `ENABLED_SESSIONS` (config.py, env-overridable, default `TOKYO,NY`); filters `get_active_session()` only — `infer_session_from_time()` stays unfiltered so position adoption can still attribute a leftover London trade. Revert with env `ENABLED_SESSIONS=TOKYO,LONDON,NY`. `backtest.py` is unaffected (session choice via `--sessions`), but it DOES inherit the cap default — plain runs are now single-entry; use env `MAX_TRADES_PER_SESSION=2` to backtest the old two-entry rule.
- **Time-based auto-close**: 5 minutes before session end

### Session windows (NY-local, `config.py:41-64`)

| Session | Range | Entry window | Session close |
|---|---|---|---|
| Tokyo | 18:00–18:30 | 18:30–21:30 | 02:54 (next day) |
| London (**not traded** since 2026-07-21) | 03:00–03:30 | 03:30–06:30 | 08:25 |
| NY | 09:30–10:00 | 10:00–13:00 | 15:55 |

## OANDA vs IBKR differences

| | OANDA | IBKR |
|---|---|---|
| API | `oandapyV20` REST | `ib_insync` |
| Instruments | `XAU_USD`, `NAS100_USD` | `TSLA`, `SPCX` |
| Sessions | Tokyo, NY (London disabled) | NY only |
| Rules | Base: candle stop, RR 5 | TSLA Config A: 1.5×ATR stop, RR 3, HTF-aligned; SPCX original: candle stop, RR 5 |
| Order type | LIMIT + attached SL/TP | Bracket (MKT + SL stop + TP limit) |
| Sizing | Pip-based units | Share-based |
| Sleep pattern | `time.sleep()` | `ib.sleep()` (keeps event loop alive) |
| Ports (IBKR) | — | 7497 TWS paper / 7496 live / 4002 GW paper / 4001 GW live |

### IBKR bot behaviour (since the 2026-11-17 rewrite)

- An entry counts only when the parent order is **Filled** (waits `ENTRY_FILL_TIMEOUT`, default 30s); otherwise the whole bracket is cancelled and the session closes. (The old code treated a 2s-old `PendingSubmit` as failure while the order went on to fill untracked.)
- Exit price/reason come from the bracket children's fills, not price polling. A disconnect is never treated as flat.
- At startup it cancels stale orders, adopts a position whose bracket is working, and otherwise logs `TRADING BLOCKED` and sends no entries until the account is flat.
- Bars older than `DATA_MAX_LAG_SECONDS` (default 180) are ignored; every bar logs `CANDLE LAG`. The paper account needs **real-time US-stock data shared from the live account** — without it IB serves 15-minute-delayed bars (the cause of the unusable Jul–Nov 2026 forward test).
- Entry is MKT; `ENTRY SLIPPAGE` is logged in R. MKT vs LIMIT is an open decision pending slippage data.
- No holiday / early-close calendar (as far as known).
- **No range back-fill**: `ibkr_bot/session_manager.py` has no `recover_session_state()`. Started inside 09:30–10:00 NY it records a partial range; started after 10:00 it stays out for the day. Deploy outside the session.
- **Two symbols since 2026-12-01.** `main.py` has one `InstrumentTrader` per symbol in `INSTRUMENTS` (session state, entries, exit detection, time exit and startup reconciliation are all per symbol) on one shared connection and `ibkr_trades.db`. Rule sets come from `config.rules_for()`: env-driven Config A unless the symbol is in `INSTRUMENT_RULES` (SPCX → `ORIGINAL_RULES`). To add a symbol: add it to `INSTRUMENT_CONFIG`, optionally to `INSTRUMENT_RULES`, and to `INSTRUMENTS`.
- **Size cap**: a position is cut to `MAX_POSITION_NOTIONAL_MULT` × account value (default 2.0, `0` disables) and logged `SIZE CAPPED` — a tight candle stop at 1% risk can otherwise exceed buying power. Applies to TSLA too (its 2026-12-01 trade was 1.39×).
- **Unresolved symbol**: if IB does not qualify the contract the symbol is logged `DISABLED` at startup and skipped; the others trade.
- **Candle polling**: after a bar is processed, no candle request is sent until 5 minutes after that bar's close (the next bar cannot be complete sooner). Stale or delayed bars are still re-polled every loop.
- The time exit cancels the bracket's stop and target before sending the closing market order (`close_position()`), so no child order is left working.

## Deployment

Bots run on a **DigitalOcean droplet at `146.190.76.14`** (root login, Ubuntu 22.04), all OANDA
on **demo/practice** accounts, IBKR on a **paper** account, cTrader on an **FTMO free trial**. `trades.db` and `logs/bot.log` on the local machine
are stale — SSH into the droplet to see live state. Supervisor is **systemd**.

| Service (systemd) | Remote dir | Source dir |
|---|---|---|
| `ms-orb-oanda` | `/opt/ms-orb-oanda/` | `oanda_bot/` |
| `ms-orb-filtered` | `/opt/ms-orb-oanda-filtered/` | `oanda_bot_filtered/` |
| `ms-orb-configa` | `/opt/ms-orb-configa/` | `oanda_bot_configa/` |
| `ms-orb-ctrader` (stopped + disabled 2026-12-10) | `/opt/ms-orb-ctrader/` | `ctrader_bot/` |
| `ms-orb-ctrader-orb` | `/opt/ms-orb-ctrader-orb/` (running since 2026-12-10) | `ctrader_bot/` (second instance, own `.env`) |
| `ms-orb-ibkr` | `/opt/ms-orb-ibkr/` | `ibkr_bot/` |
| `ms-orb-oanda-orderflow` | — (not deployed) | `oanda_bot_orderflow/` |

State as of 2026-12-01: `ms-orb-oanda` and `ms-orb-filtered` running single-entry / Tokyo+NY
(deployed 2026-11-17); `ms-orb-ctrader` running FTMO trial #2 (fractional NAS sizing deployed 2026-11-30);
`ms-orb-ibkr` running TSLA + SPCX on paper account DUR381466 (SPCX code deployed 2026-12-01 22:39 UTC,
commit 0d0633d).

IBKR forward test so far: no data in the first week (no bars Mon 2026-11-23, gateway down 2026-11-24 → 11-30).
**First clean session 2026-12-01**: 08:30 NY gateway restart fired, 77 real-time bars, one TSLA trade —
LONG 3,293 @ 423.17 at 11:05 NY (range 421.07 / 413.13, SL 420.10, TP 432.25, slippage +0.01R), closed by the
15:55 time exit at 424.13, recorded +$3,171 / +0.31R. SPCX's first session is 2026-12-02.

**2026-12-02 (second session, first on gateway 10.50): TSLA entry broken, no trade recorded.** Gateway 10.50 answers
every new order with message 10349 ("Order TIF was set to DAY based on order preset"); ib_insync 0.9.86 treats any
unknown code on an order id as a rejection and marks the order `Cancelled` locally while it stays live at IB. The bot
saw the LONG 3,982 entry (10:15 NY, signal 422.21) as dead after 3s, cancelled the bracket mid-fill (235 shares bought
@ 422.89), sold the 75 it saw at that moment and left **160 TSLA shares, no stop**, so TSLA is `TRADING BLOCKED` until
the account is flat (`bash tsla_flatten.sh go`). SPCX ran its first session: real-time bars, range 138.78 / 135.24,
no breakout signal. Fix written 2026-12-02, **not deployed yet** (`ibkr_client.py`): 10349 is filtered before
ib_insync sees it (`BENIGN_ORDER_NOTICES`), every order carries `tif="DAY"`, a cancelled entry is flattened by
account position until flat, and a close counts as done when the account is flat. Until it is deployed every entry
AND every time exit on gateway 10.50 misbehaves the same way. Whether `tif="DAY"` alone stops 10349 is not yet seen live.

**2026-12-10 status (`tsla_status.sh` + `tsla_flatten.sh`): no trade since 2026-12-01, both symbols `TRADING BLOCKED`.**
The 10349 fix was still not deployed. On 2026-12-03 the SPCX SHORT entry (12:00 NY, signal 138.06) hit the same failure:
the bot cancelled the bracket and closed the session, but the account is left **short 10,349 SPCX with no stop**
(plus the 160 TSLA long, average cost 422.89, TSLA ~349 on 12-10). NAV $987,178. Signals skipped while blocked:
TSLA 12-03 LONG, 12-04 SHORT, 12-09 SHORT; SPCX 12-04 SHORT, 12-08 LONG, 12-09 LONG. Data was real-time every session
(154 bars/day). Also in the log: 34× "Trading TWS session is connected from a different IP address" (dates not checked).
**Flattened 2026-12-10 09:43 NY** (`tsla_flatten.sh go`): sold 160 TSLA @ 356.81 (about −$10,570 vs cost 422.89), bought
10,349 SPCX @ 139.7021 (about −$19,450 vs short average 137.82). Account flat. These ~−$30,000 are execution-failure
losses, not strategy trades, and are not in `ibkr_trades.db`. `systemctl stop ms-orb-ibkr` was sent just before
(confirmed `inactive`). **10349 fix deployed 2026-12-10 14:49 UTC (09:49 NY)**, mid range window: the IBKR bot has
no range back-fill, so the 2026-12-10 range is built only from the bars after ~09:45 NY and any trade that day is a
test of the order path, not a valid strategy sample. The fix has not yet been seen handling a live order.

Open on the IBKR bot (2026-12-02):
- **2026-12-01 trade record confirmed by fills**: 3,293 bought @ 423.1654 (36 fills), sold @ 424.1285 (62 fills),
  gross +$3,171.38, commission $61.72, IB realised +$3,109.66 (`bash tsla_entry_diag.sh`). The bot's `pnl` is gross of
  commission. Account value rose only +$2,389 over the day; the remaining ~$720 gap is not explained by the fills.
- **SPCX confirmed 2026-12-02** (`bash spcx_check.sh`): conId 890493863 is SPACE EXPLORATION TECHN-CL A, NASDAQ common
  stock, ISIN US84615Q1031; real-time quotes; shortable on the paper account (level 3, ~29M shares). No SPCX order
  has been sent yet.
- Gateway 10.50.1h came through the 08:30 NY restart on 2026-12-02 with real-time bars; whether 10.50 clears IB's
  2026-12-15 cutoff is not confirmed (only that 10.37 was the version being dropped).

**Logs.** `ms-orb-oanda` and `ms-orb-filtered` log to the **systemd journal** on the droplet
(`journalctl -u <svc>`; scanning 7 days is slow). `ms-orb-ibkr`, `ms-orb-ctrader` and `ms-orb-ctrader-orb` log to
`/var/log/<service>.log`.

**IB Gateway.** Runs as a docker container from `/opt/ms-orb-ibkr/deploy/` (`docker compose`,
image `ghcr.io/gnzsnz/ib-gateway`, IBC auto-login, paper mode). The login is in
`/opt/ms-orb-ibkr/deploy/.env` (`TWS_USERID`, `TWS_PASSWORD`); the bot code holds no account
number and trades whatever account the gateway is logged in to. To switch accounts: edit that
file, `docker compose up -d` (a plain `docker restart` keeps the old login), move
`ibkr_trades.db` aside, redeploy. A gateway watchdog (systemd timer) probes the API with
clientId 97 and restarts the container after two failed probes; it looks the container name up (`deploy-ib-gateway-1` under compose v2, `deploy_ib-gateway_1` under v1 — a hard-coded old name left the gateway dead 2026-11-24 → 11-30). A second timer, `ib-gateway-daily-restart.timer`, restarts the gateway at 08:30 New York Mon–Fri (fresh login and data connections before the range). Both are installed by `ibkr_bot/deploy/setup_watchdog.sh`. The gateway also restarts itself at 23:59 UTC (`AUTO_RESTART_TIME`); on 2026-11-23 that ended on an "Unrecognized Username or Password" dialog (cause unknown) with the API port closed. Never log in to the same paper username elsewhere while the bot runs. The gateway
image was updated 2026-12-01 from 10.37.1o to 10.50.1h (`bash tsla_gateway_update.sh go`; old image kept on the droplet as `ib-gateway-rollback:previous`), ahead of IB desupporting the old version on 2026-12-15.

**Deploy = rsync, NOT git pull.** Each bot has `deploy/deploy.sh` that rsyncs the
local dir to its `/opt` target and `systemctl restart`s its service (`.git`, `.env`,
`trades.db`, `logs/` are excluded). A GitHub push does **not** update the droplet.

```bash
# from local machine, per bot:
SERVER=146.190.76.14 bash oanda_bot/deploy/deploy.sh
INSTANCE=orb SERVER=146.190.76.14 bash ctrader_bot/deploy/deploy.sh   # code update for ms-orb-ctrader-orb only
ssh root@146.190.76.14 'journalctl -u ms-orb-oanda -f'   # tail logs
```

### Helper scripts (repo root, run on the Mac, password prompt per ssh call)

| Script | What it does |
|---|---|
| `droplet_check.sh` | Read-only health check: service states, OANDA 401 counts, warnings, latest status, plus a cTrader section |
| `tsla_check.sh`, `tsla_check2.sh`, `tsla_check3.sh` | Read-only TSLA bot audits from `/var/log/ms-orb-ibkr.log` |
| `tsla_data_check.sh` | Read-only probe: are TSLA quotes real-time or delayed on the paper account (works with the market closed) |
| `tsla_start.sh` | Sets the old `ibkr_trades.db` aside, deploys `ibkr_bot`, enables the service |
| `tsla_status.sh` | Read-only TSLA bot status since the 2026-11-22 redeploy: service, gateway container, candle lag per day, session events, errors, trades |
| `tsla_gateway_diag.sh` | Read-only gateway diagnosis: watchdog log, gateway (IBC) login lines, java process, bot data timeouts |
| `tsla_recover.sh` | Installs the watchdog + daily-restart timer, archives the bot log to `.gz`, restarts gateway and bot |
| `ctrader_check.sh` | Read-only cTrader bot status: service, settings, `minVol`/step, orders and fills, size-0 skips, errors. `bash ctrader_check.sh orb` checks the TSLA + SpaceX instance |
| `ctrader_trades.sh [orb] [since-date]` | Read-only: a cTrader instance's recorded trades since a date (default 2026-11-17), totals per instrument, `ORDER FAILED` count per day |
| `ctrader_bot/deploy/orb_init.sh` | One-time setup of `ms-orb-ctrader-orb`: prompts for the new account ID and tokens, writes its `.env`, syncs code, installs the service (not started), optionally stops `ms-orb-ctrader`, then lists the broker's TSLA/SpaceX symbol names |
| `ctrader_bot/deploy/orb_start.sh TSLA=<name> SPCX=<name>` | Sets the broker symbol names for that instance and starts it |
| `tsla_gateway_update.sh` | No argument: read-only, shows the running gateway image and version. `go`: pulls the newer `stable` image, recreates the container, restarts the bot (keeps the old image as `ib-gateway-rollback:previous`). `rollback`: returns to that image. Refuses during the NY session or while in a trade |
| `tsla_fills_check.sh` | Read-only: adds up the fills and commissions IB reported at the bot's latest start and shows them next to the bot's trade record |
| `tsla_entry_diag.sh ["YYYY-MM-DD HH:MM" UTC] [fills day]` | Read-only: every log line of an entry minute, later order/position lines, startup check, SPCX lines, and one day's fills totalled per side with IB's commission and realised P&L |
| `tsla_flatten.sh` | No argument: read-only, shows the TSLA position, working orders and quote. `go`: closes a leftover TSLA position through the gateway (clientId 96, bot keeps running); refuses unless it is exactly `SHARES` (default 160), while TSLA orders are working or the bot is in a trade. `SYMBOL=SPCX SHARES=<n>` does the same for another symbol, long or short |
| `spcx_check.sh [SYMBOL]` | Read-only: company name and details of the contract IB resolves for SPCX, quote, shortable shares/level on the paper account, last 5 daily bars |
| `tsla_readonly_fix.sh` | Restarts the gateway and the bot (clears a "Read-Only mode" Error 321 seen on an account's first login) |
| `ctrader_bot/deploy/orb_set_cap.sh [mult]` | Sets `MAX_POSITION_NOTIONAL_MULT` (default 2) in the TSLA + SpaceX instance's `.env` and restarts it; refuses in a trade, with a pending order, or if the deployed code has no cap |
| `ctrader_bot/deploy/push_trial_env.sh`, `set_risk.sh` | Switch FTMO trial account / set risk on the droplet |

When writing such scripts: inside an `ssh ... 'bash -s' <<EOF` block, give `docker` commands
`< /dev/null`, or they swallow the rest of the script.

> `oanda_bot_filtered/deploy/` targets the filtered deployment separately:
> `/opt/ms-orb-oanda-filtered`, service `ms-orb-filtered`, and log
> `/var/log/ms-orb-filtered.log`.

> Agents can't SSH to the droplet non-interactively (no agent key in root's
> `authorized_keys`); the droplet accepts password auth, so the user runs droplet
> commands themselves. Never attempt `ssh root@146.190.76.14` or `rsync` to it.

## Debugging tips

- **Check actual placed orders**: `sqlite3 oanda_bot/trades.db "SELECT session, instrument, entry_time, entry_price, stop_loss, take_profit, opening_range_high, opening_range_low FROM trades ORDER BY entry_time DESC LIMIT 10;"` on the droplet.
- **Verify RR_TARGET**: `(take_profit - entry_price) / (entry_price - stop_loss)` should equal `RR_TARGET` (default 5.0).
- **Verify entry above range**: for longs, `entry_price > opening_range_high`; for shorts, `entry_price < opening_range_low`. Because entries are shallow (often only 1–2 pts outside the range), they can *look* like they're in-range on a chart even when they technically aren't.
- **Session state dump**: every 5 minutes `main.py` logs all session states + ranges via `_log_status()`. Grep the log for `=== Status` lines. A disabled session (London) shows `SESSION_CLOSED` with 0 trades and no range whenever no session is active — that is normal, not a sign it traded.
- **OANDA `401 Insufficient authorization` on candle requests**: intermittent, hits both OANDA bots in the same second, ~30/day at weekends and 0–2 on normal trading days. Looks server-side; the next poll succeeds. Only worth chasing if it clusters inside a session.
- **IBKR `Error 10349 ... Order TIF was set to DAY based on order preset` followed by `Canceled order:`**: not a cancel — ib_insync marks the order `Cancelled` locally on any code outside its small warning list while the order is live at IB (cause of the 2026-12-02 TSLA failure). Add further such codes to `BENIGN_ORDER_NOTICES` in `ibkr_bot/ibkr_client.py`.
- **ssh in helper scripts re-splits arguments on spaces**: pass values without spaces (`tsla_entry_diag.sh` sends day and time separately).
- **IBKR `Error 321 ... Read-Only mode`**: the gateway's API is read-only, every order would be rejected. `bash tsla_readonly_fix.sh`.
- **IBKR bot crash-looping with `API connection failed: TimeoutError()`** right after `Connected`: the gateway's java process is alive but not logged in (socat accepts TCP, API port closed). Check `/var/log/ib-gateway-watchdog.log` and the gateway log (`bash tsla_gateway_diag.sh`); recover with `bash tsla_recover.sh`.
- **IBKR: every `reqHistoricalData` times out while the API still answers** (seen 2026-11-23 from 05:28 UTC, after IB's ~05:00 UTC reset, for the whole NY session): the handshake watchdog cannot see it and the bot does not react to it (open). The 08:30 New York daily gateway restart is the mitigation.
- **IBKR tests** run in any order: `python3 -m pytest -q ibkr_bot`.
- **cTrader NAS sizing** (fixed and deployed 2026-11-30): `calculate_position_size()` in `ctrader_bot/strategy.py` used `int()` (whole units), so on the 10k trial a NAS stop wider than ~100 points sized to 0 (`Position size is 0, skipping trade`, confirmed for NAS100 Tokyo 2026-11-22) and every other NAS trade was under-sized (e.g. 1.31 → 1 unit). FTMO `US100.cash` is `minVol=1, step=1` in centi-units = 0.01 index units (XAU is `minVol=100` = 1 oz). Sizing now takes the broker step via `CTraderClient.get_volume_step()` and rounds down to it; units can be fractional (order lines read e.g. `1.3 units`). Read-only status script: `bash ctrader_check.sh` (repo root, needs a normal terminal for the password).
- **cTrader share-CFD sizing (2026-12-11)**: first `ms-orb-ctrader-orb` trade — TSLA SHORT 469 @ 344.74, stopped 3 min later at 346.88, −$1,003.66 / −1.03R (1.6× balance notional, accepted). The same day three SPCX limit orders were placed and not filled (30-minute expiry, then re-break): 12,373 units @ 140.10 (**$1.73M = 17× the $100k balance**, stop ~$0.08 away), 4,303 @ 139.06 (6×), 3,093 @ 139.88 (4.3×; outcome not yet seen). A gap through such a stop can breach FTMO's 5% daily loss in one trade. Added `MAX_POSITION_NOTIONAL_MULT` (`cap_position_size()` in `ctrader_bot/strategy.py`, env-driven, default 0 = off so XAU/NAS sizing is unchanged; logs `SIZE CAPPED`). **Not on the droplet yet**: `INSTANCE=orb SERVER=146.190.76.14 bash ctrader_bot/deploy/deploy.sh`, then `bash ctrader_bot/deploy/orb_set_cap.sh 2`, both outside the NY session.
- **`orb_init.sh` token pitfalls (2026-12-10)**: the account ID is the `ctidTraderAccountId` from `get_token.py`, not the account number (`CH_CTID_TRADER_ACCOUNT_NOT_FOUND`). A failed run refreshes the tokens on each retry and `orb_init.sh` then deletes `ctrader_tokens.json`, so the pasted pair is dead afterwards (`CH_ACCESS_TOKEN_INVALID`): run `get_token.py` again before every retry.
- **cTrader symbol names for a new account**: `python3 list_symbols.py TSLA SPACE` in the instance directory on the droplet (read-only; only while that instance's bot is stopped, it shares the token file). `orb_init.sh` runs it for you.
- **FTMO and SpaceX**: FTMO lists `SPCX` on cTrader since 2026-06-18, long-only during the IPO lock-up (end date not known); hence `LONG_ONLY_INSTRUMENTS`. TSLA on FTMO is only third-party confirmed. Pepperstone (`SPCX.US`) and FP Markets also list SpaceX on cTrader. On TSLA the original rules backtested worse than Config A (4yr, two-entry candle stop 5:1: PF 1.07, maxDD 66.7R, breakeven at 2× costs, vs Config A PF 1.26, maxDD 20.9R — commit 2231668); the single-entry form and SpaceX have not been backtested, and a tight candle stop at 1% risk can need more margin than a share CFD account allows.
- **cTrader failed entries (changed 2026-12-10, not on the droplet yet)**: a failed order, a size-0 skip or a missing balance now closes the session for that instrument (`_close_session_without_entry()` in `ctrader_bot/main.py`). Before, a failed order went back to `WATCHING_FOR_BREAKOUT` and re-signalled on later bars (15 NAS signals in one session on the expired account), and a size-0 skip stayed in `PENDING_ORDER`. The blank `ORDER FAILED |` reason was a request timeout (15s); it is now logged as `TimeoutError`. A timed-out order may still be working at the broker — not handled. A broker-side close is now named by `classify_exit()` (`strategy.py`): `stop` / `target` only when the close is at that level (within 0.1R), otherwise `time` after session close or `manual` — before, the nearer of the two won, so a +1.89R time exit was recorded as `target` (NAS 2026-11-29). Written 2026-12-13, not on the droplet yet; old rows are not relabelled.
- **Status 2026-12-13 (`bash orb_run.sh`, files `ctrader_orb_*.txt`, `ibkr_status.txt`)**. cTrader TSLA + SpaceX instance: size cap, failed-entry session close and `classify_exit()` **deployed 2026-12-13 23:02 UTC**, `MAX_POSITION_NOTIONAL_MULT=2` active, balance $98,989.86, still 1 trade (TSLA −1.03R). Of 11 limit orders on 12-10/12-11 only 1 filled (TSLA 12-10: 5 unfilled; SPCX 12-11: 5 unfilled, incl. the 15:05 UTC LONG that the IBKR bot took at market for +1.75R) — unfilled limits expire and the bot re-signals, up to 5 orders per symbol per session. IBKR: **the 10349 fix works live** — 3 orders filled and tracked 12-10/12-11, exits logged: SPCX SHORT 12-10 −0.06R (partial-range day, not a valid sample; entry slippage 0.34R), SPCX LONG 12-11 +1.75R (+$17,248, time exit), TSLA SHORT 12-11 −1.06R (−$11,337, stop; slippage 0.10R). `ibkr_trades.db`: 4 trades, +0.94R, +$8,254 gross; NAV $984,980.
- **cTrader "Trading account is not authorized" on an open socket** (2026-12-12, a Saturday: ~3,500 failed candle requests per symbol, heartbeats fine; followed by 93 `CANT_ROUTE_REQUEST` reconnect failures; cleared at the latest by the 12-13 restart, earlier recovery not checked). The connection had no handling for it. Fix **deployed 2026-12-13 23:09 UTC** (not yet seen handling a real case): such an answer, or a server disconnect event (2148 / 2164), drops the socket so the supervisor logs in again (`_force_reconnect()`, at most once a minute). Not seen on a weekday so far.
- **cTrader log timestamps are UTC**; Tokyo range starts 23:00 UTC (the Sunday session started recording at 23:10 UTC on 2026-11-22). When grepping for session events, exclude the 5-minute status lines with `grep -v "State:"`.

## Research findings (win-rate vs reward-risk)

Established via `backtest_research.py` + `ml_classifier.py` (12mo, OOS-validated, cost-aware):

- **50% WR at ≥3RR is infeasible** on liquid markets — it equals profit factor 3.0, which doesn't exist out-of-sample without overfitting. Proven across 6 approaches + literature + a crypto cross-check. WR and RR trade off mechanically (`WR × RR ≈ PF`, and robust PF caps ~1.1–1.6).
- **WR-vs-RR curve** (XAU/NAS baseline): 1:1 → ~53% WR, 2:1 → ~35%, 3:1 → ~28%, 5:1 → ~23%. 50%+ WR is only reachable at ~1:1.
- **Best honest ≥3RR config**: XAU/NAS · Tokyo · first-breakout · HTF-trend aligned · **1.5×ATR stop** · 3:1 → **~35% WR, PF ~1.60** (gross). Or a **no-target 2×ATR trailing runner** (Tokyo+NY, HTF, RVOL≥1.0) → realized RR ≈ 3.0, **PF ~1.22 net of costs**.
- **Costs matter most**: tight candle stops die to spread; intraday **FX majors are unprofitable** (spread ≈ 16–27% of a tight ATR stop) — trade **indices/metals** only.
- **ML**: gradient boosting on the feature set tops out at **AUC 0.55** and doesn't beat the simple manual rules — no hidden alpha in M5 OHLCV+tick-volume. Beating ~PF 1.6 needs richer data (order book, cross-asset, alt-data), not more modeling.

- **Walk-forward (Nov 2026, `research/walkforward_filters.py`)**: the filter combination fails out-of-sample. Only **NAS100 Tokyo** survives (+86R since 2024, t≈2.1); XAU is negative. Over 48 months the base Config-A portfolio is net negative — the edge is 2026-loaded. **TSLA NY Config A** (backtest +119R over 4 years, PF 1.26) is the next candidate, hence the IBKR forward test.

See memory `project_wr3r_research.md`, `project_ml_classifier.md`, `project_walkforward_2026_11.md` for detail.
