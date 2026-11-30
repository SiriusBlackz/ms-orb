"""Session state machine for the MS-ORB Config-A bot.

Differences from the base bot (all validated in backtest.py --config-a):
- Only ENABLED_SESSIONS are traded (Tokyo by default).
- The session's FIRST breakout signal is the only eligible one; if it fails
  the HTF filter the session closes with no trade, and there is no re-entry
  after any exit.
- SL is placed at ATR_STOP_MULT x ATR14 from entry (not the breakout candle
  extreme); TP = entry +/- RR_TARGET x risk.
- Breakout signals must be HTF-aligned: candle close above EMA100 for LONG,
  below for SHORT.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from enum import Enum
from typing import Optional, Callable
import pytz

from config import (
    ENABLED_SESSIONS,
    LONG_ONLY_INSTRUMENTS,
    SessionConfig,
    SessionName,
    SESSIONS,
    TradingConfig,
    TIMEZONE,
)
from indicators import compute_atr_series, compute_ema_series, value_at_or_last
from strategy import (
    Direction,
    OpeningRange,
    BreakoutSignal,
    RangeRecorder,
    BreakoutDetector,
)
from ctrader_client import Candle, CTraderClient, Position

logger = logging.getLogger(__name__)

# New York timezone
NY_TZ = pytz.timezone(TIMEZONE)


class SessionState(Enum):
    """State machine states for a trading session."""
    WAITING_FOR_SESSION = "WAITING_FOR_SESSION"
    RECORDING_RANGE = "RECORDING_RANGE"
    WATCHING_FOR_BREAKOUT = "WATCHING_FOR_BREAKOUT"
    PENDING_ORDER = "PENDING_ORDER"
    IN_TRADE = "IN_TRADE"
    SESSION_CLOSED = "SESSION_CLOSED"


@dataclass
class TradeRecord:
    """Record of a trade taken in the session."""
    direction: Direction
    entry_price: float
    stop_loss: float
    take_profit: float
    entry_time: datetime
    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None  # 'stop', 'target', 'time'
    trade_id: Optional[str] = None


@dataclass
class SessionContext:
    """Context data for a single instrument in a single session."""
    session: SessionName
    instrument: str
    state: SessionState = SessionState.WAITING_FOR_SESSION
    opening_range: Optional[OpeningRange] = None
    breakout_detector: Optional[BreakoutDetector] = None
    range_recorder: Optional[RangeRecorder] = None
    trades: list[TradeRecord] = field(default_factory=list)
    current_trade: Optional[TradeRecord] = None
    current_trade_id: Optional[str] = None
    pending_order_id: Optional[str] = None
    pending_order_time: Optional[datetime] = None
    last_candle_time: Optional[datetime] = None

    @property
    def trade_count(self) -> int:
        """Number of trades taken this session."""
        return len(self.trades)

    @property
    def can_trade(self) -> bool:
        """Check if more trades are allowed this session."""
        return self.trade_count < TradingConfig.MAX_TRADES_PER_SESSION

    def reset(self) -> None:
        """Reset context for a new session."""
        self.state = SessionState.WAITING_FOR_SESSION
        self.opening_range = None
        self.breakout_detector = None
        self.range_recorder = None
        self.trades = []
        self.current_trade = None
        self.current_trade_id = None
        self.pending_order_id = None
        self.pending_order_time = None
        self.last_candle_time = None
        logger.info(f"Session context reset: {self.session.value} {self.instrument}")


class SessionManager:
    """Manages the state machine for a single instrument across all sessions."""

    def __init__(
        self,
        instrument: str,
        client: CTraderClient,
        on_signal: Optional[Callable[[BreakoutSignal], None]] = None,
        on_trade_closed: Optional[Callable[[TradeRecord], None]] = None,
    ):
        """Initialize session manager.

        Args:
            instrument: Instrument name (e.g., 'XAU_USD').
            client: cTrader client for data/trading.
            on_signal: Callback when a breakout signal is generated.
            on_trade_closed: Callback when a trade is closed.
        """
        self.instrument = instrument
        self.client = client
        self.on_signal = on_signal
        self.on_trade_closed = on_trade_closed

        # Create context only for enabled sessions (Config A: Tokyo only)
        self.contexts: dict[SessionName, SessionContext] = {
            name: SessionContext(session=name, instrument=instrument)
            for name in ENABLED_SESSIONS
        }

        self._last_check_time: Optional[datetime] = None

    def get_current_time_ny(self) -> datetime:
        """Get current time in New York timezone."""
        return datetime.now(NY_TZ)

    def get_active_session(self) -> Optional[SessionName]:
        """Determine which session is currently active based on NY time.

        Returns:
            Active session name or None if between sessions.
        """
        now = self.get_current_time_ny()
        current_time = now.time()

        for session_name, config in SESSIONS.items():
            if session_name not in self.contexts:
                continue  # session disabled for this bot
            if self._is_time_in_session(current_time, config):
                return session_name

        return None

    def _is_time_in_session(self, current_time: time, config: SessionConfig) -> bool:
        """Check if current time falls within a session's active period.

        Handles sessions that span midnight (e.g., Tokyo).

        Args:
            current_time: Current time.
            config: Session configuration.

        Returns:
            True if within session period.
        """
        # Session spans midnight if range_start > session_close
        if config.range_start > config.session_close:
            # Tokyo-style: 18:00 -> 02:54 (next day)
            return current_time >= config.range_start or current_time <= config.session_close
        else:
            # Normal session: same day
            return config.range_start <= current_time <= config.session_close

    def _is_in_range_period(self, current_time: time, config: SessionConfig) -> bool:
        """Check if current time is in the range recording period.

        Args:
            current_time: Current time.
            config: Session configuration.

        Returns:
            True if in range period.
        """
        return config.range_start <= current_time < config.range_end

    def _candle_in_range_window(self, candle: Candle, config: SessionConfig) -> bool:
        """Check if a candle's own NY-local start time is inside the range window.

        Range membership must be decided by the candle's timestamp, not by
        wall-clock time — otherwise the pre-range candle that completes exactly
        at range_start (e.g. 17:55-18:00 for Tokyo) leaks into the opening range.

        Args:
            candle: Candle to test.
            config: Session configuration.

        Returns:
            True if range_start <= candle_start (NY) < range_end.
        """
        t = candle.time.astimezone(NY_TZ).time()
        return config.range_start <= t < config.range_end

    def _is_in_entry_window(self, current_time: time, config: SessionConfig) -> bool:
        """Check if current time is in the entry window.

        Args:
            current_time: Current time.
            config: Session configuration.

        Returns:
            True if in entry window.
        """
        return config.range_end <= current_time <= config.entry_end

    def _is_time_to_close(self, current_time: time, config: SessionConfig) -> bool:
        """Check if it's time for auto-close.

        Args:
            current_time: Current time.
            config: Session configuration.

        Returns:
            True if should close positions.
        """
        # Handle midnight crossing
        if config.range_start > config.session_close:
            # Tokyo style: e.g. range_start=18:00, session_close=02:54
            # Close when: past session_close AND before range_start (next session)
            return (
                current_time >= config.session_close
                and current_time < config.range_start
            )
        else:
            return current_time >= config.session_close

    def process_candle(self, candle: Candle) -> Optional[BreakoutSignal]:
        """Process a new candle and update state machines.

        Args:
            candle: Complete 5-minute candle.

        Returns:
            BreakoutSignal if one is generated, None otherwise.
        """
        if not candle.complete:
            return None

        now = self.get_current_time_ny()
        current_time = now.time()
        active_session = self.get_active_session()

        if active_session is None:
            # No active session - reset all contexts
            for ctx in self.contexts.values():
                if ctx.state != SessionState.SESSION_CLOSED:
                    ctx.state = SessionState.SESSION_CLOSED
            return None

        ctx = self.contexts[active_session]
        config = SESSIONS[active_session]

        # Skip if same candle already processed
        if ctx.last_candle_time and candle.time <= ctx.last_candle_time:
            return None

        ctx.last_candle_time = candle.time

        # State machine logic
        signal = self._update_state(ctx, config, candle, current_time)

        return signal

    def _update_state(
        self,
        ctx: SessionContext,
        config: SessionConfig,
        candle: Candle,
        current_time: time,
    ) -> Optional[BreakoutSignal]:
        """Update state machine for a session context.

        Args:
            ctx: Session context.
            config: Session configuration.
            candle: Current candle.
            current_time: Current time.

        Returns:
            BreakoutSignal if generated.
        """
        signal = None

        if ctx.state == SessionState.WAITING_FOR_SESSION:
            # Check if range period started
            if self._is_in_range_period(current_time, config):
                ctx.state = SessionState.RECORDING_RANGE
                ctx.range_recorder = RangeRecorder(ctx.session, self.instrument)
                logger.info(
                    f"[{ctx.session.value}] {self.instrument} -> RECORDING_RANGE"
                )
                # Add only if the candle's own start time is inside the window.
                if self._candle_in_range_window(candle, config):
                    ctx.range_recorder.add_candle(candle)

        elif ctx.state == SessionState.RECORDING_RANGE:
            # Add the candle only if its own NY-local start time is inside the
            # range window. Wall-clock gating would fold in the pre-range candle
            # that completes exactly at range_start.
            if self._candle_in_range_window(candle, config):
                ctx.range_recorder.add_candle(candle)

            # Finalize once wall-clock has moved past the range period.
            if not self._is_in_range_period(current_time, config):
                ctx.opening_range = ctx.range_recorder.finalize()
                if ctx.opening_range:
                    ctx.breakout_detector = BreakoutDetector(
                        ctx.opening_range,
                        rr_target=TradingConfig.RR_TARGET,
                    )
                    ctx.state = SessionState.WATCHING_FOR_BREAKOUT
                    logger.info(
                        f"[{ctx.session.value}] {self.instrument} -> WATCHING_FOR_BREAKOUT "
                        f"(Range: H={ctx.opening_range.high:.5f} L={ctx.opening_range.low:.5f})"
                    )
                else:
                    logger.warning(
                        f"[{ctx.session.value}] {self.instrument}: Failed to finalize range"
                    )
                    ctx.state = SessionState.SESSION_CLOSED

        elif ctx.state == SessionState.WATCHING_FOR_BREAKOUT:
            # Check for time close
            if self._is_time_to_close(current_time, config):
                ctx.state = SessionState.SESSION_CLOSED
                logger.info(
                    f"[{ctx.session.value}] {self.instrument} -> SESSION_CLOSED (time)"
                )
                return None

            # Check if still in entry window
            if not self._is_in_entry_window(current_time, config):
                # Past entry window but before session close
                # Keep watching for position management
                pass

            # Check for breakout if we can still trade
            if ctx.can_trade and self._is_in_entry_window(current_time, config):
                signal = ctx.breakout_detector.check_breakout(candle)
                if (signal and signal.direction == Direction.SHORT
                        and self.instrument in LONG_ONLY_INSTRUMENTS):
                    # The detector has marked the down-break as used, so this
                    # logs once; an up-break later in the window still trades.
                    logger.info(
                        f"[{ctx.session.value}] {self.instrument} SHORT breakout ignored "
                        f"(long-only instrument) @ {signal.entry_price:.5f}"
                    )
                    signal = None
                if signal:
                    signal = self._apply_config_a_rules(ctx, signal, candle)
                if signal:
                    # Create trade record (will be finalized on fill)
                    ctx.current_trade = TradeRecord(
                        direction=signal.direction,
                        entry_price=signal.entry_price,
                        stop_loss=signal.stop_loss,
                        take_profit=signal.take_profit,
                        entry_time=self.get_current_time_ny(),
                    )
                    ctx.state = SessionState.PENDING_ORDER
                    ctx.pending_order_time = self.get_current_time_ny()
                    logger.info(
                        f"[{ctx.session.value}] {self.instrument} -> PENDING_ORDER "
                        f"({signal.direction.value} @ {signal.entry_price:.5f})"
                    )

                    if self.on_signal:
                        self.on_signal(signal)

        elif ctx.state == SessionState.PENDING_ORDER:
            # Check for time close - cancel pending order if session ending
            if self._is_time_to_close(current_time, config):
                self._cancel_pending_order(ctx)
                ctx.state = SessionState.SESSION_CLOSED
                logger.info(
                    f"[{ctx.session.value}] {self.instrument} -> SESSION_CLOSED (time, pending cancelled)"
                )
                return None

            # Pending order monitoring handled by check_pending_order() called from main loop

        elif ctx.state == SessionState.IN_TRADE:
            # Check for time close
            if self._is_time_to_close(current_time, config):
                self._close_trade(ctx, "time", candle.close)
                ctx.state = SessionState.SESSION_CLOSED
                logger.info(
                    f"[{ctx.session.value}] {self.instrument} -> SESSION_CLOSED (time exit)"
                )
                return None

            # Position monitoring handled by main loop checking broker positions

        elif ctx.state == SessionState.SESSION_CLOSED:
            # Check if new session started
            if self._is_in_range_period(current_time, config):
                ctx.reset()
                ctx.state = SessionState.RECORDING_RANGE
                ctx.range_recorder = RangeRecorder(ctx.session, self.instrument)
                logger.info(
                    f"[{ctx.session.value}] {self.instrument} -> RECORDING_RANGE (new session)"
                )
                # Add only if the candle's own start time is inside the window.
                if self._candle_in_range_window(candle, config):
                    ctx.range_recorder.add_candle(candle)

        return signal

    def _apply_config_a_rules(
        self,
        ctx: SessionContext,
        signal: BreakoutSignal,
        candle: Candle,
    ) -> Optional[BreakoutSignal]:
        """Apply the Config-A gates to a raw breakout signal.

        1. HTF filter: candle close must be on the trend side of EMA100.
        2. ATR stop: rebuild SL/TP as entry -/+ ATR_STOP_MULT x ATR14 and
           entry +/- RR_TARGET x risk (matches backtest.py --config-a; falls
           back to the opening-range size if ATR is unavailable, matching the
           backtest's warm-up fallback).

        First-breakout-only semantics: any rejection here closes the session —
        the first signal was the only eligible one. Indicator-fetch failure
        also rejects: never place a trade whose stop cannot be computed the
        validated way.

        Returns the (possibly rebuilt) signal, or None if rejected.
        """
        # Original MS-ORB rules (candle stop, no HTF filter) need no indicators:
        # the raw signal already carries the breakout-candle stop and RR target.
        if not TradingConfig.HTF_ALIGN and TradingConfig.STOP_MODE != "atr":
            return signal

        indicators = self._fetch_indicators(signal, candle)
        if indicators is None:
            logger.error(
                f"[{ctx.session.value}] {self.instrument} SIGNAL REJECTED | "
                f"indicator fetch failed — cannot compute ATR stop / HTF filter"
            )
            self._reject_first_breakout(ctx, signal)
            return None
        atr_value, ema_value = indicators

        # 1. HTF trend alignment (close vs EMA100 at the breakout candle)
        if TradingConfig.HTF_ALIGN:
            aligned = ema_value is not None and (
                (signal.direction == Direction.LONG and candle.close > ema_value)
                or (signal.direction == Direction.SHORT and candle.close < ema_value)
            )
            if not aligned:
                logger.info(
                    f"[{ctx.session.value}] {self.instrument} SIGNAL FILTERED | "
                    f"{signal.direction.value} not HTF-aligned "
                    f"(close={candle.close:.5f} EMA{TradingConfig.HTF_EMA_PERIOD}="
                    f"{ema_value if ema_value is None else round(ema_value, 5)})"
                )
                self._reject_first_breakout(ctx, signal)
                return None

        # 2. ATR-based stop
        if TradingConfig.STOP_MODE == "atr":
            range_size = ctx.opening_range.range_size if ctx.opening_range else None
            base = atr_value if atr_value else range_size
            if not base or base <= 0:
                logger.error(
                    f"[{ctx.session.value}] {self.instrument} SIGNAL REJECTED | "
                    f"no ATR and no range size to place a stop"
                )
                self._reject_first_breakout(ctx, signal)
                return None
            stop_dist = TradingConfig.ATR_STOP_MULT * base
            entry = signal.entry_price
            if signal.direction == Direction.LONG:
                stop_loss = entry - stop_dist
                take_profit = entry + TradingConfig.RR_TARGET * stop_dist
            else:
                stop_loss = entry + stop_dist
                take_profit = entry - TradingConfig.RR_TARGET * stop_dist
            signal = BreakoutSignal(
                session=signal.session,
                instrument=signal.instrument,
                direction=signal.direction,
                entry_price=entry,
                stop_loss=stop_loss,
                take_profit=take_profit,
                opening_range=signal.opening_range,
                signal_time=signal.signal_time,
                breakout_candle=signal.breakout_candle,
                risk_per_unit=stop_dist,
                rr_target=TradingConfig.RR_TARGET,
            )
            logger.info(
                f"[{ctx.session.value}] {self.instrument} ATR stop applied | "
                f"ATR={atr_value if atr_value is None else round(atr_value, 5)} "
                f"stop_dist={stop_dist:.5f} SL={stop_loss:.5f} TP={take_profit:.5f}"
            )

        return signal

    def _fetch_indicators(
        self,
        signal: BreakoutSignal,
        candle: Candle,
    ) -> Optional[tuple[Optional[float], Optional[float]]]:
        """Fetch recent M5 candles and compute (ATR14, EMA100) at the breakout.

        Values are taken at the breakout candle's exact timestamp when present
        in the fetched history, else the latest available value (one bar of
        staleness at most; logged). Returns None only if the fetch itself
        fails — signals are rejected in that case.
        """
        try:
            candles = self.client.get_candles(
                self.instrument,
                granularity=TradingConfig.CANDLE_GRANULARITY,
                count=TradingConfig.INDICATOR_CANDLE_COUNT,
                include_incomplete=False,
            )
        except Exception as e:
            logger.error(f"{self.instrument} indicator candle fetch failed: {e}")
            return None
        if not candles:
            return None

        atr_series = compute_atr_series(candles, period=TradingConfig.ATR_PERIOD)
        ema_series = compute_ema_series(candles, period=TradingConfig.HTF_EMA_PERIOD)
        atr_value, atr_exact = value_at_or_last(atr_series, signal.breakout_candle.time)
        ema_value, ema_exact = value_at_or_last(ema_series, signal.breakout_candle.time)
        if not atr_exact or not ema_exact:
            logger.warning(
                f"{self.instrument} indicator lookup fell back to latest value "
                f"(breakout candle {signal.breakout_candle.time} not yet in "
                f"history; ATR exact={atr_exact} EMA exact={ema_exact})"
            )
        return atr_value, ema_value

    def _reject_first_breakout(self, ctx: SessionContext, signal: BreakoutSignal) -> None:
        """Handle a rejected signal under first-breakout-only semantics.

        Config A trades only the session's first breakout: a rejected first
        signal closes the session. With FIRST_BREAKOUT_ONLY off, the direction
        is reset instead so a later re-break can re-trigger (matches the
        backtest's non-first-only path).
        """
        if TradingConfig.FIRST_BREAKOUT_ONLY:
            ctx.state = SessionState.SESSION_CLOSED
            logger.info(
                f"[{ctx.session.value}] {self.instrument} -> SESSION_CLOSED "
                f"(first breakout rejected, no trade today)"
            )
        else:
            ctx.breakout_detector.reset_direction(signal.direction)

    def _close_trade(
        self,
        ctx: SessionContext,
        reason: str,
        exit_price: float,
    ) -> None:
        """Close current trade and record it.

        Args:
            ctx: Session context.
            reason: Exit reason ('stop', 'target', 'time').
            exit_price: Exit price.
        """
        if ctx.current_trade is None:
            return

        ctx.current_trade.exit_time = self.get_current_time_ny()
        ctx.current_trade.exit_price = exit_price
        ctx.current_trade.exit_reason = reason

        ctx.trades.append(ctx.current_trade)

        logger.info(
            f"[{ctx.session.value}] {self.instrument} Trade closed: "
            f"{ctx.current_trade.direction.value} exit={exit_price:.5f} reason={reason}"
        )

        if self.on_trade_closed:
            self.on_trade_closed(ctx.current_trade)

        # Reset breakout direction to allow re-entry ONLY after a stop-out
        # (matches backtest.py: target/time exits end the session, no re-entry).
        if reason == "stop" and ctx.breakout_detector:
            ctx.breakout_detector.reset_direction(ctx.current_trade.direction)

        ctx.current_trade = None
        ctx.current_trade_id = None

    def set_pending_order_id(self, session: SessionName, order_id: str) -> None:
        """Set the broker order ID for a pending limit order.

        Args:
            session: Session name.
            order_id: Broker order ID.
        """
        ctx = self.contexts[session]
        ctx.pending_order_id = order_id

    def confirm_order_filled(
        self,
        session: SessionName,
        trade_id: str,
        fill_price: float,
    ) -> None:
        """Confirm a pending order has been filled — transition to IN_TRADE.

        Args:
            session: Session name.
            trade_id: Broker trade (position) ID from fill.
            fill_price: Actual fill price.
        """
        ctx = self.contexts[session]
        if ctx.state != SessionState.PENDING_ORDER:
            return

        ctx.state = SessionState.IN_TRADE
        ctx.current_trade_id = trade_id
        ctx.pending_order_id = None
        ctx.pending_order_time = None

        if ctx.current_trade:
            ctx.current_trade.trade_id = trade_id
            ctx.current_trade.entry_price = fill_price

        logger.info(
            f"[{session.value}] {self.instrument} -> IN_TRADE "
            f"(filled @ {fill_price:.5f}, trade_id={trade_id})"
        )

    def cancel_pending_order(self, session: SessionName) -> Optional[str]:
        """Cancel a pending order and return to WATCHING_FOR_BREAKOUT.

        Called from the main loop when the order times out or is externally cancelled.

        Args:
            session: Session name.

        Returns:
            The order ID that should be cancelled, or None.
        """
        ctx = self.contexts[session]
        if ctx.state != SessionState.PENDING_ORDER:
            return None

        order_id = ctx.pending_order_id
        self._cancel_pending_order(ctx)
        ctx.state = SessionState.WATCHING_FOR_BREAKOUT
        logger.info(
            f"[{session.value}] {self.instrument} -> WATCHING_FOR_BREAKOUT "
            f"(pending order cleared, re-entry allowed)"
        )
        return order_id

    def _cancel_pending_order(self, ctx: SessionContext) -> None:
        """Internal: clear pending order state and revert to watching.

        Args:
            ctx: Session context.
        """
        order_id = ctx.pending_order_id

        # Reset breakout direction so the same signal can re-trigger
        if ctx.breakout_detector and ctx.current_trade:
            ctx.breakout_detector.reset_direction(ctx.current_trade.direction)

        ctx.current_trade = None
        ctx.pending_order_id = None
        ctx.pending_order_time = None

        logger.info(
            f"[{ctx.session.value}] {self.instrument} pending order cancelled "
            f"(order_id={order_id})"
        )

    def get_pending_order_contexts(self) -> list[tuple[SessionName, SessionContext]]:
        """Get all contexts with pending orders.

        Returns:
            List of (session_name, context) tuples in PENDING_ORDER state.
        """
        return [
            (session, ctx) for session, ctx in self.contexts.items()
            if ctx.state == SessionState.PENDING_ORDER
        ]

    def handle_trade_exit(
        self,
        session: SessionName,
        reason: str,
        exit_price: float,
    ) -> None:
        """Handle external notification of trade exit (from position monitor).

        Args:
            session: Session name.
            reason: Exit reason.
            exit_price: Exit price.
        """
        ctx = self.contexts[session]

        if ctx.state == SessionState.IN_TRADE and ctx.current_trade:
            self._close_trade(ctx, reason, exit_price)

            # Re-entry is allowed ONLY after a stop-out and while under the
            # per-session trade cap (matches backtest.py). Target/time exits
            # end the session for this instrument. Config A goes further:
            # first-breakout-only means NO re-entry after any exit.
            if (
                reason == "stop"
                and ctx.can_trade
                and ctx.breakout_detector
                and not TradingConfig.FIRST_BREAKOUT_ONLY
            ):
                ctx.state = SessionState.WATCHING_FOR_BREAKOUT
                logger.info(
                    f"[{session.value}] {self.instrument} -> WATCHING_FOR_BREAKOUT "
                    f"(re-entry after stop, trades: {ctx.trade_count}/{TradingConfig.MAX_TRADES_PER_SESSION})"
                )
            else:
                ctx.state = SessionState.SESSION_CLOSED
                reason_txt = "max trades reached" if not ctx.can_trade else f"{reason} exit"
                logger.info(
                    f"[{session.value}] {self.instrument} -> SESSION_CLOSED "
                    f"({reason_txt})"
                )

    def set_trade_id(self, session: SessionName, trade_id: str) -> None:
        """Set the broker trade ID for the current trade.

        Args:
            session: Session name.
            trade_id: Broker trade ID.
        """
        ctx = self.contexts[session]
        if ctx.current_trade:
            ctx.current_trade.trade_id = trade_id
            ctx.current_trade_id = trade_id

    def get_context(self, session: SessionName) -> SessionContext:
        """Get context for a session.

        Args:
            session: Session name.

        Returns:
            Session context.
        """
        return self.contexts[session]

    def infer_session_from_time(self, ny_dt: datetime) -> Optional[SessionName]:
        """Determine which session contains the given NY-local datetime.

        Uses each session's [range_start, session_close] window (handling
        midnight crossing for Tokyo).

        Args:
            ny_dt: NY-timezone datetime to match against session windows.

        Returns:
            Matching SessionName or None if the time falls in a session gap.
        """
        t = ny_dt.time()
        for session_name, config in SESSIONS.items():
            if session_name not in self.contexts:
                continue  # session disabled for this bot
            if self._is_time_in_session(t, config):
                return session_name
        return None

    def recover_session_state(self) -> None:
        """Back-fill opening range from historical candles on startup.

        If the bot starts mid-session (after range_end but before session_close),
        the WAITING_FOR_SESSION -> RECORDING_RANGE transition will never fire
        because it only triggers when current_time is inside [range_start, range_end).
        This method detects that case and fetches the M5 candles that covered
        the range window so the session can still generate signals.

        Only recovers a range for the session that is currently active.
        """
        active = self.get_active_session()
        if active is None:
            return

        config = SESSIONS[active]
        now = self.get_current_time_ny()
        current_time = now.time()

        # Only recover if we're past range_end — if we're still in range_period
        # the normal state machine will handle it via the next complete candle.
        if self._is_in_range_period(current_time, config):
            return
        if not self._is_time_in_session(current_time, config):
            return

        ctx = self.contexts[active]
        if ctx.state != SessionState.WAITING_FOR_SESSION:
            return

        # Fetch enough M5 candles to cover the range window plus some headroom
        # for the time already elapsed since range_end. 100 is safely more than
        # the longest window (Tokyo: 18:00 -> 02:54 next day = ~9h = 108 M5 bars).
        candles = self.client.get_candles(
            self.instrument,
            granularity="M5",
            count=200,
            include_incomplete=False,
        )
        if not candles:
            logger.warning(
                f"[{active.value}] {self.instrument} range recovery failed: "
                f"no candles returned"
            )
            return

        # Determine the NY-local date that owns this session's range window.
        # For non-midnight-crossing sessions (London/NY) the range is today.
        # For Tokyo, if we're past midnight NY, the range started yesterday
        # (18:00 previous NY date); otherwise it started today.
        session_date = now.date()
        if config.range_start > config.session_close and current_time <= config.session_close:
            # We're in the "next day" portion of a Tokyo session — the range
            # was yesterday at 18:00 NY.
            from datetime import timedelta as _td
            session_date = (now - _td(days=1)).date()

        recorder = RangeRecorder(active, self.instrument)
        for candle in candles:
            candle_ny = candle.time.astimezone(NY_TZ)
            if candle_ny.date() != session_date:
                continue
            ct = candle_ny.time()
            if config.range_start <= ct < config.range_end:
                recorder.add_candle(candle)

        opening_range = recorder.finalize()
        if opening_range is None:
            logger.warning(
                f"[{active.value}] {self.instrument} range recovery failed: "
                f"no candles matched range window {config.range_start}-{config.range_end} "
                f"on {session_date}"
            )
            return

        ctx.range_recorder = recorder
        ctx.opening_range = opening_range
        ctx.breakout_detector = BreakoutDetector(
            opening_range,
            rr_target=TradingConfig.RR_TARGET,
        )
        ctx.state = SessionState.WATCHING_FOR_BREAKOUT
        logger.info(
            f"[{active.value}] {self.instrument} -> WATCHING_FOR_BREAKOUT "
            f"(recovered from historical candles, H={opening_range.high:.5f} "
            f"L={opening_range.low:.5f})"
        )

    def get_all_active_contexts(self) -> list[SessionContext]:
        """Get all contexts that are actively trading or watching.

        Returns:
            List of active contexts.
        """
        return [
            ctx for ctx in self.contexts.values()
            if ctx.state in (
                SessionState.RECORDING_RANGE,
                SessionState.WATCHING_FOR_BREAKOUT,
                SessionState.PENDING_ORDER,
                SessionState.IN_TRADE,
            )
        ]

    def get_status(self) -> dict:
        """Get current status of all sessions.

        Returns:
            Status dictionary.
        """
        return {
            session.value: {
                "state": ctx.state.value,
                "trades": ctx.trade_count,
                "can_trade": ctx.can_trade,
                "opening_range": str(ctx.opening_range) if ctx.opening_range else None,
                "pending_order_id": ctx.pending_order_id,
                "current_trade": {
                    "direction": ctx.current_trade.direction.value,
                    "entry": ctx.current_trade.entry_price,
                    "sl": ctx.current_trade.stop_loss,
                    "tp": ctx.current_trade.take_profit,
                } if ctx.current_trade else None,
            }
            for session, ctx in self.contexts.items()
        }


if __name__ == "__main__":
    # Test session timing
    logging.basicConfig(level=logging.DEBUG)

    # Test time detection
    test_times = [
        time(18, 0),   # Tokyo range start
        time(18, 15),  # Tokyo range middle
        time(18, 30),  # Tokyo entry start
        time(21, 0),   # Tokyo entry middle
        time(2, 54),   # Tokyo close
        time(3, 0),    # London range start
        time(3, 30),   # London entry start
        time(8, 25),   # London close
        time(9, 30),   # NY range start
        time(10, 0),   # NY entry start
        time(15, 55),  # NY close
    ]

    print("Session Time Detection Test:")
    print("-" * 50)

    for test_time in test_times:
        for session_name, config in SESSIONS.items():
            # Create a mock manager to use its methods
            class MockManager:
                def _is_time_in_session(self, current_time, config):
                    if config.range_start > config.session_close:
                        return current_time >= config.range_start or current_time <= config.session_close
                    else:
                        return config.range_start <= current_time <= config.session_close

                def _is_in_range_period(self, current_time, config):
                    return config.range_start <= current_time < config.range_end

                def _is_in_entry_window(self, current_time, config):
                    return config.range_end <= current_time <= config.entry_end

            mgr = MockManager()
            if mgr._is_time_in_session(test_time, config):
                in_range = mgr._is_in_range_period(test_time, config)
                in_entry = mgr._is_in_entry_window(test_time, config)
                phase = "RANGE" if in_range else "ENTRY" if in_entry else "MONITOR"
                print(f"{test_time} -> {session_name.value}: {phase}")
                break
        else:
            print(f"{test_time} -> No active session")
