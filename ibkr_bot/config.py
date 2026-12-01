"""Configuration for the MS-ORB IBKR bot — US stocks, NY session only.

TSLA runs Config A (validated in oanda_bot/backtest.py --config-a and on 4
years of TSLA 5-min data): first breakout only, HTF EMA100-aligned,
1.5xATR14 stop, 3:1 reward:risk. These are the env-driven defaults below.

SPCX (SpaceX, added 2026-12-01) runs the original M5 rules: breakout-candle
stop, 5:1, one trade per session, no HTF filter, both directions. Not
backtested (too little history). See INSTRUMENT_RULES.

All times in New York timezone.
"""

import os
from dataclasses import dataclass
from datetime import time
from enum import Enum

from dotenv import load_dotenv

load_dotenv()


class SessionName(Enum):
    """Trading session names."""
    NY = "NY"


@dataclass(frozen=True)
class SessionConfig:
    """Configuration for a trading session.

    All times are in NY timezone (America/New_York / UTC-5 or UTC-4 DST).
    """
    name: SessionName
    range_start: time      # Start of 30-min opening range
    range_end: time        # End of opening range (entry window starts)
    entry_end: time        # End of entry window
    session_close: time    # Auto-close 5 mins before session end

    @property
    def range_duration_minutes(self) -> int:
        """Duration of opening range in minutes."""
        return 30


# Session time configurations (all times NY / America/New_York)
SESSIONS = {
    SessionName.NY: SessionConfig(
        name=SessionName.NY,
        range_start=time(9, 30),    # 09:30 NY
        range_end=time(10, 0),      # 10:00 NY
        entry_end=time(13, 0),      # 13:00 NY
        session_close=time(15, 55), # 15:55 NY
    ),
}


# Instruments traded (comma-separated env INSTRUMENTS). Each one gets its own
# session state machine; they share the IBKR connection and the trade DB.
INSTRUMENTS = [
    s.strip().upper()
    for s in os.getenv("INSTRUMENTS", "TSLA,SPCX").split(",")
    if s.strip()
]

# Instrument-specific configuration
INSTRUMENT_CONFIG = {
    "TSLA": {
        "display_name": "Tesla",
        "sec_type": "STK",
        "exchange": "SMART",
        "currency": "USD",
        "primary_exchange": "NASDAQ",
        "min_trade_units": 1,
    },
    "SPCX": {
        "display_name": "SpaceX",
        "sec_type": "STK",
        "exchange": "SMART",
        "currency": "USD",
        "min_trade_units": 1,
    },
}


# Trading parameters
class TradingConfig:
    """Trading configuration loaded from environment."""

    # Risk management
    RISK_PER_TRADE: float = float(os.getenv("RISK_PER_TRADE", "0.01"))  # 1% of account
    RR_TARGET: float = float(os.getenv("RR_TARGET", "3.0"))  # Risk-reward ratio
    MAX_TRADES_PER_SESSION: int = int(os.getenv("MAX_TRADES_PER_SESSION", "1"))

    # Config-A strategy rules (must match backtest.py --config-a)
    STOP_MODE: str = os.getenv("STOP_MODE", "atr")  # 'atr' or 'candle'
    ATR_STOP_MULT: float = float(os.getenv("ATR_STOP_MULT", "1.5"))
    ATR_PERIOD: int = int(os.getenv("ATR_PERIOD", "14"))
    HTF_ALIGN: bool = os.getenv("HTF_ALIGN", "true").lower() in ("1", "true", "yes")
    HTF_EMA_PERIOD: int = int(os.getenv("HTF_EMA_PERIOD", "100"))
    FIRST_BREAKOUT_ONLY: bool = os.getenv("FIRST_BREAKOUT_ONLY", "true").lower() in ("1", "true", "yes")
    # IBKR duration string for the indicator fetch. RTH-only 5-min bars
    # (useRTH=True in ibkr_client) match the backtest's RTH dataset; 20
    # calendar days ~= 14 trading days ~= 1,090 bars — EMA100/ATR14 fully
    # converged, one reqHistoricalData call.
    INDICATOR_CANDLE_DURATION: str = os.getenv("INDICATOR_CANDLE_DURATION", "20 D")

    # Largest position as a multiple of account value. A tight breakout-candle
    # stop at 1% risk can ask for more shares than the account's buying power
    # (IB then rejects the order); the size is cut to this instead. 0 disables.
    MAX_POSITION_NOTIONAL_MULT: float = float(os.getenv("MAX_POSITION_NOTIONAL_MULT", "2.0"))

    # Polling intervals
    PRICE_POLL_INTERVAL: int = int(os.getenv("PRICE_POLL_INTERVAL", "10"))  # seconds

    # Order handling: how long to wait for a market order to fill before the
    # entry bracket is cancelled / the close is reported as not done.
    ENTRY_FILL_TIMEOUT: float = float(os.getenv("ENTRY_FILL_TIMEOUT", "30"))
    EXIT_FILL_TIMEOUT: float = float(os.getenv("EXIT_FILL_TIMEOUT", "30"))

    # Data freshness: a completed 5-min bar should be seen within seconds of
    # its close. Without a real-time market-data subscription IB serves bars
    # ~15 minutes late; signals from those are worthless, so candles older
    # than this (seconds past their close, during the session) are ignored.
    # 0 disables the check.
    DATA_MAX_LAG_SECONDS: float = float(os.getenv("DATA_MAX_LAG_SECONDS", "180"))
    CANDLE_GRANULARITY: str = "5 mins"  # ib_insync bar size

    # IBKR connection configuration
    IBKR_HOST: str = os.getenv("IBKR_HOST", "127.0.0.1")
    IBKR_PORT: int = int(os.getenv("IBKR_PORT", "4002"))  # 4002=GW paper, 4001=GW live, 7497=TWS paper, 7496=TWS live
    IBKR_CLIENT_ID: int = int(os.getenv("IBKR_CLIENT_ID", "1"))

    @classmethod
    def validate(cls) -> list[str]:
        """Validate configuration and return list of errors."""
        errors = []

        if cls.RISK_PER_TRADE <= 0 or cls.RISK_PER_TRADE > 0.1:
            errors.append(f"RISK_PER_TRADE must be between 0 and 0.1, got: {cls.RISK_PER_TRADE}")
        if cls.RR_TARGET <= 0:
            errors.append(f"RR_TARGET must be positive, got: {cls.RR_TARGET}")
        if cls.STOP_MODE not in ("atr", "candle"):
            errors.append(f"STOP_MODE must be 'atr' or 'candle', got: {cls.STOP_MODE}")
        if cls.ATR_STOP_MULT <= 0:
            errors.append(f"ATR_STOP_MULT must be positive, got: {cls.ATR_STOP_MULT}")
        if cls.IBKR_PORT not in (7496, 7497, 4001, 4002):
            errors.append(f"IBKR_PORT should be 7496/7497 (TWS) or 4001/4002 (Gateway), got: {cls.IBKR_PORT}")
        if cls.MAX_POSITION_NOTIONAL_MULT < 0:
            errors.append(f"MAX_POSITION_NOTIONAL_MULT must be >= 0, got: {cls.MAX_POSITION_NOTIONAL_MULT}")
        if not INSTRUMENTS:
            errors.append("INSTRUMENTS is empty")
        for inst in INSTRUMENTS:
            if inst not in INSTRUMENT_CONFIG:
                errors.append(f"Unknown instrument in INSTRUMENTS: {inst}")
        if len(set(INSTRUMENTS)) != len(INSTRUMENTS):
            errors.append(f"Duplicate instrument in INSTRUMENTS: {INSTRUMENTS}")

        return errors


@dataclass(frozen=True)
class StrategyRules:
    """The rule set one instrument trades."""
    name: str
    rr_target: float
    max_trades_per_session: int
    stop_mode: str            # 'atr' or 'candle'
    atr_stop_mult: float
    htf_align: bool
    first_breakout_only: bool

    def describe(self) -> str:
        stop = (f"{self.atr_stop_mult}xATR stop" if self.stop_mode == "atr"
                else "breakout-candle stop")
        return (
            f"{self.name}: {stop}, RR {self.rr_target}, "
            f"max {self.max_trades_per_session} trade(s)/session, "
            f"HTF filter {'on' if self.htf_align else 'off'}, "
            f"{'first breakout only' if self.first_breakout_only else 'any breakout'}"
        )


# Original M5 rules (AGENTS.md "Strategy rules"): breakout-candle stop, 5:1,
# one trade per session, no HTF filter. Fixed here, not env-driven, so the
# droplet .env (which pins Config A for TSLA) cannot turn them into a hybrid.
ORIGINAL_RULES = StrategyRules(
    name="original",
    rr_target=5.0,
    max_trades_per_session=1,
    stop_mode="candle",
    atr_stop_mult=1.5,
    htf_align=False,
    first_breakout_only=False,
)

# Instruments that do NOT use the env-driven default (Config A).
INSTRUMENT_RULES = {
    "SPCX": ORIGINAL_RULES,
}


def rules_for(instrument: str) -> StrategyRules:
    """Rule set for an instrument: its override, else the env-driven default."""
    override = INSTRUMENT_RULES.get(instrument)
    if override is not None:
        return override
    return StrategyRules(
        name="config-a (env)",
        rr_target=TradingConfig.RR_TARGET,
        max_trades_per_session=TradingConfig.MAX_TRADES_PER_SESSION,
        stop_mode=TradingConfig.STOP_MODE,
        atr_stop_mult=TradingConfig.ATR_STOP_MULT,
        htf_align=TradingConfig.HTF_ALIGN,
        first_breakout_only=TradingConfig.FIRST_BREAKOUT_ONLY,
    )


# Logging configuration
LOG_DIR = os.getenv("LOG_DIR", "logs")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
DB_PATH = os.getenv("DB_PATH", "ibkr_trades.db")


# Timezone
TIMEZONE = "America/New_York"
