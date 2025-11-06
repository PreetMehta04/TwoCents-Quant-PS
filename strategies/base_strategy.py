"""
Base Strategy Class
All alpha strategies inherit from this
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional
import pandas as pd
import numpy as np

from ..backtest.event_engine import EventEngine, BarEvent, SignalEvent, EventType
from ..backtest.data_handler import DataHandler


class BaseStrategy(ABC):
    """
    Abstract base class for all trading strategies
    """
    
    def __init__(self, strategy_id: str, event_engine: EventEngine, 
                 data_handler: DataHandler, config: Dict):
        self.strategy_id = strategy_id
        self.event_engine = event_engine
        self.data_handler = data_handler
        self.config = config
        
        # Strategy parameters
        self.params = config.get('params', {})
        self.symbols = config.get('symbols', [])
        self.broker = config.get('broker', '')
        self.timeframe = config.get('timeframe', '1h')
        
        # State
        self.positions = {}  # {symbol: position_size}
        self.signals = []
        self.indicators = {}
        
        # Performance tracking
        self.trades = []
        self.pnl = 0.0
        
        # Register for market data events
        event_engine.register_handler(EventType.BAR, self.on_bar)
        event_engine.register_handler(EventType.TICK, self.on_tick)
        event_engine.register_handler(EventType.ORDERBOOK, self.on_orderbook)
    
    def on_bar(self, event: BarEvent):
        """Called when new bar data arrives"""
        # Filter for relevant symbols and broker
        if event.symbol not in self.symbols or event.broker != self.broker:
            return
        
        # Update indicators
        self.calculate_indicators(event)
        
        # Generate signals
        self.generate_signals(event)
    
    def on_tick(self, event):
        """Called when tick data arrives"""
        pass  # Override in subclass if needed
    
    def on_orderbook(self, event):
        """Called when orderbook update arrives"""
        pass  # Override in subclass if needed
    
    @abstractmethod
    def calculate_indicators(self, event: BarEvent):
        """Calculate technical indicators - must be implemented by subclass"""
        pass
    
    @abstractmethod
    def generate_signals(self, event: BarEvent):
        """Generate trading signals - must be implemented by subclass"""
        pass
    
    def emit_signal(self, symbol: str, direction: str, strength: float, 
                   target_quantity: float, timestamp, current_price: float):
        """
        Emit trading signal
        
        Args:
            symbol: Trading symbol
            direction: 'LONG', 'SHORT', or 'FLAT'
            strength: Signal strength (0-1)
            target_quantity: Target position size
            timestamp: Signal timestamp
            current_price: Current market price
        """
        signal = SignalEvent(
            timestamp=timestamp,
            strategy_id=self.strategy_id,
            symbol=symbol,
            direction=direction,
            strength=strength,
            target_quantity=target_quantity,
            metadata={'current_price': current_price, 'broker': self.broker}
        )
        
        signal.data['broker'] = self.broker
        signal.data['current_price'] = current_price
        
        self.signals.append(signal)
        self.event_engine.put_event(signal)
    
    def get_historical_bars(self, symbol: str, n: int = 100) -> pd.DataFrame:
        """Get historical bars for indicator calculation"""
        bars = self.data_handler.get_latest_bars(self.broker, symbol, self.timeframe, n)
        
        if not bars:
            return pd.DataFrame()
        
        df = pd.DataFrame([{
            'timestamp': bar.timestamp,
            'open': bar.open,
            'high': bar.high,
            'low': bar.low,
            'close': bar.close,
            'volume': bar.volume
        } for bar in bars])
        
        df.set_index('timestamp', inplace=True)
        return df
    
    def get_position(self, symbol: str) -> float:
        """Get current position for symbol"""
        return self.positions.get(symbol, 0.0)
    
    def set_position(self, symbol: str, quantity: float):
        """Update position (called by portfolio)"""
        self.positions[symbol] = quantity
    
    def get_performance(self) -> Dict:
        """Get strategy performance metrics"""
        return {
            'strategy_id': self.strategy_id,
            'num_signals': len(self.signals),
            'num_trades': len(self.trades),
            'pnl': self.pnl,
            'active_positions': len([p for p in self.positions.values() if p != 0])
        }


class IndicatorMixin:
    """Mixin class with common technical indicators"""
    
    @staticmethod
    def sma(series: pd.Series, period: int) -> pd.Series:
        """Simple Moving Average"""
        return series.rolling(window=period).mean()
    
    @staticmethod
    def ema(series: pd.Series, period: int) -> pd.Series:
        """Exponential Moving Average"""
        return series.ewm(span=period, adjust=False).mean()
    
    @staticmethod
    def rsi(series: pd.Series, period: int = 14) -> pd.Series:
        """Relative Strength Index"""
        delta = series.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))
    
    @staticmethod
    def bollinger_bands(series: pd.Series, period: int = 20, std: float = 2.0):
        """Bollinger Bands"""
        sma = series.rolling(window=period).mean()
        std_dev = series.rolling(window=period).std()
        upper = sma + (std_dev * std)
        lower = sma - (std_dev * std)
        return upper, sma, lower
    
    @staticmethod
    def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        """Average True Range"""
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(window=period).mean()
    
    @staticmethod
    def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
        """MACD"""
        ema_fast = series.ewm(span=fast, adjust=False).mean()
        ema_slow = series.ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line
        return macd_line, signal_line, histogram
    
    @staticmethod
    def stochastic(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14):
        """Stochastic Oscillator"""
        lowest_low = low.rolling(window=period).min()
        highest_high = high.rolling(window=period).max()
        k = 100 * (close - lowest_low) / (highest_high - lowest_low)
        d = k.rolling(window=3).mean()
        return k, d