"""
Alpha 3: Multi-Timeframe Mean Reversion
RSI + Bollinger Bands with higher timeframe trend filter

Strategy:
1. 5-minute RSI oversold/overbought detection
2. Bollinger Band squeeze/expansion
3. 1-hour trend confirmation (only trade with trend)
4. Mean reversion entries on short timeframe
5. Exit on opposite signal or profit target
"""

import numpy as np
import pandas as pd
from typing import Dict
from collections import defaultdict

from .base_strategy import BaseStrategy, IndicatorMixin
from ..backtest.event_engine import BarEvent


class MTFMeanReversionStrategy(BaseStrategy, IndicatorMixin):
    """Multi-Timeframe Mean Reversion Strategy"""
    
    def __init__(self, strategy_id: str, event_engine, data_handler, config: Dict):
        super().__init__(strategy_id, event_engine, data_handler, config)
        
        # Parameters
        self.rsi_period = self.params.get('rsi_period', 14)
        self.rsi_oversold = self.params.get('rsi_oversold', 30)
        self.rsi_overbought = self.params.get('rsi_overbought', 70)
        self.bb_period = self.params.get('bb_period', 20)
        self.bb_std = self.params.get('bb_std', 2.0)
        
        # Multi-timeframe
        self.timeframes = config.get('timeframe', ['5m', '1h'])
        if isinstance(self.timeframes, str):
            self.timeframes = [self.timeframes]
        
        self.fast_tf = self.timeframes[0]
        self.slow_tf = self.timeframes[1] if len(self.timeframes) > 1 else '1h'
        
        # State per symbol
        self.indicators_per_symbol = defaultdict(lambda: {
            'rsi': 50,
            'bb_upper': 0,
            'bb_middle': 0,
            'bb_lower': 0,
            'bb_width': 0,
            'slow_trend': 'NEUTRAL',
            'slow_sma': 0
        })
        
        self.positions_state = defaultdict(lambda: {
            'in_position': False,
            'entry_price': 0,
            'position_type': None  # 'LONG' or 'SHORT'
        })
    
    def calculate_indicators(self, event: BarEvent):
        """Calculate RSI, Bollinger Bands, and trend"""
        symbol = event.symbol
        indicators = self.indicators_per_symbol[symbol]
        
        # Fast timeframe indicators
        if event.timeframe == self.fast_tf:
            df = self.get_historical_bars(symbol, n=max(self.rsi_period, self.bb_period) + 10)
            
            if len(df) < max(self.rsi_period, self.bb_period):
                return
            
            # RSI
            indicators['rsi'] = self.rsi(df['close'], self.rsi_period).iloc[-1]
            
            # Bollinger Bands
            upper, middle, lower = self.bollinger_bands(df['close'], self.bb_period, self.bb_std)
            indicators['bb_upper'] = upper.iloc[-1]
            indicators['bb_middle'] = middle.iloc[-1]
            indicators['bb_lower'] = lower.iloc[-1]
            indicators['bb_width'] = (upper.iloc[-1] - lower.iloc[-1]) / middle.iloc[-1]
        
        # Slow timeframe trend
        elif event.timeframe == self.slow_tf:
            df = self.get_historical_bars(symbol, n=50)
            
            if len(df) < 20:
                return
            
            # Simple trend using SMA
            indicators['slow_sma'] = self.sma(df['close'], 20).iloc[-1]
            
            current_price = df['close'].iloc[-1]
            if current_price > indicators['slow_sma'] * 1.02:
                indicators['slow_trend'] = 'UP'
            elif current_price < indicators['slow_sma'] * 0.98:
                indicators['slow_trend'] = 'DOWN'
            else:
                indicators['slow_trend'] = 'NEUTRAL'
    
    def generate_signals(self, event: BarEvent):
        """Generate mean reversion signals"""
        if event.timeframe != self.fast_tf:
            return
        
        symbol = event.symbol
        indicators = self.indicators_per_symbol[symbol]
        position_state = self.positions_state[symbol]
        
        if indicators['bb_middle'] == 0:
            return
        
        current_price = event.close
        rsi = indicators['rsi']
        
        # Entry logic
        if not position_state['in_position']:
            # Long setup: Oversold RSI + price at lower BB + uptrend
            if (rsi < self.rsi_oversold and
                current_price <= indicators['bb_lower'] and
                indicators['slow_trend'] in ['UP', 'NEUTRAL']):
                
                position_state['in_position'] = True
                position_state['entry_price'] = current_price
                position_state['position_type'] = 'LONG'
                
                self.emit_signal(
                    symbol=symbol,
                    direction='LONG',
                    strength=1.0,
                    target_quantity=1.0,
                    timestamp=event.timestamp,
                    current_price=current_price
                )
            
            # Short setup: Overbought RSI + price at upper BB + downtrend
            elif (rsi > self.rsi_overbought and
                  current_price >= indicators['bb_upper'] and
                  indicators['slow_trend'] in ['DOWN', 'NEUTRAL']):
                
                position_state['in_position'] = True
                position_state['entry_price'] = current_price
                position_state['position_type'] = 'SHORT'
                
                self.emit_signal(
                    symbol=symbol,
                    direction='SHORT',
                    strength=1.0,
                    target_quantity=1.0,
                    timestamp=event.timestamp,
                    current_price=current_price
                )
        
        # Exit logic
        else:
            exit_signal = False
            
            if position_state['position_type'] == 'LONG':
                # Exit long: RSI overbought or price at middle/upper BB
                if rsi > 70 or current_price >= indicators['bb_middle']:
                    exit_signal = True
            
            elif position_state['position_type'] == 'SHORT':
                # Exit short: RSI oversold or price at middle/lower BB
                if rsi < 30 or current_price <= indicators['bb_middle']:
                    exit_signal = True
            
            if exit_signal:
                position_state['in_position'] = False
                position_state['position_type'] = None
                
                self.emit_signal(
                    symbol=symbol,
                    direction='FLAT',
                    strength=0.0,
                    target_quantity=0.0,
                    timestamp=event.timestamp,
                    current_price=current_price
                )