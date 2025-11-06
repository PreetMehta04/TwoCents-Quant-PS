"""
Alpha 2: Multi-Timeframe Breakout Strategy
Volume-confirmed breakouts with higher timeframe trend filtering

Strategy:
1. Detect breakout on 1-minute chart (price > recent high)
2. Confirm with volume spike (volume > average * multiplier)
3. Check 15-minute trend alignment (price above 15min EMA)
4. Enter long on confirmed breakout
5. Exit on ATR-based stop loss or profit target
"""

import numpy as np
import pandas as pd
from typing import Dict
from collections import defaultdict

from .base_strategy import BaseStrategy, IndicatorMixin
from ..backtest.event_engine import BarEvent


class BreakoutStrategy(BaseStrategy, IndicatorMixin):
    """
    Multi-Timeframe Breakout with Volume Confirmation
    """
    
    def __init__(self, strategy_id: str, event_engine, data_handler, config: Dict):
        super().__init__(strategy_id, event_engine, data_handler, config)
        
        # Strategy parameters
        self.breakout_period = self.params.get('breakout_period', 20)  # bars for high/low
        self.breakout_threshold = self.params.get('breakout_threshold', 1.5)  # % above high
        self.volume_multiplier = self.params.get('volume_multiplier', 2.0)
        self.atr_period = self.params.get('atr_period', 14)
        self.atr_stop_multiplier = self.params.get('atr_stop_multiplier', 2.0)
        self.atr_target_multiplier = self.params.get('atr_target_multiplier', 3.0)
        
        # Multi-timeframe setup
        self.timeframes = config.get('timeframe', ['1m', '15m'])
        if isinstance(self.timeframes, str):
            self.timeframes = [self.timeframes]
        
        self.fast_tf = self.timeframes[0] if len(self.timeframes) > 0 else '1m'
        self.slow_tf = self.timeframes[1] if len(self.timeframes) > 1 else '15m'
        
        # Indicator storage per symbol
        self.indicators_per_symbol = defaultdict(lambda: {
            'breakout_level': 0,
            'breakdown_level': 0,
            'avg_volume': 0,
            'atr': 0,
            'slow_ema': 0,
            'slow_trend': 'NEUTRAL'
        })
        
        # Position tracking per symbol
        self.positions_state = defaultdict(lambda: {
            'in_position': False,
            'entry_price': 0,
            'stop_loss': 0,
            'take_profit': 0,
            'bars_in_trade': 0
        })
    
    def calculate_indicators(self, event: BarEvent):
        """Calculate breakout levels, volume, and trend indicators"""
        symbol = event.symbol
        
        # Get historical bars for fast timeframe
        if event.timeframe == self.fast_tf:
            df_fast = self.get_historical_bars(symbol, n=self.breakout_period + self.atr_period)
            
            if len(df_fast) < self.breakout_period:
                return
            
            indicators = self.indicators_per_symbol[symbol]
            
            # Calculate breakout levels
            recent_high = df_fast['high'].iloc[-self.breakout_period:].max()
            recent_low = df_fast['low'].iloc[-self.breakout_period:].min()
            
            indicators['breakout_level'] = recent_high * (1 + self.breakout_threshold / 100)
            indicators['breakdown_level'] = recent_low * (1 - self.breakout_threshold / 100)
            
            # Average volume
            indicators['avg_volume'] = df_fast['volume'].iloc[-self.breakout_period:].mean()
            
            # ATR for stops
            if len(df_fast) >= self.atr_period:
                indicators['atr'] = self.atr(
                    df_fast['high'],
                    df_fast['low'],
                    df_fast['close'],
                    self.atr_period
                ).iloc[-1]
        
        # Get slow timeframe for trend
        elif event.timeframe == self.slow_tf:
            df_slow = self.get_historical_bars(symbol, n=50)
            
            if len(df_slow) < 20:
                return
            
            indicators = self.indicators_per_symbol[symbol]
            
            # Calculate EMA for trend
            indicators['slow_ema'] = self.ema(df_slow['close'], 20).iloc[-1]
            
            # Determine trend
            current_price = df_slow['close'].iloc[-1]
            if current_price > indicators['slow_ema'] * 1.01:  # 1% above EMA
                indicators['slow_trend'] = 'UP'
            elif current_price < indicators['slow_ema'] * 0.99:  # 1% below EMA
                indicators['slow_trend'] = 'DOWN'
            else:
                indicators['slow_trend'] = 'NEUTRAL'
    
    def generate_signals(self, event: BarEvent):
        """Generate breakout signals"""
        # Only trade on fast timeframe
        if event.timeframe != self.fast_tf:
            return
        
        symbol = event.symbol
        indicators = self.indicators_per_symbol[symbol]
        position_state = self.positions_state[symbol]
        
        # Check if we have all required indicators
        if indicators['breakout_level'] == 0 or indicators['atr'] == 0:
            return
        
        current_price = event.close
        current_volume = event.volume
        
        # Entry logic
        if not position_state['in_position']:
            # Long breakout
            if (current_price > indicators['breakout_level'] and
                current_volume > indicators['avg_volume'] * self.volume_multiplier and
                indicators['slow_trend'] == 'UP'):
                
                # Enter long
                entry_price = current_price
                stop_loss = entry_price - indicators['atr'] * self.atr_stop_multiplier
                take_profit = entry_price + indicators['atr'] * self.atr_target_multiplier
                
                position_state['in_position'] = True
                position_state['entry_price'] = entry_price
                position_state['stop_loss'] = stop_loss
                position_state['take_profit'] = take_profit
                position_state['bars_in_trade'] = 0
                
                self.emit_signal(
                    symbol=symbol,
                    direction='LONG',
                    strength=1.0,
                    target_quantity=1.0,
                    timestamp=event.timestamp,
                    current_price=current_price
                )
            
            # Short breakdown (optional - mirror logic)
            elif (current_price < indicators['breakdown_level'] and
                  current_volume > indicators['avg_volume'] * self.volume_multiplier and
                  indicators['slow_trend'] == 'DOWN'):
                
                entry_price = current_price
                stop_loss = entry_price + indicators['atr'] * self.atr_stop_multiplier
                take_profit = entry_price - indicators['atr'] * self.atr_target_multiplier
                
                position_state['in_position'] = True
                position_state['entry_price'] = entry_price
                position_state['stop_loss'] = stop_loss
                position_state['take_profit'] = take_profit
                position_state['bars_in_trade'] = 0
                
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
            position_state['bars_in_trade'] += 1
            
            # Determine if long or short based on entry
            is_long = current_price > position_state['entry_price']
            
            # Stop loss hit
            if is_long and current_price <= position_state['stop_loss']:
                self._exit_position(symbol, event.timestamp, current_price, reason='STOP_LOSS')
            
            elif not is_long and current_price >= position_state['stop_loss']:
                self._exit_position(symbol, event.timestamp, current_price, reason='STOP_LOSS')
            
            # Take profit hit
            elif is_long and current_price >= position_state['take_profit']:
                self._exit_position(symbol, event.timestamp, current_price, reason='TAKE_PROFIT')
            
            elif not is_long and current_price <= position_state['take_profit']:
                self._exit_position(symbol, event.timestamp, current_price, reason='TAKE_PROFIT')
            
            # Time-based exit (max bars in trade)
            elif position_state['bars_in_trade'] > 100:
                self._exit_position(symbol, event.timestamp, current_price, reason='TIME_EXIT')
            
            # Trend reversal exit
            elif is_long and indicators['slow_trend'] == 'DOWN':
                self._exit_position(symbol, event.timestamp, current_price, reason='TREND_REVERSAL')
            
            elif not is_long and indicators['slow_trend'] == 'UP':
                self._exit_position(symbol, event.timestamp, current_price, reason='TREND_REVERSAL')
    
    def _exit_position(self, symbol: str, timestamp, current_price: float, reason: str = ''):
        """Exit position for given symbol"""
        position_state = self.positions_state[symbol]
        position_state['in_position'] = False
        
        # Log exit reason
        self.trades.append({
            'timestamp': timestamp,
            'symbol': symbol,
            'exit_reason': reason,
            'entry_price': position_state['entry_price'],
            'exit_price': current_price,
            'bars_held': position_state['bars_in_trade']
        })
        
        self.emit_signal(
            symbol=symbol,
            direction='FLAT',
            strength=0.0,
            target_quantity=0.0,
            timestamp=timestamp,
            current_price=current_price
        )
    
    def get_performance(self) -> Dict:
        """Extended performance metrics"""
        base_perf = super().get_performance()
        
        # Add breakout-specific metrics
        if self.trades:
            wins = sum(1 for t in self.trades if t['exit_price'] > t['entry_price'])
            win_rate = wins / len(self.trades) * 100
            
            avg_bars_held = np.mean([t['bars_held'] for t in self.trades])
            
            exit_reasons = {}
            for t in self.trades:
                reason = t['exit_reason']
                exit_reasons[reason] = exit_reasons.get(reason, 0) + 1
            
            base_perf.update({
                'win_rate': win_rate,
                'avg_bars_held': avg_bars_held,
                'exit_reasons': exit_reasons
            })
        
        return base_perf