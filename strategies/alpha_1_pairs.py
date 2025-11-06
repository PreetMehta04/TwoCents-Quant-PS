"""
Alpha 1: Statistical Pairs Trading
Cointegration-based pairs trading with dynamic hedge ratios

Strategy:
1. Test for cointegration between two assets (e.g., BTC/ETH)
2. Calculate z-score of spread
3. Enter when z-score exceeds threshold
4. Exit when z-score reverts to mean
5. Use Kalman filter for dynamic hedge ratio (optional advanced feature)
"""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import coint
from typing import Dict, Tuple

from .base_strategy import BaseStrategy, IndicatorMixin
from ..backtest.event_engine import BarEvent


class PairsTradingStrategy(BaseStrategy, IndicatorMixin):
    """
    Statistical Pairs Trading Strategy
    Trades the mean-reversion of a cointegrated pair
    """
    
    def __init__(self, strategy_id: str, event_engine, data_handler, config: Dict):
        super().__init__(strategy_id, event_engine, data_handler, config)
        
        # Pairs trading specific parameters
        self.lookback_period = self.params.get('lookback_period', 30)
        self.z_score_entry = self.params.get('z_score_entry', 2.0)
        self.z_score_exit = self.params.get('z_score_exit', 0.5)
        self.half_life = self.params.get('half_life', 20)
        
        # Pairs setup
        if len(self.symbols) != 2:
            raise ValueError("Pairs trading requires exactly 2 symbols")
        
        self.symbol_a = self.symbols[0]
        self.symbol_b = self.symbols[1]
        
        # State
        self.hedge_ratio = 1.0
        self.spread_mean = 0.0
        self.spread_std = 1.0
        self.current_z_score = 0.0
        
        # Price history for cointegration test
        self.price_history_a = []
        self.price_history_b = []
        
        # Position state
        self.in_position = False
        self.position_side = None  # 'LONG' or 'SHORT'
    
    def calculate_indicators(self, event: BarEvent):
        """Calculate spread and z-score"""
        # Update price history
        if event.symbol == self.symbol_a:
            self.price_history_a.append((event.timestamp, event.close))
        elif event.symbol == self.symbol_b:
            self.price_history_b.append((event.timestamp, event.close))
        
        # Keep only lookback period
        max_history = self.lookback_period + 50  # Extra buffer for calculations
        self.price_history_a = self.price_history_a[-max_history:]
        self.price_history_b = self.price_history_b[-max_history:]
        
        # Need data from both symbols
        if len(self.price_history_a) < self.lookback_period or \
           len(self.price_history_b) < self.lookback_period:
            return
        
        # Align timestamps and create series
        df_a = pd.DataFrame(self.price_history_a, columns=['timestamp', 'price_a']).set_index('timestamp')
        df_b = pd.DataFrame(self.price_history_b, columns=['timestamp', 'price_b']).set_index('timestamp')
        
        # Merge on timestamp
        df = df_a.join(df_b, how='inner')
        
        if len(df) < self.lookback_period:
            return
        
        # Get recent data for calculations
        recent_data = df.tail(self.lookback_period)
        
        # Calculate hedge ratio (beta from regression)
        self.hedge_ratio = self._calculate_hedge_ratio(
            recent_data['price_a'].values,
            recent_data['price_b'].values
        )
        
        # Calculate spread
        spread = recent_data['price_a'] - self.hedge_ratio * recent_data['price_b']
        
        # Calculate spread statistics
        self.spread_mean = spread.mean()
        self.spread_std = spread.std()
        
        # Calculate current z-score
        current_spread = recent_data['price_a'].iloc[-1] - self.hedge_ratio * recent_data['price_b'].iloc[-1]
        self.current_z_score = (current_spread - self.spread_mean) / self.spread_std if self.spread_std > 0 else 0
        
        # Store in indicators dict
        self.indicators['hedge_ratio'] = self.hedge_ratio
        self.indicators['z_score'] = self.current_z_score
        self.indicators['spread'] = current_spread
    
    def generate_signals(self, event: BarEvent):
        """Generate pairs trading signals based on z-score"""
        # Need both prices
        if not self.price_history_a or not self.price_history_b:
            return
        
        if self.spread_std == 0:
            return
        
        z = self.current_z_score
        
        # Get current prices
        current_price_a = self.price_history_a[-1][1]
        current_price_b = self.price_history_b[-1][1]
        
        # Entry signals
        if not self.in_position:
            # Z-score is too high (spread is too wide) -> SHORT the spread
            # Short symbol A, Long symbol B
            if z > self.z_score_entry:
                self._enter_position('SHORT', event.timestamp, current_price_a, current_price_b)
            
            # Z-score is too low (spread is too negative) -> LONG the spread
            # Long symbol A, Short symbol B
            elif z < -self.z_score_entry:
                self._enter_position('LONG', event.timestamp, current_price_a, current_price_b)
        
        # Exit signals
        else:
            # Exit when z-score reverts to mean
            if self.position_side == 'LONG' and z > -self.z_score_exit:
                self._exit_position(event.timestamp, current_price_a, current_price_b)
            
            elif self.position_side == 'SHORT' and z < self.z_score_exit:
                self._exit_position(event.timestamp, current_price_a, current_price_b)
            
            # Stop loss: exit if z-score moves further against us
            elif abs(z) > self.z_score_entry * 1.5:
                self._exit_position(event.timestamp, current_price_a, current_price_b)
    
    def _enter_position(self, side: str, timestamp, price_a: float, price_b: float):
        """Enter pairs position"""
        self.in_position = True
        self.position_side = side
        
        # Calculate position sizes (dollar-neutral)
        # If shorting spread: short A, long B
        # If longing spread: long A, short B
        
        if side == 'LONG':
            # Long spread: Buy A, Sell B
            self.emit_signal(
                symbol=self.symbol_a,
                direction='LONG',
                strength=1.0,
                target_quantity=1.0,  # Will be calculated by portfolio manager
                timestamp=timestamp,
                current_price=price_a
            )
            
            self.emit_signal(
                symbol=self.symbol_b,
                direction='SHORT',
                strength=1.0,
                target_quantity=self.hedge_ratio,
                timestamp=timestamp,
                current_price=price_b
            )
        
        else:  # SHORT
            # Short spread: Sell A, Buy B
            self.emit_signal(
                symbol=self.symbol_a,
                direction='SHORT',
                strength=1.0,
                target_quantity=1.0,
                timestamp=timestamp,
                current_price=price_a
            )
            
            self.emit_signal(
                symbol=self.symbol_b,
                direction='LONG',
                strength=1.0,
                target_quantity=self.hedge_ratio,
                timestamp=timestamp,
                current_price=price_b
            )
    
    def _exit_position(self, timestamp, price_a: float, price_b: float):
        """Exit pairs position"""
        self.in_position = False
        self.position_side = None
        
        # Flatten both legs
        self.emit_signal(
            symbol=self.symbol_a,
            direction='FLAT',
            strength=0.0,
            target_quantity=0.0,
            timestamp=timestamp,
            current_price=price_a
        )
        
        self.emit_signal(
            symbol=self.symbol_b,
            direction='FLAT',
            strength=0.0,
            target_quantity=0.0,
            timestamp=timestamp,
            current_price=price_b
        )
    
    def _calculate_hedge_ratio(self, y: np.ndarray, x: np.ndarray) -> float:
        """
        Calculate hedge ratio using linear regression
        y = alpha + beta * x + epsilon
        Returns beta (hedge ratio)
        """
        # Add constant for regression
        X = np.vstack([np.ones(len(x)), x]).T
        
        # OLS regression
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        
        return beta[1]  # Return slope (hedge ratio)
    
    def check_cointegration(self) -> Tuple[bool, float]:
        """
        Test for cointegration between the two series
        Returns (is_cointegrated, p_value)
        """
        if len(self.price_history_a) < 30 or len(self.price_history_b) < 30:
            return False, 1.0
        
        prices_a = np.array([p[1] for p in self.price_history_a[-60:]])
        prices_b = np.array([p[1] for p in self.price_history_b[-60:]])
        
        # Engle-Granger cointegration test
        score, pvalue, _ = coint(prices_a, prices_b)
        
        # Typically use 5% significance level
        is_cointegrated = pvalue < 0.05
        
        return is_cointegrated, pvalue
    
    def calculate_half_life(self) -> float:
        """
        Calculate half-life of mean reversion
        Used for optimal holding period
        """
        if len(self.price_history_a) < 30:
            return self.half_life
        
        # Get recent spread
        df_a = pd.DataFrame(self.price_history_a, columns=['timestamp', 'price_a']).set_index('timestamp')
        df_b = pd.DataFrame(self.price_history_b, columns=['timestamp', 'price_b']).set_index('timestamp')
        df = df_a.join(df_b, how='inner').tail(60)
        
        spread = df['price_a'] - self.hedge_ratio * df['price_b']
        spread_lag = spread.shift(1)
        spread_diff = spread - spread_lag
        
        # Fit AR(1) model: spread_diff = lambda * spread_lag + epsilon
        spread_lag = spread_lag.dropna()
        spread_diff = spread_diff.dropna()
        
        if len(spread_lag) < 2:
            return self.half_life
        
        lambda_coef = np.polyfit(spread_lag, spread_diff, 1)[0]
        
        if lambda_coef >= 0:
            return self.half_life
        
        half_life = -np.log(2) / lambda_coef
        
        return max(1, min(half_life, 100))  # Cap between 1 and 100