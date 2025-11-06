"""
Alpha 4: Cross-Asset Momentum
Alpha 5: Order Book Imbalance
"""

import numpy as np
import pandas as pd
from typing import Dict
from collections import defaultdict, deque

from .base_strategy import BaseStrategy, IndicatorMixin
from ..backtest.event_engine import BarEvent, OrderBookEvent


class MomentumStrategy(BaseStrategy, IndicatorMixin):
    """Alpha 4: Cross-Asset Momentum"""
    
    def __init__(self, strategy_id: str, event_engine, data_handler, config: Dict):
        super().__init__(strategy_id, event_engine, data_handler, config)
        
        self.momentum_period = self.params.get('momentum_period', 12)
        self.rebalance_period = self.params.get('rebalance_period', 24)
        
        self.price_history = defaultdict(list)
        self.last_rebalance = None
        self.current_positions = {}
    
    def calculate_indicators(self, event: BarEvent):
        """Calculate momentum scores"""
        symbol = event.symbol
        self.price_history[symbol].append((event.timestamp, event.close))
        self.price_history[symbol] = self.price_history[symbol][-self.momentum_period * 2:]
    
    def generate_signals(self, event: BarEvent):
        """Generate momentum signals"""
        # Rebalance check
        if self.last_rebalance and (event.timestamp - self.last_rebalance).total_seconds() / 3600 < self.rebalance_period:
            return
        
        # Calculate momentum for all symbols
        momentums = {}
        for symbol in self.symbols:
            if len(self.price_history[symbol]) < self.momentum_period:
                continue
            
            prices = [p[1] for p in self.price_history[symbol][-self.momentum_period:]]
            momentum = (prices[-1] - prices[0]) / prices[0]
            momentums[symbol] = momentum
        
        if not momentums:
            return
        
        # Rank symbols by momentum
        sorted_symbols = sorted(momentums.items(), key=lambda x: x[1], reverse=True)
        
        # Long top momentum
        if sorted_symbols[0][1] > 0:
            self.emit_signal(
                symbol=sorted_symbols[0][0],
                direction='LONG',
                strength=1.0,
                target_quantity=1.0,
                timestamp=event.timestamp,
                current_price=event.close
            )
        
        self.last_rebalance = event.timestamp


class OrderBookImbalanceStrategy(BaseStrategy):
    """Alpha 5: Order Book Imbalance Trading"""
    
    def __init__(self, strategy_id: str, event_engine, data_handler, config: Dict):
        super().__init__(strategy_id, event_engine, data_handler, config)
        
        self.imbalance_threshold = self.params.get('imbalance_threshold', 0.3)
        self.depth_levels = self.params.get('depth_levels', 10)
        self.time_horizon = self.params.get('time_horizon', 5)
        
        self.imbalance_history = defaultdict(lambda: deque(maxlen=20))
        self.in_position = defaultdict(bool)
    
    def on_orderbook(self, event: OrderBookEvent):
        """Process order book updates"""
        if event.symbol not in self.symbols or event.broker != self.broker:
            return
        
        # Calculate imbalance
        bids = event.bids[:self.depth_levels]
        asks = event.asks[:self.depth_levels]
        
        bid_volume = sum(size for price, size in bids)
        ask_volume = sum(size for price, size in asks)
        
        if bid_volume + ask_volume == 0:
            return
        
        imbalance = (bid_volume - ask_volume) / (bid_volume + ask_volume)
        
        self.imbalance_history[event.symbol].append({
            'timestamp': event.timestamp,
            'imbalance': imbalance,
            'bid_volume': bid_volume,
            'ask_volume': ask_volume
        })
        
        # Generate signal
        if not self.in_position[event.symbol]:
            if imbalance > self.imbalance_threshold:
                # Strong bid pressure -> expect price up
                self.emit_signal(
                    symbol=event.symbol,
                    direction='LONG',
                    strength=abs(imbalance),
                    target_quantity=1.0,
                    timestamp=event.timestamp,
                    current_price=(bids[0][0] + asks[0][0]) / 2 if bids and asks else 0
                )
                self.in_position[event.symbol] = True
            
            elif imbalance < -self.imbalance_threshold:
                # Strong ask pressure -> expect price down
                self.emit_signal(
                    symbol=event.symbol,
                    direction='SHORT',
                    strength=abs(imbalance),
                    target_quantity=1.0,
                    timestamp=event.timestamp,
                    current_price=(bids[0][0] + asks[0][0]) / 2 if bids and asks else 0
                )
                self.in_position[event.symbol] = True
        
        else:
            # Exit when imbalance normalizes
            if abs(imbalance) < 0.1:
                mid_price = (bids[0][0] + asks[0][0]) / 2 if bids and asks else 0
                self.emit_signal(
                    symbol=event.symbol,
                    direction='FLAT',
                    strength=0.0,
                    target_quantity=0.0,
                    timestamp=event.timestamp,
                    current_price=mid_price
                )
                self.in_position[event.symbol] = False