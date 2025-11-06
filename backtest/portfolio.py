"""
Portfolio Manager
Manages positions, risk, and P&L across all strategies
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from collections import defaultdict

from .event_engine import (EventEngine, SignalEvent, FillEvent, 
                           OrderEvent, EventType, Event)


@dataclass
class Position:
    """Represents a position in a symbol"""
    symbol: str
    broker: str
    strategy_id: str
    quantity: float = 0.0  # positive = long, negative = short
    average_price: float = 0.0
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    last_price: float = 0.0
    
    @property
    def market_value(self) -> float:
        return self.quantity * self.last_price
    
    @property
    def total_pnl(self) -> float:
        return self.realized_pnl + self.unrealized_pnl
    
    def update_price(self, price: float):
        """Update unrealized P&L with new price"""
        self.last_price = price
        if self.quantity != 0:
            self.unrealized_pnl = (price - self.average_price) * self.quantity
    
    def update_fill(self, side: str, quantity: float, price: float, commission: float):
        """Update position with new fill"""
        if side == 'BUY':
            new_quantity = self.quantity + quantity
        else:  # SELL
            new_quantity = self.quantity - quantity
        
        # Calculate realized P&L if closing position
        if (self.quantity > 0 and side == 'SELL') or (self.quantity < 0 and side == 'BUY'):
            closed_quantity = min(abs(self.quantity), quantity)
            if side == 'SELL':
                self.realized_pnl += (price - self.average_price) * closed_quantity - commission
            else:
                self.realized_pnl += (self.average_price - price) * closed_quantity - commission
        
        # Update average price if adding to position
        if (self.quantity > 0 and side == 'BUY') or (self.quantity < 0 and side == 'SELL'):
            total_cost = self.quantity * self.average_price + quantity * price
            self.average_price = total_cost / new_quantity if new_quantity != 0 else 0
        
        self.quantity = new_quantity
        self.last_price = price
        self.unrealized_pnl = (price - self.average_price) * self.quantity if self.quantity != 0 else 0


class Portfolio:
    """
    Multi-strategy portfolio manager
    Tracks positions, risk, and performance across all alphas
    """
    
    def __init__(self, event_engine: EventEngine, initial_capital: float, config: Dict):
        self.event_engine = event_engine
        self.initial_capital = initial_capital
        self.config = config
        
        # Current state
        self.cash = initial_capital
        self.positions: Dict[tuple, Position] = {}  # {(broker, symbol, strategy): Position}
        
        # Performance tracking
        self.equity_curve = []
        self.trade_log = []
        self.portfolio_value_history = []
        
        # Risk limits
        self.max_position_size = config.get('portfolio', {}).get('max_position_size', 0.2)
        self.max_leverage = config.get('portfolio', {}).get('max_leverage', 1.0)
        
        # Register event handlers
        event_engine.register_handler(EventType.SIGNAL, self.on_signal)
        event_engine.register_handler(EventType.FILL, self.on_fill)
        event_engine.register_handler(EventType.BAR, self.on_market_data)
    
    def on_signal(self, event: SignalEvent):
        """
        Process trading signal from strategy
        Generate orders based on risk management rules
        """
        symbol = event.symbol
        strategy_id = event.strategy_id
        broker = event.data.get('broker', '')
        
        # Get current position
        position_key = (broker, symbol, strategy_id)
        position = self.positions.get(position_key)
        
        # Calculate target position size
        portfolio_value = self.get_portfolio_value()
        max_position_value = portfolio_value * self.max_position_size
        
        # Get current price (from latest market data)
        # In production, this would come from data handler
        current_price = event.data.get('current_price', 100.0)
        
        # Determine order quantity
        if event.direction == 'LONG':
            target_shares = max_position_value / current_price
            current_shares = position.quantity if position else 0
            order_quantity = target_shares - current_shares
            
            if order_quantity > 0:
                self._generate_order(strategy_id, symbol, broker, 'BUY', 
                                   order_quantity, event.timestamp)
        
        elif event.direction == 'SHORT':
            target_shares = -max_position_value / current_price
            current_shares = position.quantity if position else 0
            order_quantity = abs(target_shares - current_shares)
            
            if order_quantity > 0:
                self._generate_order(strategy_id, symbol, broker, 'SELL', 
                                   order_quantity, event.timestamp)
        
        elif event.direction == 'FLAT':
            if position and position.quantity != 0:
                # Close position
                side = 'SELL' if position.quantity > 0 else 'BUY'
                self._generate_order(strategy_id, symbol, broker, side, 
                                   abs(position.quantity), event.timestamp)
    
    def on_fill(self, event: FillEvent):
        """Process order fill and update positions"""
        position_key = (event.broker, event.symbol, event.strategy_id)
        
        # Get or create position
        if position_key not in self.positions:
            self.positions[position_key] = Position(
                symbol=event.symbol,
                broker=event.broker,
                strategy_id=event.strategy_id
            )
        
        position = self.positions[position_key]
        
        # Update position
        position.update_fill(event.side, event.quantity, event.fill_price, event.commission)
        
        # Update cash
        if event.side == 'BUY':
            self.cash -= (event.quantity * event.fill_price + event.commission)
        else:
            self.cash += (event.quantity * event.fill_price - event.commission)
        
        # Log trade
        trade = {
            'timestamp': event.timestamp,
            'strategy_id': event.strategy_id,
            'symbol': event.symbol,
            'broker': event.broker,
            'side': event.side,
            'quantity': event.quantity,
            'price': event.fill_price,
            'commission': event.commission,
            'pnl': position.realized_pnl
        }
        self.trade_log.append(trade)
        
        # Remove position if flat
        if position.quantity == 0:
            del self.positions[position_key]
    
    def on_market_data(self, event):
        """Update position values with new market data"""
        symbol = event.data.get('symbol')
        broker = event.data.get('broker')
        close_price = event.data.get('close', event.data.get('last', 0))
        
        if close_price == 0:
            return
        
        # Update all positions for this symbol
        for (pos_broker, pos_symbol, strategy), position in self.positions.items():
            if pos_broker == broker and pos_symbol == symbol:
                position.update_price(close_price)
        
        # Track portfolio value
        portfolio_value = self.get_portfolio_value()
        self.equity_curve.append({
            'timestamp': event.timestamp,
            'portfolio_value': portfolio_value,
            'cash': self.cash,
            'positions_value': portfolio_value - self.cash
        })
    
    def _generate_order(self, strategy_id: str, symbol: str, broker: str,
                       side: str, quantity: float, timestamp: datetime):
        """Generate order event and send to execution"""
        order = OrderEvent(
            timestamp=timestamp,
            strategy_id=strategy_id,
            symbol=symbol,
            broker=broker,
            order_type='MARKET',
            side=side,
            quantity=quantity
        )
        
        self.event_engine.put_event(order)
    
    def get_portfolio_value(self) -> float:
        """Calculate total portfolio value"""
        positions_value = sum(pos.market_value for pos in self.positions.values())
        return self.cash + positions_value
    
    def get_portfolio_stats(self) -> Dict:
        """Get portfolio statistics"""
        total_pnl = sum(pos.total_pnl for pos in self.positions.values())
        
        return {
            'initial_capital': self.initial_capital,
            'current_value': self.get_portfolio_value(),
            'cash': self.cash,
            'total_pnl': total_pnl,
            'return_pct': (self.get_portfolio_value() - self.initial_capital) / self.initial_capital * 100,
            'num_positions': len(self.positions),
            'num_trades': len(self.trade_log)
        }
    
    def get_strategy_stats(self) -> Dict[str, Dict]:
        """Get per-strategy statistics"""
        strategy_stats = defaultdict(lambda: {'pnl': 0, 'trades': 0, 'positions': 0})
        
        for trade in self.trade_log:
            strategy_id = trade['strategy_id']
            strategy_stats[strategy_id]['trades'] += 1
            strategy_stats[strategy_id]['pnl'] += trade.get('pnl', 0)
        
        for (broker, symbol, strategy_id), position in self.positions.items():
            strategy_stats[strategy_id]['positions'] += 1
            strategy_stats[strategy_id]['pnl'] += position.unrealized_pnl
        
        return dict(strategy_stats)
    
    def get_equity_curve_df(self) -> pd.DataFrame:
        """Get equity curve as DataFrame"""
        return pd.DataFrame(self.equity_curve)
    
    def get_trade_log_df(self) -> pd.DataFrame:
        """Get trade log as DataFrame"""
        return pd.DataFrame(self.trade_log)
    
    def reset(self):
        """Reset portfolio to initial state"""
        self.cash = self.initial_capital
        self.positions.clear()
        self.equity_curve.clear()
        self.trade_log.clear()