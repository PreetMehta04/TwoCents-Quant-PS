"""
Execution Handler
Simulates order execution with realistic fills
Connects to broker APIs in live mode
"""

import numpy as np
from datetime import datetime
from typing import Dict, Optional

from .event_engine import EventEngine, OrderEvent, FillEvent, EventType


class ExecutionHandler:
    """
    Handles order execution
    - Backtest: Simulates fills with slippage/commission
    - Live: Routes orders to broker APIs
    """
    
    def __init__(self, event_engine: EventEngine, config: Dict, mode: str = 'backtest'):
        self.event_engine = event_engine
        self.config = config
        self.mode = mode  # 'backtest', 'sandbox', 'live'
        
        # Execution parameters
        self.commission_rate = config.get('backtest', {}).get('commission', 0.001)
        self.slippage_rate = config.get('backtest', {}).get('slippage', 0.0005)
        
        # Broker connections (for live/sandbox)
        self.broker_connections = {}
        
        # Fill log
        self.fill_log = []
        
        # Register handler
        event_engine.register_handler(EventType.ORDER, self.on_order)
    
    def on_order(self, event: OrderEvent):
        """Process incoming order"""
        if self.mode == 'backtest':
            self._execute_backtest(event)
        elif self.mode == 'sandbox':
            self._execute_sandbox(event)
        elif self.mode == 'live':
            self._execute_live(event)
    
    def _execute_backtest(self, order: OrderEvent):
        """
        Simulate order execution in backtest
        Applies slippage and commission models
        """
        # Get fill price with slippage
        fill_price = self._calculate_fill_price(order)
        
        # Calculate commission
        commission = order.quantity * fill_price * self.commission_rate
        
        # Create fill event
        fill = FillEvent(
            timestamp=order.timestamp,
            order_id=order.order_id,
            strategy_id=order.strategy_id,
            symbol=order.symbol,
            broker=order.broker,
            side=order.side,
            quantity=order.quantity,
            fill_price=fill_price,
            commission=commission
        )
        
        # Log fill
        self.fill_log.append(fill.to_dict())
        
        # Send fill event
        self.event_engine.put_event(fill)
    
    def _execute_sandbox(self, order: OrderEvent):
        """
        Execute order on sandbox/testnet
        Logs actual broker response
        """
        broker = order.broker
        
        try:
            # Route to appropriate broker
            if broker == 'binance':
                fill = self._execute_binance_sandbox(order)
            elif broker == 'ibkr':
                fill = self._execute_ibkr_paper(order)
            elif broker == 'zerodha':
                fill = self._execute_zerodha_sandbox(order)
            else:
                raise ValueError(f"Unknown broker: {broker}")
            
            # Log and send fill
            self.fill_log.append(fill.to_dict())
            self.event_engine.put_event(fill)
            
        except Exception as e:
            print(f"Order execution failed: {e}")
            # Could implement retry logic here
    
    def _execute_live(self, order: OrderEvent):
        """Execute order on live broker"""
        # Similar to sandbox but with live API
        # Add additional safety checks
        self._execute_sandbox(order)
    
    def _calculate_fill_price(self, order: OrderEvent) -> float:
        """
        Calculate realistic fill price with slippage
        """
        # In backtest, we need the current market price
        # This should come from the data handler
        # For now, use order price or estimate
        
        base_price = order.price if order.price else 100.0  # placeholder
        
        if order.side == 'BUY':
            # Buys get filled higher (adverse slippage)
            fill_price = base_price * (1 + np.random.uniform(0, self.slippage_rate))
        else:
            # Sells get filled lower
            fill_price = base_price * (1 - np.random.uniform(0, self.slippage_rate))
        
        return fill_price
    
    def _execute_binance_sandbox(self, order: OrderEvent) -> FillEvent:
        """Execute order on Binance testnet"""
        # TODO: Implement actual Binance API call
        # For now, simulate
        
        fill_price = order.price if order.price else 100.0
        commission = order.quantity * fill_price * 0.001  # Binance fee
        
        return FillEvent(
            timestamp=datetime.now(),
            order_id=order.order_id,
            strategy_id=order.strategy_id,
            symbol=order.symbol,
            broker=order.broker,
            side=order.side,
            quantity=order.quantity,
            fill_price=fill_price,
            commission=commission
        )
    
    def _execute_ibkr_paper(self, order: OrderEvent) -> FillEvent:
        """Execute order on IBKR paper trading"""
        # TODO: Implement actual IBKR API call using ib_insync
        
        fill_price = order.price if order.price else 100.0
        commission = 1.0  # IBKR per-order commission
        
        return FillEvent(
            timestamp=datetime.now(),
            order_id=order.order_id,
            strategy_id=order.strategy_id,
            symbol=order.symbol,
            broker=order.broker,
            side=order.side,
            quantity=order.quantity,
            fill_price=fill_price,
            commission=commission
        )
    
    def _execute_zerodha_sandbox(self, order: OrderEvent) -> FillEvent:
        """Execute order on Zerodha sandbox"""
        # TODO: Implement actual Zerodha API call
        
        fill_price = order.price if order.price else 100.0
        commission = order.quantity * fill_price * 0.0003  # Zerodha brokerage
        
        return FillEvent(
            timestamp=datetime.now(),
            order_id=order.order_id,
            strategy_id=order.strategy_id,
            symbol=order.symbol,
            broker=order.broker,
            side=order.side,
            quantity=order.quantity,
            fill_price=fill_price,
            commission=commission
        )
    
    def get_fill_log_df(self):
        """Get fill log as DataFrame"""
        import pandas as pd
        return pd.DataFrame(self.fill_log)


class OrderManager:
    """
    Manages order lifecycle
    Tracks pending orders, cancellations, modifications
    """
    
    def __init__(self):
        self.pending_orders = {}
        self.filled_orders = {}
        self.cancelled_orders = {}
    
    def submit_order(self, order: OrderEvent):
        """Track new order"""
        self.pending_orders[order.order_id] = order
    
    def fill_order(self, fill: FillEvent):
        """Mark order as filled"""
        if fill.order_id in self.pending_orders:
            self.filled_orders[fill.order_id] = fill
            del self.pending_orders[fill.order_id]
    
    def cancel_order(self, order_id: str):
        """Cancel pending order"""
        if order_id in self.pending_orders:
            self.cancelled_orders[order_id] = self.pending_orders[order_id]
            del self.pending_orders[order_id]
    
    def get_pending_orders(self):
        """Get all pending orders"""
        return list(self.pending_orders.values())