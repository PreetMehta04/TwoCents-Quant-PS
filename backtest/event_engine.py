"""
Event-Driven Engine for Multi-Alpha Trading System
Handles all event types and routing between components
"""

from enum import Enum
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
from queue import PriorityQueue, Queue
import uuid


class EventType(Enum):
    """All possible event types in the system"""
    MARKET_DATA = "MARKET_DATA"
    TICK = "TICK"
    BAR = "BAR"
    ORDERBOOK = "ORDERBOOK"
    SIGNAL = "SIGNAL"
    ORDER = "ORDER"
    FILL = "FILL"
    POSITION_UPDATE = "POSITION_UPDATE"
    PORTFOLIO_UPDATE = "PORTFOLIO_UPDATE"
    SYSTEM = "SYSTEM"


@dataclass(order=True)
class Event:
    """Base event class with priority queue support"""
    timestamp: datetime = field(compare=True)
    event_type: EventType = field(compare=False)
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()), compare=False)
    data: Dict[str, Any] = field(default_factory=dict, compare=False)
    
    def to_dict(self) -> Dict:
        """Convert event to dictionary for logging"""
        return {
            'timestamp': self.timestamp.isoformat(),
            'event_type': self.event_type.value,
            'event_id': self.event_id,
            'data': self.data
        }


@dataclass
class MarketEvent(Event):
    """Market data event (bars, ticks, orderbook)"""
    symbol: str = ""
    broker: str = ""
    
    def __post_init__(self):
        self.event_type = EventType.MARKET_DATA


@dataclass
class BarEvent(MarketEvent):
    """OHLCV bar data"""
    timeframe: str = ""
    open: float = 0.0
    high: float = 0.0
    low: float = 0.0
    close: float = 0.0
    volume: float = 0.0
    
    def __post_init__(self):
        self.event_type = EventType.BAR
        self.data.update({
            'symbol': self.symbol,
            'broker': self.broker,
            'timeframe': self.timeframe,
            'open': self.open,
            'high': self.high,
            'low': self.low,
            'close': self.close,
            'volume': self.volume
        })


@dataclass
class TickEvent(MarketEvent):
    """Tick-level price data"""
    bid: float = 0.0
    ask: float = 0.0
    last: float = 0.0
    volume: float = 0.0
    
    def __post_init__(self):
        self.event_type = EventType.TICK
        self.data.update({
            'symbol': self.symbol,
            'broker': self.broker,
            'bid': self.bid,
            'ask': self.ask,
            'last': self.last,
            'volume': self.volume
        })


@dataclass
class OrderBookEvent(MarketEvent):
    """Order book snapshot"""
    bids: List[tuple] = field(default_factory=list)  # [(price, size), ...]
    asks: List[tuple] = field(default_factory=list)
    
    def __post_init__(self):
        self.event_type = EventType.ORDERBOOK
        self.data.update({
            'symbol': self.symbol,
            'broker': self.broker,
            'bids': self.bids,
            'asks': self.asks
        })


@dataclass
class SignalEvent(Event):
    """Trading signal from strategy"""
    strategy_id: str = ""
    symbol: str = ""
    direction: str = ""  # LONG, SHORT, FLAT
    strength: float = 0.0
    target_quantity: float = 0.0
    metadata: Dict = field(default_factory=dict)
    
    def __post_init__(self):
        self.event_type = EventType.SIGNAL
        self.data.update({
            'strategy_id': self.strategy_id,
            'symbol': self.symbol,
            'direction': self.direction,
            'strength': self.strength,
            'target_quantity': self.target_quantity,
            'metadata': self.metadata
        })


@dataclass
class OrderEvent(Event):
    """Order to be sent to broker"""
    order_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    strategy_id: str = ""
    symbol: str = ""
    broker: str = ""
    order_type: str = ""  # MARKET, LIMIT, STOP
    side: str = ""  # BUY, SELL
    quantity: float = 0.0
    price: Optional[float] = None
    stop_price: Optional[float] = None
    
    def __post_init__(self):
        self.event_type = EventType.ORDER
        self.data.update({
            'order_id': self.order_id,
            'strategy_id': self.strategy_id,
            'symbol': self.symbol,
            'broker': self.broker,
            'order_type': self.order_type,
            'side': self.side,
            'quantity': self.quantity,
            'price': self.price,
            'stop_price': self.stop_price
        })


@dataclass
class FillEvent(Event):
    """Order fill from broker"""
    fill_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    order_id: str = ""
    strategy_id: str = ""
    symbol: str = ""
    broker: str = ""
    side: str = ""
    quantity: float = 0.0
    fill_price: float = 0.0
    commission: float = 0.0
    
    def __post_init__(self):
        self.event_type = EventType.FILL
        self.data.update({
            'fill_id': self.fill_id,
            'order_id': self.order_id,
            'strategy_id': self.strategy_id,
            'symbol': self.symbol,
            'broker': self.broker,
            'side': self.side,
            'quantity': self.quantity,
            'fill_price': self.fill_price,
            'commission': self.commission
        })


class EventEngine:
    """
    Central event processing engine
    Routes events to appropriate handlers
    """
    
    def __init__(self, live_mode: bool = False):
        self.live_mode = live_mode
        
        # Use PriorityQueue for backtesting (time-ordered)
        # Use regular Queue for live trading (FIFO)
        self.events = PriorityQueue() if not live_mode else Queue()
        
        # Event handlers registry
        self.handlers = {event_type: [] for event_type in EventType}
        
        # Event statistics
        self.event_count = {event_type: 0 for event_type in EventType}
        
        self.running = False
        
    def register_handler(self, event_type: EventType, handler):
        """Register a handler for specific event type"""
        self.handlers[event_type].append(handler)
        
    def put_event(self, event: Event):
        """Add event to queue"""
        self.events.put(event)
        self.event_count[event.event_type] += 1
        
    def process_events(self, max_events: Optional[int] = None):
        """Process events from queue"""
        processed = 0
        
        while not self.events.empty():
            if max_events and processed >= max_events:
                break
                
            event = self.events.get()
            
            # Route to handlers
            for handler in self.handlers[event.event_type]:
                try:
                    handler(event)
                except Exception as e:
                    print(f"Error in handler for {event.event_type}: {e}")
                    
            processed += 1
            
        return processed
    
    def run(self):
        """Continuous event processing loop (for live trading)"""
        self.running = True
        while self.running:
            self.process_events(max_events=100)
            
    def stop(self):
        """Stop the event loop"""
        self.running = False
        
    def get_statistics(self) -> Dict:
        """Get event processing statistics"""
        return {
            'total_events': sum(self.event_count.values()),
            'by_type': {k.value: v for k, v in self.event_count.items()},
            'queue_size': self.events.qsize()
        }