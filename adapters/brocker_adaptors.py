"""
Broker Adapters for Live/Sandbox Trading
Connects to Binance, IBKR, and Zerodha APIs
"""

import ccxt
from ib_insync import IB, Stock, MarketOrder, LimitOrder
from kiteconnect import KiteConnect
import asyncio
from datetime import datetime
from typing import Dict, List
import os


class BinanceAdapter:
    """Binance/Binance Testnet Adapter"""
    
    def __init__(self, testnet: bool = True):
        self.testnet = testnet
        
        if testnet:
            self.exchange = ccxt.binance({
                'apiKey': os.getenv('BINANCE_TESTNET_API_KEY'),
                'secret': os.getenv('BINANCE_TESTNET_API_SECRET'),
                'options': {'defaultType': 'future'}
            })
            self.exchange.set_sandbox_mode(True)
        else:
            self.exchange = ccxt.binance({
                'apiKey': os.getenv('BINANCE_API_KEY'),
                'secret': os.getenv('BINANCE_API_SECRET')
            })
    
    def fetch_ticker(self, symbol: str) -> Dict:
        """Fetch current ticker"""
        return self.exchange.fetch_ticker(symbol)
    
    def fetch_ohlcv(self, symbol: str, timeframe: str = '1h', limit: int = 100) -> List:
        """Fetch OHLCV data"""
        return self.exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
    
    def fetch_order_book(self, symbol: str, limit: int = 10) -> Dict:
        """Fetch order book"""
        return self.exchange.fetch_order_book(symbol, limit=limit)
    
    def place_market_order(self, symbol: str, side: str, amount: float) -> Dict:
        """Place market order"""
        return self.exchange.create_market_order(symbol, side.lower(), amount)
    
    def place_limit_order(self, symbol: str, side: str, amount: float, price: float) -> Dict:
        """Place limit order"""
        return self.exchange.create_limit_order(symbol, side.lower(), amount, price)
    
    def get_balance(self) -> Dict:
        """Get account balance"""
        return self.exchange.fetch_balance()
    
    def get_open_orders(self, symbol: str = None) -> List:
        """Get open orders"""
        return self.exchange.fetch_open_orders(symbol)
    
    def cancel_order(self, order_id: str, symbol: str) -> Dict:
        """Cancel order"""
        return self.exchange.cancel_order(order_id, symbol)
    
    async def stream_trades(self, symbol: str, callback):
        """Stream real-time trades"""
        # Implement websocket streaming
        pass


class IBKRAdapter:
    """Interactive Brokers Adapter"""
    
    def __init__(self, paper: bool = True):
        self.ib = IB()
        self.paper = paper
        
        # Paper trading port: 7497, Live: 7496
        port = 7497 if paper else 7496
        
        try:
            self.ib.connect('127.0.0.1', port, clientId=1)
            print(f"Connected to IBKR ({'Paper' if paper else 'Live'} Trading)")
        except Exception as e:
            print(f"IBKR connection failed: {e}")
    
    def fetch_ticker(self, symbol: str, exchange: str = 'SMART') -> Dict:
        """Fetch current ticker"""
        contract = Stock(symbol, exchange, 'USD')
        self.ib.qualifyContracts(contract)
        
        ticker = self.ib.reqMktData(contract, '', False, False)
        self.ib.sleep(1)  # Wait for data
        
        return {
            'bid': ticker.bid,
            'ask': ticker.ask,
            'last': ticker.last,
            'volume': ticker.volume
        }
    
    def fetch_bars(self, symbol: str, timeframe: str = '1 hour', 
                   duration: str = '1 D') -> List:
        """Fetch historical bars"""
        contract = Stock(symbol, 'SMART', 'USD')
        self.ib.qualifyContracts(contract)
        
        bars = self.ib.reqHistoricalData(
            contract,
            endDateTime='',
            durationStr=duration,
            barSizeSetting=timeframe,
            whatToShow='TRADES',
            useRTH=True
        )
        
        return [{
            'timestamp': bar.date,
            'open': bar.open,
            'high': bar.high,
            'low': bar.low,
            'close': bar.close,
            'volume': bar.volume
        } for bar in bars]
    
    def place_market_order(self, symbol: str, side: str, quantity: int) -> Dict:
        """Place market order"""
        contract = Stock(symbol, 'SMART', 'USD')
        self.ib.qualifyContracts(contract)
        
        order = MarketOrder(side.upper(), quantity)
        trade = self.ib.placeOrder(contract, order)
        
        return {
            'order_id': trade.order.orderId,
            'status': trade.orderStatus.status
        }
    
    def place_limit_order(self, symbol: str, side: str, quantity: int, price: float) -> Dict:
        """Place limit order"""
        contract = Stock(symbol, 'SMART', 'USD')
        self.ib.qualifyContracts(contract)
        
        order = LimitOrder(side.upper(), quantity, price)
        trade = self.ib.placeOrder(contract, order)
        
        return {
            'order_id': trade.order.orderId,
            'status': trade.orderStatus.status
        }
    
    def get_positions(self) -> List:
        """Get current positions"""
        positions = self.ib.positions()
        return [{
            'symbol': pos.contract.symbol,
            'quantity': pos.position,
            'avg_price': pos.avgCost,
            'market_value': pos.marketValue
        } for pos in positions]
    
    def disconnect(self):
        """Disconnect from IBKR"""
        self.ib.disconnect()


class ZerodhaAdapter:
    """Zerodha Kite Adapter"""
    
    def __init__(self, sandbox: bool = True):
        self.api_key = os.getenv('ZERODHA_API_KEY')
        self.api_secret = os.getenv('ZERODHA_API_SECRET')
        
        self.kite = KiteConnect(api_key=self.api_key)
        self.sandbox = sandbox
        
        # Note: Zerodha requires login flow with access token
        # In production, implement proper authentication
        print("Zerodha adapter initialized (requires login)")
    
    def set_access_token(self, access_token: str):
        """Set access token after login"""
        self.kite.set_access_token(access_token)
    
    def fetch_quote(self, symbol: str) -> Dict:
        """Fetch quote"""
        return self.kite.quote(f"NSE:{symbol}")
    
    def fetch_ohlc(self, symbol: str) -> Dict:
        """Fetch OHLC data"""
        return self.kite.ohlc(f"NSE:{symbol}")
    
    def fetch_historical(self, instrument_token: int, from_date: str, 
                        to_date: str, interval: str = 'hour') -> List:
        """Fetch historical data"""
        return self.kite.historical_data(
            instrument_token, from_date, to_date, interval
        )
    
    def place_market_order(self, symbol: str, side: str, quantity: int, 
                          exchange: str = 'NSE') -> Dict:
        """Place market order"""
        return self.kite.place_order(
            variety=self.kite.VARIETY_REGULAR,
            exchange=exchange,
            tradingsymbol=symbol,
            transaction_type=side.upper(),
            quantity=quantity,
            order_type=self.kite.ORDER_TYPE_MARKET,
            product=self.kite.PRODUCT_CNC
        )
    
    def place_limit_order(self, symbol: str, side: str, quantity: int, 
                         price: float, exchange: str = 'NSE') -> Dict:
        """Place limit order"""
        return self.kite.place_order(
            variety=self.kite.VARIETY_REGULAR,
            exchange=exchange,
            tradingsymbol=symbol,
            transaction_type=side.upper(),
            quantity=quantity,
            order_type=self.kite.ORDER_TYPE_LIMIT,
            price=price,
            product=self.kite.PRODUCT_CNC
        )
    
    def get_positions(self) -> Dict:
        """Get positions"""
        return self.kite.positions()
    
    def get_orders(self) -> List:
        """Get order history"""
        return self.kite.orders()


class UnifiedBrokerInterface:
    """
    Unified interface for all brokers
    Provides consistent API across Binance, IBKR, and Zerodha
    """
    
    def __init__(self, config: Dict):
        self.brokers = {}
        
        # Initialize enabled brokers
        if config.get('binance', {}).get('enabled', False):
            self.brokers['binance'] = BinanceAdapter(
                testnet=config['binance'].get('testnet', True)
            )
        
        if config.get('ibkr', {}).get('enabled', False):
            self.brokers['ibkr'] = IBKRAdapter(
                paper=config['ibkr'].get('paper', True)
            )
        
        if config.get('zerodha', {}).get('enabled', False):
            self.brokers['zerodha'] = ZerodhaAdapter(
                sandbox=config['zerodha'].get('sandbox', True)
            )
    
    def fetch_market_data(self, broker: str, symbol: str, data_type: str = 'ticker'):
        """Fetch market data from any broker"""
        if broker not in self.brokers:
            raise ValueError(f"Broker {broker} not initialized")
        
        adapter = self.brokers[broker]
        
        if data_type == 'ticker':
            if broker == 'binance':
                return adapter.fetch_ticker(symbol)
            elif broker == 'ibkr':
                return adapter.fetch_ticker(symbol)
            elif broker == 'zerodha':
                return adapter.fetch_quote(symbol)
        
        elif data_type == 'orderbook':
            if broker == 'binance':
                return adapter.fetch_order_book(symbol)
        
        return None
    
    def place_order(self, broker: str, symbol: str, side: str, quantity: float, 
                   order_type: str = 'MARKET', price: float = None):
        """Place order on any broker"""
        if broker not in self.brokers:
            raise ValueError(f"Broker {broker} not initialized")
        
        adapter = self.brokers[broker]
        
        if order_type == 'MARKET':
            return adapter.place_market_order(symbol, side, quantity)
        elif order_type == 'LIMIT' and price:
            return adapter.place_limit_order(symbol, side, quantity, price)