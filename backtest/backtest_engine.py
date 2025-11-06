"""
Complete Backtest Engine
Orchestrates all components for backtesting and replay
"""

import yaml
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List
import pandas as pd

from .event_engine import EventEngine
from .data_handler import DataHandler
from .portfolio import Portfolio
from .execution import ExecutionHandler


class BacktestEngine:
    """
    Main backtesting engine
    Coordinates event flow between all components
    """
    
    def __init__(self, config_path: str = 'config.yaml'):
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Initialize components
        self.event_engine = EventEngine(live_mode=False)
        self.data_handler = DataHandler(self.event_engine, self.config)
        
        initial_capital = self.config['portfolio']['initial_capital']
        self.portfolio = Portfolio(self.event_engine, initial_capital, self.config)
        
        self.execution = ExecutionHandler(self.event_engine, self.config, mode='backtest')
        
        # Strategy registry
        self.strategies = {}
        
        # Results storage
        self.results = {}
    
    def add_strategy(self, strategy):
        """Register a strategy"""
        self.strategies[strategy.strategy_id] = strategy
        print(f"Added strategy: {strategy.strategy_id}")
    
    def load_data(self):
        """Load all historical data"""
        print("Loading historical data...")
        
        backtest_config = self.config.get('backtest', {})
        start_date = backtest_config.get('start_date', '2024-01-01')
        end_date = backtest_config.get('end_date', '2024-10-31')
        
        # Load data for each strategy
        for strategy_config in self.config.get('strategies', {}).values():
            if not strategy_config.get('enabled', True):
                continue
            
            broker = strategy_config['broker']
            symbols = strategy_config['symbols']
            timeframe = strategy_config['timeframe']
            
            # Handle multiple timeframes
            if isinstance(timeframe, list):
                timeframes = timeframe
            else:
                timeframes = [timeframe]
            
            for symbol in symbols:
                for tf in timeframes:
                    print(f"  Loading {broker} {symbol} {tf}")
                    self.data_handler.load_historical_data(
                        broker, symbol, tf, start_date, end_date
                    )
        
        print("Data loading complete")
    
    def run(self):
        """Run the backtest"""
        print("\n" + "="*60)
        print("STARTING BACKTEST")
        print("="*60 + "\n")
        
        # Stream historical data as events
        print("Streaming historical data...")
        num_events = self.data_handler.stream_historical_data()
        print(f"Generated {num_events} market data events\n")
        
        # Process all events
        print("Processing events...")
        processed = self.event_engine.process_events()
        print(f"Processed {processed} events\n")
        
        # Get results
        self._compile_results()
        
        print("\n" + "="*60)
        print("BACKTEST COMPLETE")
        print("="*60 + "\n")
        
        self._print_summary()
        
        return self.results
    
    def replay_from_logs(self, log_directory: Path):
        """
        Replay backtest from logged market data
        Critical for replication test
        """
        print("\n" + "="*60)
        print("STARTING REPLAY FROM LOGS")
        print("="*60 + "\n")
        
        # Reset state
        self.portfolio.reset()
        self.event_engine = EventEngine(live_mode=False)
        
        # Re-register handlers
        self.portfolio.event_engine = self.event_engine
        self.execution.event_engine = self.event_engine
        
        for strategy in self.strategies.values():
            strategy.event_engine = self.event_engine
        
        # Load and replay logs
        log_files = list(Path(log_directory).glob('*.json'))
        print(f"Found {len(log_files)} log files\n")
        
        for log_file in log_files:
            print(f"Replaying {log_file.name}...")
            self.data_handler.replay_logged_data(log_file)
        
        # Process events
        processed = self.event_engine.process_events()
        print(f"\nProcessed {processed} events in replay\n")
        
        # Compile results
        self._compile_results()
        
        print("\n" + "="*60)
        print("REPLAY COMPLETE")
        print("="*60 + "\n")
        
        return self.results
    
    def _compile_results(self):
        """Compile results from all components"""
        # Portfolio stats
        portfolio_stats = self.portfolio.get_portfolio_stats()
        strategy_stats = self.portfolio.get_strategy_stats()
        
        # Get equity curve
        equity_df = self.portfolio.get_equity_curve_df()
        trade_log_df = self.portfolio.get_trade_log_df()
        
        # Strategy performance
        strategy_performance = {}
        for strategy_id, strategy in self.strategies.items():
            strategy_performance[strategy_id] = strategy.get_performance()
        
        self.results = {
            'portfolio': portfolio_stats,
            'strategies': strategy_stats,
            'strategy_details': strategy_performance,
            'equity_curve': equity_df,
            'trade_log': trade_log_df,
            'event_stats': self.event_engine.get_statistics()
        }
    
    def _print_summary(self):
        """Print results summary"""
        portfolio = self.results['portfolio']
        
        print(f"Initial Capital:    ${portfolio['initial_capital']:,.2f}")
        print(f"Final Value:        ${portfolio['current_value']:,.2f}")
        print(f"Total P&L:          ${portfolio['total_pnl']:,.2f}")
        print(f"Return:             {portfolio['return_pct']:.2f}%")
        print(f"Number of Trades:   {portfolio['num_trades']}")
        print(f"Active Positions:   {portfolio['num_positions']}\n")
        
        print("Strategy Performance:")
        print("-" * 60)
        for strategy_id, stats in self.results['strategies'].items():
            print(f"  {strategy_id}:")
            print(f"    Trades: {stats['trades']}, P&L: ${stats['pnl']:.2f}")
    
    def save_results(self, output_path: str = 'backtest_results.json'):
        """Save results to JSON"""
        # Convert DataFrames to dict for JSON
        results_json = {
            'portfolio': self.results['portfolio'],
            'strategies': self.results['strategies'],
            'strategy_details': self.results['strategy_details'],
            'equity_curve': self.results['equity_curve'].to_dict('records') if not self.results['equity_curve'].empty else [],
            'trade_log': self.results['trade_log'].to_dict('records') if not self.results['trade_log'].empty else [],
            'event_stats': self.results['event_stats']
        }
        
        with open(output_path, 'w') as f:
            json.dump(results_json, f, indent=2, default=str)
        
        print(f"\nResults saved to {output_path}")
    
    def generate_quantstats_report(self, output_dir: str = './reports'):
        """Generate QuantStats tearsheet"""
        import quantstats as qs
        
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        equity_df = self.results['equity_curve']
        if equity_df.empty:
            print("No equity curve data available")
            return
        
        # Calculate returns
        equity_df = equity_df.set_index('timestamp')
        returns = equity_df['portfolio_value'].pct_change().dropna()
        
        # Generate HTML report
        qs.reports.html(returns, output=f"{output_dir}/quantstats_report.html", 
                       title="Multi-Alpha Portfolio Backtest")
        
        print(f"QuantStats report saved to {output_dir}/quantstats_report.html")
    
    def calculate_alpha_correlation(self) -> pd.DataFrame:
        """Calculate correlation matrix between alphas"""
        trade_log = self.results['trade_log']
        
        if trade_log.empty:
            return pd.DataFrame()
        
        # Pivot to get P&L by strategy and time
        pivot = trade_log.pivot_table(
            index='timestamp',
            columns='strategy_id',
            values='pnl',
            aggfunc='sum',
            fill_value=0
        )
        
        # Calculate correlation
        corr_matrix = pivot.corr()
        
        print("\nAlpha Correlation Matrix:")
        print(corr_matrix)
        
        return corr_matrix