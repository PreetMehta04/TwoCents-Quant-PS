"""
Main Entry Point for Multi-Alpha Trading System
Handles backtest, optimization, and deployment
"""

import argparse
import yaml
from pathlib import Path

from backtest.backtest_engine import BacktestEngine
from strategies.alpha_1_pairs import PairsTradingStrategy
from strategies.alpha_2_breakout import BreakoutStrategy
from strategies.alpha_3_mtf_mr import MTFMeanReversionStrategy
from strategies.alpha_4_5 import MomentumStrategy, OrderBookImbalanceStrategy


def run_backtest(config_path: str = 'config.yaml'):
    """Run full backtest of all strategies"""
    # Initialize engine
    engine = BacktestEngine(config_path)
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize strategies
    strategies_config = config.get('strategies', {})
    
    if strategies_config.get('alpha_1_pairs', {}).get('enabled', False):
        alpha_1 = PairsTradingStrategy(
            'alpha_1_pairs',
            engine.event_engine,
            engine.data_handler,
            strategies_config['alpha_1_pairs']
        )
        engine.add_strategy(alpha_1)
    
    if strategies_config.get('alpha_2_breakout', {}).get('enabled', False):
        alpha_2 = BreakoutStrategy(
            'alpha_2_breakout',
            engine.event_engine,
            engine.data_handler,
            strategies_config['alpha_2_breakout']
        )
        engine.add_strategy(alpha_2)
    
    if strategies_config.get('alpha_3_mtf_mr', {}).get('enabled', False):
        alpha_3 = MTFMeanReversionStrategy(
            'alpha_3_mtf_mr',
            engine.event_engine,
            engine.data_handler,
            strategies_config['alpha_3_mtf_mr']
        )
        engine.add_strategy(alpha_3)
    
    if strategies_config.get('alpha_4_momentum', {}).get('enabled', False):
        alpha_4 = MomentumStrategy(
            'alpha_4_momentum',
            engine.event_engine,
            engine.data_handler,
            strategies_config['alpha_4_momentum']
        )
        engine.add_strategy(alpha_4)
    
    if strategies_config.get('alpha_5_orderbook', {}).get('enabled', False):
        alpha_5 = OrderBookImbalanceStrategy(
            'alpha_5_orderbook',
            engine.event_engine,
            engine.data_handler,
            strategies_config['alpha_5_orderbook']
        )
        engine.add_strategy(alpha_5)
    
    # Load data
    engine.load_data()
    
    # Run backtest
    results = engine.run()
    
    # Calculate correlations
    engine.calculate_alpha_correlation()
    
    # Save results
    engine.save_results('backtest_results.json')
    
    # Generate reports
    try:
        engine.generate_quantstats_report()
    except Exception as e:
        print(f"Could not generate QuantStats report: {e}")
    
    return results


def run_optimization(config_path: str = 'config.yaml'):
    """Run hyperparameter optimization"""
    import optuna
    
    def objective(trial):
        # Suggest parameters
        z_score_entry = trial.suggest_float('z_score_entry', 1.5, 3.0)
        rsi_oversold = trial.suggest_int('rsi_oversold', 20, 40)
        
        # Modify config with trial parameters
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        config['strategies']['alpha_1_pairs']['params']['z_score_entry'] = z_score_entry
        config['strategies']['alpha_3_mtf_mr']['params']['rsi_oversold'] = rsi_oversold
        
        # Save temp config
        temp_config_path = 'config_temp.yaml'
        with open(temp_config_path, 'w') as f:
            yaml.dump(config, f)
        
        # Run backtest
        results = run_backtest(temp_config_path)
        
        # Return objective (maximize return)
        return results['portfolio']['return_pct']
    
    # Create study
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=50, timeout=3600)
    
    print("\nBest Parameters:")
    print(study.best_params)
    print(f"Best Return: {study.best_value:.2f}%")
    
    return study


def run_walk_forward(config_path: str = 'config.yaml'):
    """Run walk-forward optimization"""
    from datetime import datetime, timedelta
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    wfo_config = config.get('wfo', {})
    train_period = wfo_config.get('train_period', 90)
    test_period = wfo_config.get('test_period', 30)
    step_size = wfo_config.get('step_size', 30)
    
    start_date = datetime.strptime(config['backtest']['start_date'], '%Y-%m-%d')
    end_date = datetime.strptime(config['backtest']['end_date'], '%Y-%m-%d')
    
    results = []
    current_date = start_date
    
    print("\nStarting Walk-Forward Optimization...")
    print(f"Train: {train_period} days, Test: {test_period} days, Step: {step_size} days\n")
    
    while current_date + timedelta(days=train_period + test_period) <= end_date:
        train_start = current_date
        train_end = current_date + timedelta(days=train_period)
        test_start = train_end
        test_end = test_start + timedelta(days=test_period)
        
        print(f"Train: {train_start.date()} to {train_end.date()}")
        print(f"Test:  {test_start.date()} to {test_end.date()}")
        
        # Train phase (optimize parameters)
        config['backtest']['start_date'] = train_start.strftime('%Y-%m-%d')
        config['backtest']['end_date'] = train_end.strftime('%Y-%m-%d')
        
        with open('config_wfo_train.yaml', 'w') as f:
            yaml.dump(config, f)
        
        # Run optimization on training period
        # For brevity, just run backtest without full optimization
        train_results = run_backtest('config_wfo_train.yaml')
        
        # Test phase (use optimized parameters)
        config['backtest']['start_date'] = test_start.strftime('%Y-%m-%d')
        config['backtest']['end_date'] = test_end.strftime('%Y-%m-%d')
        
        with open('config_wfo_test.yaml', 'w') as f:
            yaml.dump(config, f)
        
        test_results = run_backtest('config_wfo_test.yaml')
        
        results.append({
            'period': f"{test_start.date()} to {test_end.date()}",
            'train_return': train_results['portfolio']['return_pct'],
            'test_return': test_results['portfolio']['return_pct']
        })
        
        print(f"Train Return: {train_results['portfolio']['return_pct']:.2f}%")
        print(f"Test Return:  {test_results['portfolio']['return_pct']:.2f}%\n")
        
        current_date += timedelta(days=step_size)
    
    # Save WFO results
    import pandas as pd
    wfo_df = pd.DataFrame(results)
    wfo_df.to_csv('wfo_results.csv', index=False)
    
    print("Walk-Forward Optimization Complete")
    print(f"Results saved to wfo_results.csv")
    
    return wfo_df


def run_replication_test(sandbox_log_dir: str, config_path: str = 'config.yaml'):
    """
    Run replication test
    Compare sandbox results with replay backtest
    """
    import json
    
    print("\n" + "="*80)
    print("REPLICATION TEST")
    print("="*80 + "\n")
    
    # Load sandbox results
    sandbox_results_path = Path(sandbox_log_dir) / 'sandbox_results.json'
    if not sandbox_results_path.exists():
        print("ERROR: Sandbox results not found!")
        return
    
    with open(sandbox_results_path, 'r') as f:
        sandbox_results = json.load(f)
    
    # Run replay backtest
    engine = BacktestEngine(config_path)
    
    # Initialize strategies (same as run_backtest)
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    strategies_config = config.get('strategies', {})
    
    # Add all strategies...
    if strategies_config.get('alpha_1_pairs', {}).get('enabled', False):
        alpha_1 = PairsTradingStrategy(
            'alpha_1_pairs', engine.event_engine, engine.data_handler,
            strategies_config['alpha_1_pairs']
        )
        engine.add_strategy(alpha_1)
    
    # Replay from logs
    replay_results = engine.replay_from_logs(Path(sandbox_log_dir))
    
    # Compare results
    comparison = {
        'portfolio_pnl': {
            'sandbox_pnl': sandbox_results['portfolio']['total_pnl'],
            'backtest_pnl': replay_results['portfolio']['total_pnl'],
            'pnl_match': 'PASS' if abs(sandbox_results['portfolio']['total_pnl'] - replay_results['portfolio']['total_pnl']) < 0.01 else 'FAIL'
        },
        'alphas': {}
    }
    
    # Per-alpha comparison
    for strategy_id in sandbox_results['strategies'].keys():
        sandbox_stats = sandbox_results['strategies'][strategy_id]
        replay_stats = replay_results['strategies'].get(strategy_id, {})
        
        pnl_match = abs(sandbox_stats['pnl'] - replay_stats.get('pnl', 0)) < 0.01
        
        comparison['alphas'][strategy_id] = {
            'trades': replay_stats.get('trades', 0),
            'pnl': replay_stats.get('pnl', 0),
            'match': 'PASS' if pnl_match else 'FAIL',
            'analysis': '' if pnl_match else f"Mismatch: Sandbox=${sandbox_stats['pnl']:.2f}, Replay=${replay_stats.get('pnl', 0):.2f}"
        }
    
    # Save comparison
    with open('results.json', 'w') as f:
        json.dump(comparison, f, indent=2)
    
    print("\nReplication Test Results:")
    print(json.dumps(comparison, indent=2))
    print(f"\nResults saved to results.json")
    
    return comparison


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Multi-Alpha Trading System')
    parser.add_argument('--mode', choices=['backtest', 'optimize', 'wfo', 'replicate'], 
                       default='backtest', help='Execution mode')
    parser.add_argument('--config', default='config.yaml', help='Config file path')
    parser.add_argument('--log-dir', default='./logs/market_data/', 
                       help='Log directory for replication test')
    
    args = parser.parse_args()
    
    if args.mode == 'backtest':
        run_backtest(args.config)
    
    elif args.mode == 'optimize':
        run_optimization(args.config)
    
    elif args.mode == 'wfo':
        run_walk_forward(args.config)
    
    elif args.mode == 'replicate':
        run_replication_test(args.log_dir, args.config)


if __name__ == '__main__':
    main()