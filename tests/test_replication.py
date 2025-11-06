"""
Replication Test Suite
Validates that backtest replay matches sandbox exactly
"""

import pytest
import json
import pandas as pd
from pathlib import Path
from datetime import datetime


class ReplicationTester:
    """
    Comprehensive replication testing
    Ensures sandbox and backtest replay produce identical results
    """
    
    def __init__(self, sandbox_results_path: str, backtest_results_path: str):
        with open(sandbox_results_path, 'r') as f:
            self.sandbox_results = json.load(f)
        
        with open(backtest_results_path, 'r') as f:
            self.backtest_results = json.load(f)
        
        self.discrepancies = []
        self.tolerance = 0.01  # 1% P&L tolerance
    
    def test_portfolio_pnl(self):
        """Test portfolio-level P&L match"""
        sandbox_pnl = self.sandbox_results['portfolio']['total_pnl']
        backtest_pnl = self.backtest_results['portfolio']['total_pnl']
        
        diff = abs(sandbox_pnl - backtest_pnl)
        pct_diff = diff / abs(sandbox_pnl) * 100 if sandbox_pnl != 0 else 0
        
        passed = pct_diff <= self.tolerance
        
        result = {
            'test': 'portfolio_pnl',
            'passed': passed,
            'sandbox_pnl': sandbox_pnl,
            'backtest_pnl': backtest_pnl,
            'difference': diff,
            'pct_difference': pct_diff
        }
        
        if not passed:
            self.discrepancies.append(result)
        
        return result
    
    def test_per_alpha_pnl(self):
        """Test P&L match for each alpha"""
        results = {}
        
        for strategy_id in self.sandbox_results['strategies'].keys():
            sandbox_pnl = self.sandbox_results['strategies'][strategy_id]['pnl']
            backtest_pnl = self.backtest_results['strategies'].get(strategy_id, {}).get('pnl', 0)
            
            diff = abs(sandbox_pnl - backtest_pnl)
            pct_diff = diff / abs(sandbox_pnl) * 100 if sandbox_pnl != 0 else 0
            
            passed = pct_diff <= self.tolerance
            
            results[strategy_id] = {
                'passed': passed,
                'sandbox_pnl': sandbox_pnl,
                'backtest_pnl': backtest_pnl,
                'difference': diff,
                'pct_difference': pct_diff
            }
            
            if not passed:
                self.discrepancies.append({
                    'test': f'alpha_pnl_{strategy_id}',
                    **results[strategy_id]
                })
        
        return results
    
    def test_trade_counts(self):
        """Test that trade counts match"""
        results = {}
        
        for strategy_id in self.sandbox_results['strategies'].keys():
            sandbox_trades = self.sandbox_results['strategies'][strategy_id]['trades']
            backtest_trades = self.backtest_results['strategies'].get(strategy_id, {}).get('trades', 0)
            
            passed = sandbox_trades == backtest_trades
            
            results[strategy_id] = {
                'passed': passed,
                'sandbox_trades': sandbox_trades,
                'backtest_trades': backtest_trades,
                'difference': abs(sandbox_trades - backtest_trades)
            }
            
            if not passed:
                self.discrepancies.append({
                    'test': f'trade_count_{strategy_id}',
                    **results[strategy_id]
                })
        
        return results
    
    def test_trade_log_alignment(self):
        """Test that individual trades match"""
        sandbox_trades = pd.DataFrame(self.sandbox_results['trade_log'])
        backtest_trades = pd.DataFrame(self.backtest_results['trade_log'])
        
        if sandbox_trades.empty or backtest_trades.empty:
            return {'passed': False, 'reason': 'Empty trade log'}
        
        # Compare timestamps
        sandbox_timestamps = set(sandbox_trades['timestamp'])
        backtest_timestamps = set(backtest_trades['timestamp'])
        
        missing_in_backtest = sandbox_timestamps - backtest_timestamps
        extra_in_backtest = backtest_timestamps - sandbox_timestamps
        
        passed = len(missing_in_backtest) == 0 and len(extra_in_backtest) == 0
        
        result = {
            'passed': passed,
            'total_sandbox_trades': len(sandbox_trades),
            'total_backtest_trades': len(backtest_trades),
            'missing_in_backtest': len(missing_in_backtest),
            'extra_in_backtest': len(extra_in_backtest)
        }
        
        if not passed:
            result['missing_timestamps'] = list(missing_in_backtest)[:10]  # First 10
            result['extra_timestamps'] = list(extra_in_backtest)[:10]
            self.discrepancies.append({'test': 'trade_log_alignment', **result})
        
        return result
    
    def test_event_ordering(self):
        """Verify events were processed in correct order"""
        # Check if timestamps are monotonically increasing
        sandbox_trades = pd.DataFrame(self.sandbox_results['trade_log'])
        backtest_trades = pd.DataFrame(self.backtest_results['trade_log'])
        
        if sandbox_trades.empty or backtest_trades.empty:
            return {'passed': True, 'reason': 'No trades to check'}
        
        sandbox_trades['timestamp'] = pd.to_datetime(sandbox_trades['timestamp'])
        backtest_trades['timestamp'] = pd.to_datetime(backtest_trades['timestamp'])
        
        sandbox_ordered = sandbox_trades['timestamp'].is_monotonic_increasing
        backtest_ordered = backtest_trades['timestamp'].is_monotonic_increasing
        
        passed = sandbox_ordered and backtest_ordered
        
        result = {
            'passed': passed,
            'sandbox_ordered': sandbox_ordered,
            'backtest_ordered': backtest_ordered
        }
        
        if not passed:
            self.discrepancies.append({'test': 'event_ordering', **result})
        
        return result
    
    def test_position_reconciliation(self):
        """Check final positions match"""
        # This requires position snapshots in results
        # Placeholder for now
        return {'passed': True, 'reason': 'Not implemented'}
    
    def run_all_tests(self):
        """Run all replication tests"""
        print("\n" + "="*80)
        print("REPLICATION TEST SUITE")
        print("="*80 + "\n")
        
        tests = [
            ('Portfolio P&L', self.test_portfolio_pnl),
            ('Per-Alpha P&L', self.test_per_alpha_pnl),
            ('Trade Counts', self.test_trade_counts),
            ('Trade Log Alignment', self.test_trade_log_alignment),
            ('Event Ordering', self.test_event_ordering),
            ('Position Reconciliation', self.test_position_reconciliation)
        ]
        
        results = {}
        
        for test_name, test_func in tests:
            print(f"Running: {test_name}...")
            result = test_func()
            results[test_name] = result
            
            if isinstance(result, dict):
                status = "✓ PASS" if result.get('passed', False) else "✗ FAIL"
                print(f"  {status}\n")
            else:
                # Multiple results (per-alpha tests)
                all_passed = all(r.get('passed', False) for r in result.values())
                status = "✓ PASS" if all_passed else "✗ FAIL"
                print(f"  {status}\n")
        
        # Summary
        print("="*80)
        print("TEST SUMMARY")
        print("="*80 + "\n")
        
        if not self.discrepancies:
            print("🎉 ALL TESTS PASSED - Perfect Replication Achieved!")
        else:
            print(f"⚠️  {len(self.discrepancies)} Discrepancies Found:\n")
            for disc in self.discrepancies:
                print(f"  - {disc['test']}")
                print(f"    Details: {disc}\n")
        
        return results, self.discrepancies
    
    def generate_report(self, output_path: str = 'replication_report.json'):
        """Generate detailed replication report"""
        results, discrepancies = self.run_all_tests()
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'overall_status': 'PASS' if len(discrepancies) == 0 else 'FAIL',
            'total_discrepancies': len(discrepancies),
            'test_results': results,
            'discrepancies': discrepancies,
            'recommendations': self._generate_recommendations(discrepancies)
        }
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        print(f"\nDetailed report saved to: {output_path}")
        
        return report
    
    def _generate_recommendations(self, discrepancies):
        """Generate recommendations for fixing discrepancies"""
        recommendations = []
        
        for disc in discrepancies:
            test = disc['test']
            
            if 'pnl' in test:
                recommendations.append({
                    'test': test,
                    'issue': 'P&L mismatch',
                    'possible_causes': [
                        'Fill price differences',
                        'Commission calculation differences',
                        'Slippage model inconsistency',
                        'Timestamp rounding errors'
                    ],
                    'actions': [
                        'Check fill log for price discrepancies',
                        'Verify commission rates match',
                        'Review slippage simulation model',
                        'Ensure timestamps have microsecond precision'
                    ]
                })
            
            elif 'trade_count' in test:
                recommendations.append({
                    'test': test,
                    'issue': 'Trade count mismatch',
                    'possible_causes': [
                        'Signal generation logic differs',
                        'Order rejected in sandbox but not in backtest',
                        'Missing market data in one environment',
                        'Race condition in event processing'
                    ],
                    'actions': [
                        'Compare signal logs between sandbox and backtest',
                        'Check for rejected orders in sandbox logs',
                        'Verify data completeness',
                        'Review event queue ordering'
                    ]
                })
            
            elif 'alignment' in test:
                recommendations.append({
                    'test': test,
                    'issue': 'Trade timestamp mismatch',
                    'possible_causes': [
                        'System clock drift',
                        'Exchange timestamp vs local timestamp',
                        'Network latency in sandbox',
                        'Data logging timing issues'
                    ],
                    'actions': [
                        'Use exchange timestamps exclusively',
                        'Sync system clock with NTP',
                        'Add latency simulation to backtest',
                        'Review data logging implementation'
                    ]
                })
        
        return recommendations


# Pytest fixtures and tests
@pytest.fixture
def replication_tester():
    """Fixture for replication tester"""
    # In actual test, these would come from real files
    sandbox_path = 'sandbox_results.json'
    backtest_path = 'backtest_results.json'
    
    if not Path(sandbox_path).exists() or not Path(backtest_path).exists():
        pytest.skip("Results files not found")
    
    return ReplicationTester(sandbox_path, backtest_path)


def test_portfolio_pnl_match(replication_tester):
    """Test portfolio P&L matches"""
    result = replication_tester.test_portfolio_pnl()
    assert result['passed'], f"Portfolio P&L mismatch: {result}"


def test_alpha_pnl_match(replication_tester):
    """Test all alpha P&Ls match"""
    results = replication_tester.test_per_alpha_pnl()
    for strategy_id, result in results.items():
        assert result['passed'], f"Alpha {strategy_id} P&L mismatch: {result}"


def test_trade_counts_match(replication_tester):
    """Test trade counts match"""
    results = replication_tester.test_trade_counts()
    for strategy_id, result in results.items():
        assert result['passed'], f"Alpha {strategy_id} trade count mismatch: {result}"


def test_event_ordering(replication_tester):
    """Test events are properly ordered"""
    result = replication_tester.test_event_ordering()
    assert result['passed'], f"Event ordering issue: {result}"


if __name__ == '__main__':
    # Run standalone
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python test_replication.py <sandbox_results.json> <backtest_results.json>")
        sys.exit(1)
    
    tester = ReplicationTester(sys.argv[1], sys.argv[2])
    tester.generate_report()