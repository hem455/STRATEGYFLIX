"""
Strategy report generation service

Separated from StrategyService to follow Single Responsibility Principle.
This service focuses purely on generating comprehensive strategy reports.
"""

from typing import Dict, List, Optional, Any, Union
import pandas as pd
import logging
from datetime import datetime
import json

from ..core.models import BacktestResult, Metrics, CertificationLevel
from .base_service import BaseService, ServiceResult
from ..core.error_handling import with_error_handling, ErrorSeverity

logger = logging.getLogger(__name__)


class StrategyReportGenerator(BaseService):
    """
    Strategy report generation service
    
    Generates comprehensive reports for strategy analysis including:
    - Performance summaries
    - Statistical validation reports
    - Benchmark comparison reports
    - Risk analysis reports
    - Deployment readiness assessments
    """
    
    def __init__(self, report_config: Optional[Dict[str, Any]] = None):
        super().__init__()
        self.report_config = report_config or self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default report configuration"""
        return {
            'include_detailed_metrics': True,
            'include_trade_analysis': True,
            'include_risk_metrics': True,
            'include_performance_charts': False,  # Would require plotting library
            'decimal_places': 4,
            'percentage_format': True
        }
    
    def _execute(self, **kwargs) -> Dict[str, Any]:
        """Execute report generation"""
        
        report_type = kwargs.get('report_type', 'comprehensive')
        
        # 辞書マッピングによるレポート生成ディスパッチ
        report_generators = {
            'comprehensive': self._generate_comprehensive_report,
            'performance': self._generate_performance_report,
            'validation': self._generate_validation_report,
            'benchmark': self._generate_benchmark_report,
            'deployment': self._generate_deployment_report
        }
        
        if report_type not in report_generators:
            raise ValueError(f"Unknown report type: {report_type}")
        
        return report_generators[report_type](**kwargs)
    
    @with_error_handling(error_code="COMPREHENSIVE_REPORT_ERROR", severity=ErrorSeverity.MEDIUM)
    def _generate_comprehensive_report(self, **kwargs) -> Dict[str, Any]:
        """Generate comprehensive strategy report"""
        
        strategy_definition = kwargs.get('strategy_definition', {})
        backtest_results = kwargs.get('backtest_results', {})
        validation_results = kwargs.get('validation_results')
        benchmark_results = kwargs.get('benchmark_results')
        optimization_result = kwargs.get('optimization_result')
        
        report = {
            'report_info': {
                'report_type': 'comprehensive',
                'generated_at': datetime.now().isoformat(),
                'strategy_name': strategy_definition.get('name', 'Unknown'),
                'report_version': '1.0'
            },
            'strategy_summary': self._create_strategy_summary(strategy_definition),
            'performance_analysis': self._create_performance_analysis(backtest_results),
            'statistical_validation': self._create_validation_summary(validation_results),
            'benchmark_analysis': self._create_benchmark_summary(benchmark_results),
            'optimization_analysis': self._create_optimization_summary(optimization_result),
            'risk_analysis': self._create_risk_analysis(backtest_results),
            'deployment_assessment': self._create_deployment_assessment(
                validation_results, benchmark_results, backtest_results
            ),
            'recommendations': self._generate_recommendations(
                validation_results, benchmark_results, backtest_results
            )
        }
        
        return report
    
    @with_error_handling(error_code="PERFORMANCE_REPORT_ERROR", severity=ErrorSeverity.MEDIUM)
    def _generate_performance_report(self, **kwargs) -> Dict[str, Any]:
        """Generate performance-focused report"""
        
        backtest_results = kwargs.get('backtest_results', {})
        
        return {
            'report_info': {
                'report_type': 'performance',
                'generated_at': datetime.now().isoformat(),
                'report_version': '1.0'
            },
            'performance_analysis': self._create_performance_analysis(backtest_results),
            'risk_analysis': self._create_risk_analysis(backtest_results),
            'trade_analysis': self._create_trade_analysis(backtest_results)
        }
    
    @with_error_handling(error_code="VALIDATION_REPORT_ERROR", severity=ErrorSeverity.MEDIUM)
    def _generate_validation_report(self, **kwargs) -> Dict[str, Any]:
        """Generate statistical validation report"""
        
        validation_results = kwargs.get('validation_results')
        backtest_results = kwargs.get('backtest_results', {})
        
        return {
            'report_info': {
                'report_type': 'validation',
                'generated_at': datetime.now().isoformat(),
                'report_version': '1.0'
            },
            'statistical_validation': self._create_validation_summary(validation_results),
            'performance_analysis': self._create_performance_analysis(backtest_results),
            'validation_details': self._create_validation_details(validation_results)
        }
    
    @with_error_handling(error_code="BENCHMARK_REPORT_ERROR", severity=ErrorSeverity.MEDIUM)
    def _generate_benchmark_report(self, **kwargs) -> Dict[str, Any]:
        """Generate benchmark comparison report"""
        
        benchmark_results = kwargs.get('benchmark_results')
        backtest_results = kwargs.get('backtest_results', {})
        
        return {
            'report_info': {
                'report_type': 'benchmark',
                'generated_at': datetime.now().isoformat(),
                'report_version': '1.0'
            },
            'benchmark_analysis': self._create_benchmark_summary(benchmark_results),
            'performance_analysis': self._create_performance_analysis(backtest_results),
            'benchmark_details': self._create_benchmark_details(benchmark_results)
        }
    
    @with_error_handling(error_code="DEPLOYMENT_REPORT_ERROR", severity=ErrorSeverity.MEDIUM)
    def _generate_deployment_report(self, **kwargs) -> Dict[str, Any]:
        """Generate deployment readiness report"""
        
        validation_results = kwargs.get('validation_results')
        benchmark_results = kwargs.get('benchmark_results')
        backtest_results = kwargs.get('backtest_results', {})
        
        return {
            'report_info': {
                'report_type': 'deployment',
                'generated_at': datetime.now().isoformat(),
                'report_version': '1.0'
            },
            'deployment_assessment': self._create_deployment_assessment(
                validation_results, benchmark_results, backtest_results
            ),
            'statistical_validation': self._create_validation_summary(validation_results),
            'benchmark_analysis': self._create_benchmark_summary(benchmark_results),
            'recommendations': self._generate_recommendations(
                validation_results, benchmark_results, backtest_results
            )
        }
    
    def _create_strategy_summary(self, strategy_definition: Dict[str, Any]) -> Dict[str, Any]:
        """Create strategy summary section"""
        
        return {
            'name': strategy_definition.get('name', 'Unknown'),
            'description': strategy_definition.get('description', 'No description provided'),
            'parameters': strategy_definition.get('parameters', {}),
            'parameter_count': len(strategy_definition.get('parameters', {})),
            'strategy_type': strategy_definition.get('type', 'Unknown'),
            'timeframe': strategy_definition.get('timeframe', 'Unknown'),
            'symbols': strategy_definition.get('symbols', []),
            'created_at': strategy_definition.get('created_at', datetime.now().isoformat())
        }
    
    def _create_performance_analysis(self, backtest_results: Dict[str, BacktestResult]) -> Dict[str, Any]:
        """Create performance analysis section"""
        
        if not backtest_results:
            return {'error': 'No backtest results available'}
        
        analysis = {
            'summary': {},
            'in_sample': {},
            'out_of_sample': {},
            'comparison': {}
        }
        
        # In-sample analysis
        if 'in_sample' in backtest_results:
            in_sample = backtest_results['in_sample']
            analysis['in_sample'] = self._format_performance_metrics(
                in_sample.metrics, in_sample.trades, 'In-Sample'
            )
        
        # Out-of-sample analysis
        if 'out_of_sample' in backtest_results:
            out_sample = backtest_results['out_of_sample']
            analysis['out_of_sample'] = self._format_performance_metrics(
                out_sample.metrics, out_sample.trades, 'Out-of-Sample'
            )
        
        # Performance comparison
        if 'in_sample' in backtest_results and 'out_of_sample' in backtest_results:
            analysis['comparison'] = self._compare_performance_metrics(
                backtest_results['in_sample'].metrics,
                backtest_results['out_of_sample'].metrics
            )
        
        # Summary statistics
        analysis['summary'] = self._create_performance_summary(backtest_results)
        
        return analysis
    
    def _format_performance_metrics(
        self, 
        metrics: Metrics, 
        trades: List[Any], 
        label: str
    ) -> Dict[str, Any]:
        """Format performance metrics for reporting"""
        
        formatted = {
            'label': label,
            'total_return': self._format_percentage(metrics.total_return),
            'sharpe_ratio': self._format_number(metrics.sharpe_ratio),
            'max_drawdown': self._format_percentage(metrics.max_drawdown),
            'win_rate': self._format_percentage(metrics.win_rate),
            'profit_factor': self._format_number(metrics.profit_factor),
            'trade_count': metrics.trade_count,
            'statistical_significance': self._format_number(metrics.statistical_significance)
        }
        
        # Add trade analysis if available
        if trades:
            formatted['trade_analysis'] = self._analyze_trades(trades)
        
        return formatted
    
    def _compare_performance_metrics(self, in_sample: Metrics, out_sample: Metrics) -> Dict[str, Any]:
        """Compare in-sample vs out-of-sample performance"""
        
        # profit_factor_ratioの計算を改善
        profit_factor_ratio = None
        if in_sample.profit_factor > 0:
            profit_factor_ratio = out_sample.profit_factor / in_sample.profit_factor
        elif in_sample.profit_factor == 0:
            profit_factor_ratio = None  # 定義できない場合
        else:
            profit_factor_ratio = None  # 負の値の場合も定義できない
        
        return {
            'return_decay': self._calculate_decay(in_sample.total_return, out_sample.total_return),
            'sharpe_decay': self._calculate_decay(in_sample.sharpe_ratio, out_sample.sharpe_ratio),
            'drawdown_change': out_sample.max_drawdown - in_sample.max_drawdown,
            'win_rate_change': out_sample.win_rate - in_sample.win_rate,
            'profit_factor_ratio': profit_factor_ratio,
            'trade_count_change': out_sample.trade_count - in_sample.trade_count
        }
    
    def _create_performance_summary(self, backtest_results: Dict[str, BacktestResult]) -> Dict[str, Any]:
        """Create performance summary"""
        
        summary = {
            'periods_analyzed': len(backtest_results),
            'total_trades': 0,
            'total_execution_time': 0,
            'performance_consistency': 'Unknown'
        }
        
        for period_name, result in backtest_results.items():
            summary['total_trades'] += len(result.trades)
            summary['total_execution_time'] += result.execution_time
        
        # Calculate performance consistency
        if 'in_sample' in backtest_results and 'out_of_sample' in backtest_results:
            in_sharpe = backtest_results['in_sample'].metrics.sharpe_ratio
            out_sharpe = backtest_results['out_of_sample'].metrics.sharpe_ratio
            
            if in_sharpe != 0:
                consistency_ratio = out_sharpe / in_sharpe
                if consistency_ratio >= 0.8:
                    summary['performance_consistency'] = 'High'
                elif consistency_ratio >= 0.6:
                    summary['performance_consistency'] = 'Medium'
                else:
                    summary['performance_consistency'] = 'Low'
        
        return summary
    
    def _create_validation_summary(self, validation_results: Optional[Any]) -> Dict[str, Any]:
        """Create statistical validation summary"""
        
        if validation_results is None:
            return {'error': 'No validation results available'}
        
        return {
            'is_statistically_valid': validation_results.is_statistically_valid,
            'certification_level': validation_results.certification_level.value,
            'performance_decay': {
                'decay_percentage': self._format_percentage(
                    validation_results.performance_decay.decay_percentage
                ),
                'is_acceptable': validation_results.performance_decay.is_acceptable,
                'warning_level': validation_results.performance_decay.warning_level.value
            },
            'significance_tests': [
                {
                    'test_name': test.test_name,
                    'p_value': self._format_number(test.p_value),
                    'is_significant': test.is_significant,
                    'statistic': self._format_number(test.statistic)
                }
                for test in validation_results.significance_tests
            ],
            'in_sample_metrics': self._format_metrics_for_validation(
                validation_results.in_sample_metrics
            ),
            'out_of_sample_metrics': self._format_metrics_for_validation(
                validation_results.out_of_sample_metrics
            )
        }
    
    def _create_benchmark_summary(self, benchmark_results: Optional[Any]) -> Dict[str, Any]:
        """Create benchmark comparison summary"""
        
        if benchmark_results is None:
            return {'error': 'No benchmark results available'}
        
        return {
            'strategy_name': benchmark_results.strategy_name,
            'benchmarks_compared': len(benchmark_results.benchmarks),
            'outperformance_summary': benchmark_results.outperformance_summary,
            'statistical_significance': benchmark_results.statistical_significance,
            'risk_adjusted_comparison': benchmark_results.risk_adjusted_comparison,
            'benchmark_details': [
                {
                    'name': benchmark.name,
                    'description': benchmark.description,
                    'total_return': self._format_percentage(benchmark.metrics.total_return),
                    'sharpe_ratio': self._format_number(benchmark.metrics.sharpe_ratio),
                    'max_drawdown': self._format_percentage(benchmark.metrics.max_drawdown)
                }
                for benchmark in benchmark_results.benchmarks
            ]
        }
    
    def _create_optimization_summary(self, optimization_result: Optional[Any]) -> Dict[str, Any]:
        """Create optimization summary"""
        
        if optimization_result is None:
            return {'message': 'No optimization performed'}
        
        return {
            'best_parameters': optimization_result.best_parameters,
            'best_metrics': self._format_metrics_for_validation(optimization_result.best_metrics),
            'optimization_time': self._format_number(optimization_result.optimization_time),
            'total_combinations': optimization_result.total_combinations,
            'convergence_info': {
                'trials_completed': len(optimization_result.all_results),
                'improvement_ratio': self._calculate_improvement_ratio(optimization_result)
            }
        }
    
    def _create_risk_analysis(self, backtest_results: Dict[str, BacktestResult]) -> Dict[str, Any]:
        """Create risk analysis section"""
        
        if not backtest_results:
            return {'error': 'No backtest results for risk analysis'}
        
        risk_analysis = {
            'drawdown_analysis': {},
            'volatility_analysis': {},
            'tail_risk_analysis': {},
            'consistency_analysis': {}
        }
        
        for period_name, result in backtest_results.items():
            returns = result.returns
            
            # Drawdown analysis
            drawdown_stats = self._analyze_drawdowns(returns)
            risk_analysis['drawdown_analysis'][period_name] = drawdown_stats
            
            # Volatility analysis
            volatility_stats = self._analyze_volatility(returns)
            risk_analysis['volatility_analysis'][period_name] = volatility_stats
            
            # Tail risk analysis
            tail_risk_stats = self._analyze_tail_risk(returns)
            risk_analysis['tail_risk_analysis'][period_name] = tail_risk_stats
        
        return risk_analysis
    
    def _create_deployment_assessment(
        self,
        validation_results: Optional[Any],
        benchmark_results: Optional[Any],
        backtest_results: Dict[str, BacktestResult]
    ) -> Dict[str, Any]:
        """Create deployment readiness assessment"""
        
        assessment = {
            'overall_readiness': 'Unknown',
            'readiness_score': 0,
            'critical_issues': [],
            'warnings': [],
            'strengths': [],
            'deployment_criteria': {}
        }
        
        score = 0
        max_score = 0
        
        # Statistical validation criteria
        if validation_results:
            max_score += 40
            if validation_results.is_statistically_valid:
                score += 40
                assessment['strengths'].append('Passes statistical validation')
            else:
                assessment['critical_issues'].append('Fails statistical validation')
            
            # Certification level
            cert_scores = {
                'GOLD': 10, 'SILVER': 7, 'BRONZE': 4, 'RED': 0
            }
            cert_score = cert_scores.get(validation_results.certification_level.value, 0)
            score += cert_score
            max_score += 10
            
            # Performance decay
            max_score += 20
            decay = validation_results.performance_decay.decay_percentage
            if decay <= 0.2:
                score += 20
                assessment['strengths'].append('Low performance decay')
            elif decay <= 0.5:
                score += 10
                assessment['warnings'].append('Moderate performance decay')
            else:
                assessment['critical_issues'].append('High performance decay')
        
        # Benchmark comparison
        if benchmark_results:
            max_score += 20
            outperformed = sum(benchmark_results.outperformance_summary.values())
            total_benchmarks = len(benchmark_results.benchmarks)
            
            if outperformed >= total_benchmarks * 0.8:
                score += 20
                assessment['strengths'].append('Outperforms most benchmarks')
            elif outperformed >= total_benchmarks * 0.5:
                score += 10
                assessment['strengths'].append('Outperforms some benchmarks')
            else:
                assessment['warnings'].append('Limited benchmark outperformance')
        
        # Risk metrics
        if 'out_of_sample' in backtest_results:
            max_score += 10
            out_sample_metrics = backtest_results['out_of_sample'].metrics
            
            if out_sample_metrics.max_drawdown <= 0.15:  # 15%
                score += 10
                assessment['strengths'].append('Acceptable risk levels')
            elif out_sample_metrics.max_drawdown <= 0.25:  # 25%
                score += 5
                assessment['warnings'].append('Moderate risk levels')
            else:
                assessment['critical_issues'].append('High risk levels')
        
        # Calculate final assessment
        readiness_score = (score / max_score * 100) if max_score > 0 else 0
        assessment['readiness_score'] = readiness_score
        
        if readiness_score >= 80:
            assessment['overall_readiness'] = 'Ready'
        elif readiness_score >= 60:
            assessment['overall_readiness'] = 'Conditional'
        else:
            assessment['overall_readiness'] = 'Not Ready'
        
        return assessment
    
    def _generate_recommendations(
        self,
        validation_results: Optional[Any],
        benchmark_results: Optional[Any],
        backtest_results: Dict[str, BacktestResult]
    ) -> List[str]:
        """Generate actionable recommendations"""
        
        recommendations = []
        
        # Statistical validation recommendations
        if validation_results:
            if not validation_results.is_statistically_valid:
                recommendations.append(
                    "Strategy requires re-optimization or redesign to pass statistical validation"
                )
            
            if validation_results.performance_decay.decay_percentage > 0.3:
                recommendations.append(
                    "Consider implementing walk-forward analysis to address performance decay"
                )
            
            if validation_results.certification_level.value == 'RED':
                recommendations.append(
                    "Strategy shows signs of overfitting - increase out-of-sample period"
                )
        
        # Benchmark recommendations
        if benchmark_results:
            outperformed = sum(benchmark_results.outperformance_summary.values())
            if outperformed == 0:
                recommendations.append(
                    "Strategy does not outperform any benchmarks - consider strategy enhancement"
                )
        
        # Risk recommendations
        if 'out_of_sample' in backtest_results:
            metrics = backtest_results['out_of_sample'].metrics
            
            if metrics.max_drawdown > 0.25:
                recommendations.append(
                    "Implement stricter risk management to reduce maximum drawdown"
                )
            
            if metrics.sharpe_ratio < 1.0:
                recommendations.append(
                    "Strategy shows poor risk-adjusted returns - consider volatility reduction"
                )
        
        if not recommendations:
            recommendations.append(
                "Strategy meets all criteria and is ready for deployment consideration"
            )
        
        return recommendations
    
    # Helper methods for formatting and calculations
    
    def _format_number(self, value: float, decimal_places: Optional[int] = None) -> str:
        """Format number for display"""
        if value is None or pd.isna(value):
            return "N/A"
        
        if abs(value) == float('inf'):
            return "∞" if value > 0 else "-∞"
        
        decimal_places = decimal_places or self.report_config['decimal_places']
        return f"{value:.{decimal_places}f}"
    
    def _format_percentage(self, value: float, decimal_places: int = 2) -> str:
        """Format percentage for display"""
        if value is None or pd.isna(value):
            return "N/A"
        
        if self.report_config['percentage_format']:
            return f"{value * 100:.{decimal_places}f}%"
        else:
            return self._format_number(value, decimal_places)
    
    def _calculate_decay(self, in_sample_value: float, out_sample_value: float) -> float:
        """Calculate performance decay"""
        if in_sample_value == 0:
            return 1.0 if out_sample_value < in_sample_value else 0.0
        
        return (in_sample_value - out_sample_value) / abs(in_sample_value)
    
    def _calculate_improvement_ratio(self, optimization_result: Any) -> Optional[float]:
        """Calculate optimization improvement ratio"""
        if not hasattr(optimization_result, 'all_results') or len(optimization_result.all_results) < 2:
            return 0.0
        
        results = optimization_result.all_results
        first_result = results[0]['metrics'].sharpe_ratio
        best_result = optimization_result.best_metrics.sharpe_ratio
        
        # first_resultが0の場合は改善率を定義できない
        if first_result == 0:
            return None
        
        return (best_result - first_result) / abs(first_result)
    
    def _format_metrics_for_validation(self, metrics: Metrics) -> Dict[str, str]:
        """Format metrics for validation display"""
        return {
            'total_return': self._format_percentage(metrics.total_return),
            'sharpe_ratio': self._format_number(metrics.sharpe_ratio),
            'max_drawdown': self._format_percentage(metrics.max_drawdown),
            'win_rate': self._format_percentage(metrics.win_rate),
            'profit_factor': self._format_number(metrics.profit_factor),
            'trade_count': str(metrics.trade_count)
        }
    
    def _analyze_trades(self, trades: List[Any]) -> Dict[str, Any]:
        """Analyze trade statistics"""
        if not trades:
            return {'message': 'No trades to analyze'}
        
        # Basic trade analysis
        pnls = [trade.pnl for trade in trades if hasattr(trade, 'pnl')]
        
        if not pnls:
            return {'message': 'No PnL data available'}
        
        winning_trades = [pnl for pnl in pnls if pnl > 0]
        losing_trades = [pnl for pnl in pnls if pnl < 0]
        
        return {
            'total_trades': len(trades),
            'winning_trades': len(winning_trades),
            'losing_trades': len(losing_trades),
            'average_win': sum(winning_trades) / len(winning_trades) if winning_trades else 0,
            'average_loss': sum(losing_trades) / len(losing_trades) if losing_trades else 0,
            'largest_win': max(pnls) if pnls else 0,
            'largest_loss': min(pnls) if pnls else 0
        }
    
    def _analyze_drawdowns(self, returns: pd.Series) -> Dict[str, Any]:
        """Analyze drawdown characteristics"""
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdowns = (cumulative - running_max) / running_max
        
        return {
            'max_drawdown': self._format_percentage(abs(drawdowns.min())),
            'average_drawdown': self._format_percentage(abs(drawdowns[drawdowns < 0].mean())),
            'drawdown_periods': len(drawdowns[drawdowns < 0]),
            'max_drawdown_duration': self._calculate_max_drawdown_duration(drawdowns)
        }
    
    def _analyze_volatility(self, returns: pd.Series) -> Dict[str, Any]:
        """Analyze volatility characteristics"""
        daily_vol = returns.std()
        annual_vol = daily_vol * (252 ** 0.5)
        
        return {
            'daily_volatility': self._format_percentage(daily_vol),
            'annual_volatility': self._format_percentage(annual_vol),
            'volatility_of_volatility': self._format_percentage(
                returns.rolling(30).std().std() if len(returns) > 30 else 0
            )
        }
    
    def _analyze_tail_risk(self, returns: pd.Series) -> Dict[str, Any]:
        """Analyze tail risk metrics"""
        return {
            'var_95': self._format_percentage(returns.quantile(0.05)),
            'var_99': self._format_percentage(returns.quantile(0.01)),
            'cvar_95': self._format_percentage(
                returns[returns <= returns.quantile(0.05)].mean()
            ),
            'skewness': self._format_number(returns.skew()),
            'kurtosis': self._format_number(returns.kurtosis())
        }
    
    def _calculate_max_drawdown_duration(self, drawdowns: pd.Series) -> int:
        """Calculate maximum drawdown duration"""
        is_drawdown = drawdowns < 0
        
        if not is_drawdown.any():
            return 0
        
        duration = 0
        max_duration = 0
        
        for is_dd in is_drawdown:
            if is_dd:
                duration += 1
                max_duration = max(max_duration, duration)
            else:
                duration = 0
        
        return max_duration
    
    def _create_trade_analysis(self, backtest_results: Dict[str, BacktestResult]) -> Dict[str, Any]:
        """Create detailed trade analysis"""
        
        if not backtest_results:
            return {'error': 'No backtest results for trade analysis'}
        
        trade_analysis = {}
        
        for period_name, result in backtest_results.items():
            trade_analysis[period_name] = self._analyze_trades(result.trades)
        
        return trade_analysis
    
    def _create_validation_details(self, validation_results: Optional[Any]) -> Dict[str, Any]:
        """Create detailed validation information"""
        
        if validation_results is None:
            return {'error': 'No validation results available'}
        
        return {
            'certification_criteria': {
                'statistical_significance_threshold': 0.05,
                'performance_decay_threshold': 0.3,
                'minimum_trade_count': 30
            },
            'test_results_summary': {
                'total_tests': len(validation_results.significance_tests),
                'passed_tests': sum(1 for test in validation_results.significance_tests if test.is_significant),
                'failed_tests': sum(1 for test in validation_results.significance_tests if not test.is_significant)
            }
        }
    
    def _create_benchmark_details(self, benchmark_results: Optional[Any]) -> Dict[str, Any]:
        """Create detailed benchmark comparison information"""
        
        if benchmark_results is None:
            return {'error': 'No benchmark results available'}
        
        return {
            'outperformance_analysis': {
                'total_benchmarks': len(benchmark_results.benchmarks),
                'outperformed_count': sum(benchmark_results.outperformance_summary.values()),
                'outperformance_rate': sum(benchmark_results.outperformance_summary.values()) / len(benchmark_results.benchmarks)
            },
            'risk_adjusted_ranking': self._calculate_risk_adjusted_ranking(benchmark_results)
        }
    
    def _calculate_risk_adjusted_ranking(self, benchmark_results: Any) -> List[Dict[str, Any]]:
        """Calculate risk-adjusted ranking of benchmarks"""
        
        rankings = []
        
        for benchmark in benchmark_results.benchmarks:
            # シャープレシオによるランキング
            sharpe_rank = benchmark.metrics.sharpe_ratio
            # ソルティノレシオ（負のリターンを考慮）
            sortino_ratio = self._calculate_sortino_ratio(benchmark.metrics)
            
            rankings.append({
                'name': benchmark.name,
                'sharpe_ratio': sharpe_rank,
                'sortino_ratio': sortino_ratio,
                'max_drawdown': benchmark.metrics.max_drawdown,
                'total_return': benchmark.metrics.total_return
            })
        
        # シャープレシオでソート
        rankings.sort(key=lambda x: x['sharpe_ratio'], reverse=True)
        
        return rankings
    
    def _calculate_sortino_ratio(self, metrics: Metrics) -> float:
        """Calculate Sortino ratio (placeholder implementation)"""
        # 実際の実装では負のリターンの標準偏差を使用
        # ここでは簡易実装としてシャープレシオを返す
        return metrics.sharpe_ratio