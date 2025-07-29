from typing import Dict, List, Optional, Any, Callable
import pandas as pd
import logging
from datetime import datetime

from ..core.models import Strategy, BacktestResult, ValidationResult, Metrics, ValidationStatus, CertificationLevel
from ..core.config import Config
from ..core.factory import StrategyFlixComponentManager
from ..core.exceptions import StatisticalValidationError, InsufficientSampleSizeError
from ..research.vectorbt_engine import StrategySignals

logger = logging.getLogger(__name__)


class StrategyService:
    """
    High-level strategy service
    
    Orchestrates the complete workflow from strategy development
    to statistical validation and deployment readiness assessment.
    """
    
    def __init__(self, config: Config):
        self.config = config
        self.component_manager = StrategyFlixComponentManager(config)
    
    def _create_default_validation_result(self, strategy_name: str) -> Any:
        """
        Create a default validation result when statistical validation fails
        
        Args:
            strategy_name: Name of the strategy
            
        Returns:
            Default validation result object
        """
        from ..core.models import ValidationResult, Metrics, PerformanceDecay
        
        # Create default metrics
        default_metrics = Metrics(
            sharpe_ratio=0.0,
            max_drawdown=0.0,
            total_return=0.0,
            volatility=0.0,
            calmar_ratio=0.0,
            sortino_ratio=0.0
        )
        
        # Create default performance decay
        default_decay = PerformanceDecay(
            decay_percentage=1.0,  # 100% decay indicates complete failure
            is_acceptable=False
        )
        
        # Create default validation result
        default_result = ValidationResult(
            strategy_id=strategy_name,
            is_statistically_valid=False,
            certification_level=CertificationLevel.RED,
            in_sample_metrics=default_metrics,
            out_of_sample_metrics=default_metrics,
            performance_decay=default_decay,
            significance_tests=[],
            warnings=[f"Statistical validation failed for {strategy_name}"]
        )
        
        logger.warning(f"Created default validation result for {strategy_name} due to validation failure")
        return default_result
    
    def _create_default_benchmark_result(self, strategy_name: str) -> Any:
        """
        Create a default benchmark result when benchmark comparison fails
        
        Args:
            strategy_name: Name of the strategy
            
        Returns:
            Default benchmark result object
        """
        # Create a simple default benchmark result
        default_result = type('DefaultBenchmarkResult', (), {
            'strategy_name': strategy_name,
            'outperformance_summary': {},
            'benchmark_metrics': {},
            'comparison_metrics': {},
            'warnings': [f"Benchmark comparison failed for {strategy_name}"]
        })()
        
        logger.warning(f"Created default benchmark result for {strategy_name} due to comparison failure")
        return default_result

    def _get_price_column(self, data: pd.DataFrame) -> str:
        """
        Safely select the price column from the data
        
        Args:
            data: DataFrame containing market data
            
        Returns:
            str: Name of the selected price column
            
        Raises:
            ValueError: If no suitable price column is found
        """
        # Priority order for price column names
        price_columns = ['close', 'Close', 'price', 'Price', 'last', 'Last']
        
        # Check for exact matches
        for col in price_columns:
            if col in data.columns:
                return col
        
        # If no price column found, raise error
        available_columns = list(data.columns)
        raise ValueError(
            f"No suitable price column found. Available columns: {available_columns}. "
            f"Expected one of: {price_columns}"
        )
    
    def _get_split_id(self, data_split) -> str:
        """
        Safely get split_id from data_split object
        
        Args:
            data_split: DataSplit object or similar
            
        Returns:
            str: Split ID or default value
        """
        if hasattr(data_split, 'split_id'):
            return data_split.split_id
        else:
            # Generate a default split_id based on current timestamp
            return f"default_split_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
    def develop_and_validate_strategy(
        self,
        strategy_definition: Dict[str, Any],
        data: pd.DataFrame,
        signal_generator: Callable,
        enable_optimization: bool = False,
        param_space: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Develop and validate a strategy with comprehensive statistical testing
        
        Args:
            strategy_definition: Strategy configuration dictionary
            data: Historical market data
            signal_generator: Function to generate trading signals
            enable_optimization: Whether to enable parameter optimization
            param_space: Parameter space for optimization
            
        Returns:
            Dict[str, Any]: Comprehensive strategy development results
        """
        logger.info(f"Starting strategy development: {strategy_definition['name']}")
        
        # 1. Data preparation and splitting
        try:
            split_manager = self.component_manager.get_data_provider('split_manager')
            data_split = split_manager.create_split(
                data=data,
                split_type=strategy_definition.get('split_type', 'HOLD_OUT'),
                train_ratio=strategy_definition.get('train_ratio', 0.7)
            )
            
            split_id = self._get_split_id(data_split)
            train_data = split_manager.get_train_data(data, split_id)
            test_data = split_manager.get_test_data(data, split_id)
            
            logger.info(f"Data splitting completed successfully for {strategy_definition['name']}")
        except Exception as e:
            logger.error(f"Data splitting failed for {strategy_definition['name']}: {str(e)}")
            raise ValueError(f"Failed to split data for strategy {strategy_definition['name']}: {str(e)}")
        
        # 2. Parameter optimization (if enabled)
        parameters = strategy_definition.get('parameters', {})
        optimization_result = None
        
        if enable_optimization and param_space:
            try:
                optimization_result = self._optimize_parameters(
                    strategy_definition, train_data, test_data,
                    signal_generator, param_space
                )
                parameters = optimization_result.best_parameters
                logger.info(f"Parameter optimization completed for {strategy_definition['name']}")
            except Exception as e:
                logger.warning(f"Parameter optimization failed for {strategy_definition['name']}: {str(e)}. Using default parameters.")
                # Ensure parameters are set to default values to avoid runtime errors
                parameters = strategy_definition.get('parameters', {})
        
        # 3. Backtest execution
        try:
            backtest_results = self._execute_backtests(
                strategy_definition, train_data, test_data,
                signal_generator, parameters
            )
            logger.info(f"Backtest execution completed for {strategy_definition['name']}")
        except Exception as e:
            logger.error(f"Backtest execution failed for {strategy_definition['name']}: {str(e)}")
            raise RuntimeError(f"Failed to execute backtests for strategy {strategy_definition['name']}: {str(e)}")
        
        # 4. Statistical validation
        try:
            validation_results = self._perform_statistical_validation(
                strategy_definition['name'],
                backtest_results['in_sample'],
                backtest_results['out_of_sample']
            )
            logger.info(f"Statistical validation completed for {strategy_definition['name']}")
        except (StatisticalValidationError, InsufficientSampleSizeError) as e:
            logger.error(f"Statistical validation failed for {strategy_definition['name']}: {str(e)}")
            # Return a default validation result to prevent system crash
            validation_results = self._create_default_validation_result(strategy_definition['name'])
        except Exception as e:
            logger.error(f"Unexpected error in statistical validation for {strategy_definition['name']}: {str(e)}")
            validation_results = self._create_default_validation_result(strategy_definition['name'])
        
        # 5. Benchmark comparison
        try:
            price_column = self._get_price_column(data)
            benchmark_results = self._compare_with_benchmarks(
                strategy_definition['name'],
                backtest_results['out_of_sample'].returns,
                data[price_column]
            )
            logger.info(f"Benchmark comparison completed for {strategy_definition['name']}")
        except Exception as e:
            logger.error(f"Benchmark comparison failed for {strategy_definition['name']}: {str(e)}")
            # Create a default benchmark result to prevent system crash
            benchmark_results = self._create_default_benchmark_result(strategy_definition['name'])
        
        # 6. Generate comprehensive report
        final_report = self._generate_strategy_report(
            strategy_definition=strategy_definition,
            optimization_result=optimization_result,
            backtest_results=backtest_results,
            validation_results=validation_results,
            benchmark_results=benchmark_results
        )
        
        logger.info(f"Strategy development completed: {strategy_definition['name']}")
        return final_report


    def batch_strategy_comparison(
        self,
        strategy_definitions: List[Dict[str, Any]],
        data: pd.DataFrame,
        signal_generators: Dict[str, Callable]
    ) -> Dict[str, Any]:
        """
        Compare multiple strategies with statistical corrections
        
        Args:
            strategy_definitions: List of strategy configurations
            data: Historical market data
            signal_generators: Dictionary of signal generation functions
            
        Returns:
            Dict[str, Any]: Comprehensive comparison results
        """
        logger.info(f"Starting batch comparison of {len(strategy_definitions)} strategies")
        
        # Develop all strategies
        strategy_results = {}
        for strategy_def in strategy_definitions:
            strategy_name = strategy_def['name']
            signal_gen = signal_generators.get(strategy_name)
            
            if not signal_gen:
                logger.warning(f"No signal generator found for {strategy_name}")
                continue
            
            try:
                result = self.develop_and_validate_strategy(
                    strategy_def, data, signal_gen, 
                    enable_optimization=False  # Skip individual optimization
                )
                strategy_results[strategy_name] = result
                logger.info(f"Successfully developed strategy: {strategy_name}")
            except Exception as e:
                logger.error(f"Strategy {strategy_name} failed: {str(e)}")
                # Create a default result for failed strategies to maintain consistency
                strategy_results[strategy_name] = {
                    'strategy_definition': strategy_def,
                    'error': str(e),
                    'status': 'failed',
                    'validation_results': self._create_default_validation_result(strategy_name),
                    'benchmark_results': self._create_default_benchmark_result(strategy_name)
                }
                continue
        
        # Apply multiple testing corrections
        corrected_results = self._apply_multiple_testing_corrections(strategy_results)
        
        # Generate ranking and recommendations
        ranking = self._rank_strategies(corrected_results)
        
        return {
            'individual_results': corrected_results,
            'ranking': ranking,
            'summary': self._generate_comparison_summary(corrected_results, ranking),
            'recommendations': self._generate_deployment_recommendations(ranking)
        }
    
    def _optimize_parameters(
        self,
        strategy_definition: Dict[str, Any],
        train_data: pd.DataFrame,
        test_data: pd.DataFrame,
        signal_generator: Callable,
        param_space: Dict[str, Any]
    ) -> Any:
        """Parameter optimization using Optuna"""
        vectorbt_engine = self.component_manager.get_engine('vectorbt')
        optuna_optimizer = self.component_manager.get_engine('optuna')
        
        # Create strategy template
        strategy_template = Strategy(
            id=f"template_{strategy_definition['name']}",
            name=strategy_definition['name'],
            parameters=strategy_definition.get('parameters', {}),
            validation_status=ValidationStatus.IN_PROGRESS,
            certification_level=CertificationLevel.RED,
            created_at=datetime.now()
        )
        
        return optuna_optimizer.optimize_with_in_sample_constraint(
            vectorbt_engine=vectorbt_engine,
            strategy_template=strategy_template,
            in_sample_data=train_data,
            out_sample_data=test_data,
            signal_generator=signal_generator,
            param_space=param_space,
            n_trials=strategy_definition.get('optimization_trials', 100)
        )
    
    def _execute_backtests(
        self,
        strategy_definition: Dict[str, Any],
        train_data: pd.DataFrame,
        test_data: pd.DataFrame,
        signal_generator: Callable,
        parameters: Dict[str, Any]
    ) -> Dict[str, BacktestResult]:
        """Execute backtests on both in-sample and out-of-sample data"""
        vectorbt_engine = self.component_manager.get_engine('vectorbt')
        
        results = {}
        
        for data_type, data_df in [('in_sample', train_data), ('out_of_sample', test_data)]:
            strategy = Strategy(
                id=f"{strategy_definition['name']}_{data_type}",
                name=f"{strategy_definition['name']}_{data_type}",
                parameters=parameters,
                validation_status=ValidationStatus.COMPLETED,
                certification_level=CertificationLevel.BRONZE,
                created_at=datetime.now()
            )
            
            signals = vectorbt_engine.create_strategy_signals(
                data_df, signal_generator, parameters
            )
            
            results[data_type] = vectorbt_engine.run_backtest(
                strategy, data_df, signals
            )
        
        return results
    
    def _perform_statistical_validation(
        self,
        strategy_name: str,
        in_sample_result: BacktestResult,
        out_of_sample_result: BacktestResult
    ) -> Any:
        """Perform comprehensive statistical validation"""
        statistical_validator = self.component_manager.get_validator('statistical')
        
        return statistical_validator.validate_out_of_sample(
            strategy_id=strategy_name,
            in_sample_returns=in_sample_result.returns,
            out_of_sample_returns=out_of_sample_result.returns
        )
    
    def _compare_with_benchmarks(
        self,
        strategy_name: str,
        strategy_returns: pd.Series,
        price_data: pd.Series
    ) -> Any:
        """Compare strategy with standard benchmarks"""
        benchmark_comparator = self.component_manager.get_validator('benchmark')
        
        return benchmark_comparator.compare_with_benchmarks(
            strategy_name=strategy_name,
            strategy_returns=strategy_returns,
            price_data=price_data
        )
    
    def _apply_multiple_testing_corrections(
        self,
        strategy_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Apply Bonferroni correction for multiple strategy testing"""
        quality_manager = self.component_manager.get_validator('quality')
        
        # Extract p-values from all strategies
        p_values = []
        strategy_names = []
        
        for name, result in strategy_results.items():
            if 'validation_results' in result:
                for test in result['validation_results'].significance_tests:
                    p_values.append(test.p_value)
                    strategy_names.append(f"{name}_{test.test_name}")
        
        if p_values:
            correction_result = quality_manager.apply_multiple_testing_correction(
                p_values, method="bonferroni"
            )
            
            # Update strategy results with corrected significance
            # This is a simplified implementation - in practice, you'd want more sophisticated mapping
            for name, result in strategy_results.items():
                result['multiple_testing_correction'] = {
                    'original_alpha': correction_result.original_alpha,
                    'corrected_alpha': correction_result.corrected_alpha,
                    'method': correction_result.method
                }
        
        return strategy_results
    
    def _rank_strategies(self, strategy_results: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Rank strategies based on comprehensive scoring"""
        rankings = []
        
        for name, result in strategy_results.items():
            if 'validation_results' not in result:
                continue
            
            validation = result['validation_results']
            benchmark = result.get('benchmark_results', {})
            
            # Calculate composite score
            score = self._calculate_composite_score(validation, benchmark)
            
            rankings.append({
                'strategy_name': name,
                'composite_score': score,
                'certification_level': validation.certification_level.value,
                'is_statistically_valid': validation.is_statistically_valid,
                'performance_decay': validation.performance_decay.decay_percentage,
                'out_of_sample_sharpe': validation.out_of_sample_metrics.sharpe_ratio
            })
        
        # Sort by composite score (descending)
        rankings.sort(key=lambda x: x['composite_score'], reverse=True)
        
        return rankings
    
    def _calculate_composite_score(self, validation_result: Any, benchmark_result: Any) -> float:
        """Calculate composite strategy score"""
        score = 0
        
        # Statistical validity (40% weight)
        if validation_result.is_statistically_valid:
            score += 40
        
        # Certification level (30% weight)
        cert_scores = {'GOLD': 30, 'SILVER': 20, 'BRONZE': 10, 'RED': 0}
        score += cert_scores.get(validation_result.certification_level.value, 0)
        
        # Performance decay (20% weight)
        decay_score = max(0, 20 * (1 - validation_result.performance_decay.decay_percentage))
        score += decay_score
        
        # Benchmark outperformance (10% weight)
        if benchmark_result and hasattr(benchmark_result, 'outperformance_summary'):
            outperformance_summary = benchmark_result.outperformance_summary
            if outperformance_summary and len(outperformance_summary) > 0:
                outperformance_rate = sum(outperformance_summary.values()) / len(outperformance_summary)
                score += 10 * outperformance_rate
            else:
                # If no outperformance data available, don't add any score
                pass
        
        return score
    
    def _generate_strategy_report(self, **kwargs) -> Dict[str, Any]:
        """Generate comprehensive strategy report"""
        return {
            'strategy_definition': kwargs['strategy_definition'],
            'optimization_result': kwargs.get('optimization_result'),
            'backtest_results': kwargs['backtest_results'],
            'validation_results': kwargs['validation_results'],
            'benchmark_results': kwargs['benchmark_results'],
            'deployment_readiness': self._assess_deployment_readiness(kwargs['validation_results']),
            'generated_at': datetime.now().isoformat()
        }
    
    def _assess_deployment_readiness(self, validation_result: Any) -> Dict[str, Any]:
        """Assess if strategy is ready for deployment"""
        is_ready = (
            validation_result.is_statistically_valid and
            validation_result.certification_level.value in ['GOLD', 'SILVER'] and
            validation_result.performance_decay.is_acceptable
        )
        
        recommendations = []
        if not validation_result.is_statistically_valid:
            recommendations.append("Strategy lacks statistical validity")
        if validation_result.certification_level.value in ['BRONZE', 'RED']:
            recommendations.append("Improve strategy performance metrics")
        if not validation_result.performance_decay.is_acceptable:
            recommendations.append("Reduce performance decay between in-sample and out-of-sample")
        
        return {
            'is_deployment_ready': is_ready,
            'confidence_level': validation_result.certification_level.value,
            'recommendations': recommendations
        }
    
    def _generate_comparison_summary(self, results: Dict[str, Any], rankings: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate summary of strategy comparison"""
        total_strategies = len(results)
        deployment_ready = sum(1 for r in rankings if r.get('certification_level') in ['GOLD', 'SILVER'])
        
        return {
            'total_strategies_tested': total_strategies,
            'deployment_ready_count': deployment_ready,
            'deployment_ready_rate': deployment_ready / total_strategies if total_strategies > 0 else 0,
            'best_strategy': rankings[0]['strategy_name'] if rankings else None,
            'average_composite_score': sum(r['composite_score'] for r in rankings) / len(rankings) if rankings else 0
        }
    
    def _generate_deployment_recommendations(self, rankings: List[Dict[str, Any]]) -> List[str]:
        """Generate deployment recommendations"""
        if not rankings:
            return ["No strategies available for deployment"]
        
        recommendations = []
        
        # Top performer
        top_strategy = rankings[0]
        if top_strategy['certification_level'] in ['GOLD', 'SILVER']:
            recommendations.append(f"Primary recommendation: Deploy {top_strategy['strategy_name']} (Score: {top_strategy['composite_score']:.1f})")
        
        # Alternative strategies
        alternatives = [r for r in rankings[1:3] if r['certification_level'] in ['GOLD', 'SILVER']]
        for alt in alternatives:
            recommendations.append(f"Alternative: {alt['strategy_name']} (Score: {alt['composite_score']:.1f})")
        
        # Risk warnings
        high_decay_strategies = [r for r in rankings if r['performance_decay'] > 0.3]
        if high_decay_strategies:
            recommendations.append(f"Warning: {len(high_decay_strategies)} strategies show concerning performance decay")
        
        return recommendations