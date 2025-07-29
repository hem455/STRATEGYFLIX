"""
Strategy orchestration service

Separated from StrategyService to follow Single Responsibility Principle.
This service focuses purely on orchestrating strategy development workflows.
"""

from typing import Dict, List, Optional, Any, Callable
import pandas as pd
import logging
from datetime import datetime

from ..core.models import Strategy, BacktestResult, ValidationResult, Metrics
from ..core.config import Config
from ..core.factory import StrategyFlixComponentManager
from ..core.exceptions import StrategyFlixError
from .base_service import StrategyServiceBase, ServiceResult
from ..core.error_handling import with_error_handling, ErrorSeverity
from ..core.validation import ValidationResult as CoreValidationResult

logger = logging.getLogger(__name__)


class StrategyOrchestrator(StrategyServiceBase):
    """
    Strategy workflow orchestration service
    
    Coordinates the complete strategy development pipeline:
    1. Data preparation and splitting
    2. Parameter optimization
    3. Backtest execution
    4. Statistical validation
    5. Benchmark comparison
    """
    
    def __init__(self, config: Config):
        component_manager = StrategyFlixComponentManager(config)
        super().__init__(component_manager)
        self.config = config
    
    def _validate_inputs(self, **kwargs) -> CoreValidationResult:
        """Validate orchestration inputs"""
        result = CoreValidationResult(is_valid=True, errors=[], warnings=[], info=[])
        
        # Validate strategy definition
        strategy_definition = kwargs.get('strategy_definition')
        if not strategy_definition:
            result.add_error("strategy_definition is required")
            return result
        
        strategy_validation = self._validate_strategy_definition(strategy_definition)
        if not strategy_validation.is_valid:
            result.errors.extend(strategy_validation.errors)
            result.warnings.extend(strategy_validation.warnings)
        
        # Validate data
        data = kwargs.get('data')
        if data is None:
            result.add_error("data is required")
        else:
            data_validation = self._validate_data(data)
            if not data_validation.is_valid:
                result.errors.extend(data_validation.errors)
                result.warnings.extend(data_validation.warnings)
        
        # Validate signal generator
        signal_generator = kwargs.get('signal_generator')
        if not callable(signal_generator):
            result.add_error("signal_generator must be callable")
        
        return result
    
    def _execute(self, **kwargs) -> Dict[str, Any]:
        """Execute strategy development orchestration"""
        
        strategy_definition = kwargs['strategy_definition']
        data = kwargs['data']
        signal_generator = kwargs['signal_generator']
        param_space = kwargs.get('param_space', {})
        enable_optimization = kwargs.get('enable_optimization', False)
        
        self.logger.info(f"Starting strategy orchestration: {strategy_definition['name']}")
        
        # 1. Data preparation and splitting
        train_data, test_data, split_info = self._prepare_data(strategy_definition, data)
        
        # 2. Parameter optimization (if enabled)
        optimized_params, optimization_result = self._handle_optimization(
            strategy_definition, train_data, test_data, signal_generator, 
            param_space, enable_optimization
        )
        
        # 3. Backtest execution
        backtest_results = self._execute_backtests(
            strategy_definition, train_data, test_data, 
            signal_generator, optimized_params
        )
        
        # 4. Statistical validation
        validation_results = self._perform_validation(
            strategy_definition['name'],
            backtest_results
        )
        
        # 5. Benchmark comparison
        benchmark_results = self._perform_benchmark_comparison(
            strategy_definition['name'],
            backtest_results,
            data
        )
        
        # 6. Generate final report
        final_report = self._generate_orchestration_report(
            strategy_definition=strategy_definition,
            split_info=split_info,
            optimization_result=optimization_result,
            backtest_results=backtest_results,
            validation_results=validation_results,
            benchmark_results=benchmark_results
        )
        
        self.logger.info(f"Strategy orchestration completed: {strategy_definition['name']}")
        return final_report
    
    @with_error_handling(error_code="DATA_PREPARATION_ERROR", severity=ErrorSeverity.HIGH)
    def _prepare_data(self, strategy_definition: Dict[str, Any], data: pd.DataFrame) -> tuple:
        """Prepare and split data for strategy development"""
        
        split_manager = self.component_manager.get_data_provider('split_manager')
        
        data_split = split_manager.create_split(
            data=data,
            split_type=strategy_definition.get('split_type', 'HOLD_OUT'),
            train_ratio=strategy_definition.get('train_ratio', 0.7)
        )
        
        split_id = self._get_split_id(data_split)
        train_data = split_manager.get_train_data(data, split_id)
        test_data = split_manager.get_test_data(data, split_id)
        
        split_info = {
            'split_type': strategy_definition.get('split_type', 'HOLD_OUT'),
            'train_ratio': strategy_definition.get('train_ratio', 0.7),
            'train_size': len(train_data),
            'test_size': len(test_data),
            'split_id': split_id
        }
        
        self.logger.info(f"Data prepared - Train: {len(train_data)}, Test: {len(test_data)}")
        return train_data, test_data, split_info
    
    @with_error_handling(error_code="OPTIMIZATION_ERROR", severity=ErrorSeverity.MEDIUM, reraise=False)
    def _handle_optimization(
        self,
        strategy_definition: Dict[str, Any],
        train_data: pd.DataFrame,
        test_data: pd.DataFrame,
        signal_generator: Callable,
        param_space: Dict[str, Any],
        enable_optimization: bool
    ) -> tuple:
        """Handle parameter optimization"""
        
        optimized_params = strategy_definition.get('parameters', {})
        optimization_result = None
        
        if enable_optimization and param_space:
            try:
                optimization_result = self._optimize_parameters(
                    strategy_definition, train_data, test_data,
                    signal_generator, param_space
                )
                optimized_params = optimization_result.best_parameters
                self.logger.info(f"Parameter optimization completed for {strategy_definition['name']}")
                
            except Exception as e:
                self.logger.warning(f"Parameter optimization failed: {e}. Using default parameters.")
                # Continue with default parameters
        
        return optimized_params, optimization_result
    
    @with_error_handling(error_code="BACKTEST_EXECUTION_ERROR", severity=ErrorSeverity.HIGH)
    def _execute_backtests(
        self,
        strategy_definition: Dict[str, Any],
        train_data: pd.DataFrame,
        test_data: pd.DataFrame,
        signal_generator: Callable,
        optimized_params: Dict[str, Any]
    ) -> Dict[str, BacktestResult]:
        """Execute backtests on train and test data"""
        
        vectorbt_engine = self.component_manager.get_engine('vectorbt')
        
        # Create strategy objects
        base_strategy = Strategy(
            id=f"strategy_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            name=strategy_definition['name'],
            parameters=optimized_params
        )
        
        # In-sample backtest
        train_signals = vectorbt_engine.create_strategy_signals(
            train_data, signal_generator, optimized_params
        )
        in_sample_result = vectorbt_engine.run_backtest(base_strategy, train_data, train_signals)
        
        # Out-of-sample backtest
        test_signals = vectorbt_engine.create_strategy_signals(
            test_data, signal_generator, optimized_params
        )
        out_sample_result = vectorbt_engine.run_backtest(base_strategy, test_data, test_signals)
        
        backtest_results = {
            'in_sample': in_sample_result,
            'out_of_sample': out_sample_result
        }
        
        self.logger.info(f"Backtests completed for {strategy_definition['name']}")
        return backtest_results
    
    @with_error_handling(error_code="STATISTICAL_VALIDATION_ERROR", severity=ErrorSeverity.HIGH)
    def _perform_validation(
        self,
        strategy_name: str,
        backtest_results: Dict[str, BacktestResult]
    ) -> Any:
        """Perform statistical validation"""
        
        statistical_validator = self.component_manager.get_validator('statistical')
        
        validation_results = statistical_validator.validate_out_of_sample(
            strategy_id=strategy_name,
            in_sample_returns=backtest_results['in_sample'].returns,
            out_of_sample_returns=backtest_results['out_of_sample'].returns
        )
        
        self.logger.info(f"Statistical validation completed: {validation_results.certification_level.value}")
        return validation_results
    
    @with_error_handling(error_code="BENCHMARK_COMPARISON_ERROR", severity=ErrorSeverity.MEDIUM, reraise=False)
    def _perform_benchmark_comparison(
        self,
        strategy_name: str,
        backtest_results: Dict[str, BacktestResult],
        data: pd.DataFrame
    ) -> Optional[Any]:
        """Perform benchmark comparison"""
        
        try:
            benchmark_comparator = self.component_manager.get_validator('benchmark')
            price_column = self._get_price_column(data)
            
            benchmark_results = benchmark_comparator.compare_with_benchmarks(
                strategy_name=strategy_name,
                strategy_returns=backtest_results['out_of_sample'].returns,
                price_data=data[price_column]
            )
            
            self.logger.info(f"Benchmark comparison completed for {strategy_name}")
            return benchmark_results
            
        except Exception as e:
            self.logger.warning(f"Benchmark comparison failed: {e}")
            return None
    
    def _generate_orchestration_report(
        self,
        strategy_definition: Dict[str, Any],
        split_info: Dict[str, Any],
        optimization_result: Optional[Any],
        backtest_results: Dict[str, BacktestResult],
        validation_results: Any,
        benchmark_results: Optional[Any]
    ) -> Dict[str, Any]:
        """Generate comprehensive orchestration report"""
        
        report = {
            'strategy_definition': strategy_definition,
            'orchestration_info': {
                'status': 'COMPLETED',
                'data_split': split_info,
                'optimization_performed': optimization_result is not None,
                'benchmark_comparison_performed': benchmark_results is not None,
                'generated_at': datetime.now().isoformat()
            },
            'optimization_result': optimization_result,
            'backtest_results': {
                'in_sample': {
                    'metrics': backtest_results['in_sample'].metrics,
                    'trade_count': len(backtest_results['in_sample'].trades),
                    'execution_time': backtest_results['in_sample'].execution_time
                },
                'out_of_sample': {
                    'metrics': backtest_results['out_of_sample'].metrics,
                    'trade_count': len(backtest_results['out_of_sample'].trades),
                    'execution_time': backtest_results['out_of_sample'].execution_time
                }
            },
            'validation_results': validation_results,
            'benchmark_results': benchmark_results,
            'deployment_readiness': self._assess_deployment_readiness(
                validation_results, benchmark_results
            )
        }
        
        return report
    
    def _assess_deployment_readiness(
        self,
        validation_results: Any,
        benchmark_results: Optional[Any]
    ) -> Dict[str, Any]:
        """Assess strategy deployment readiness"""
        
        is_deployment_ready = validation_results.is_statistically_valid
        confidence_level = validation_results.certification_level.value
        
        recommendations = []
        
        if not validation_results.is_statistically_valid:
            recommendations.append("Strategy failed statistical validation")
            is_deployment_ready = False
        
        if validation_results.performance_decay.decay_percentage > 0.5:
            recommendations.append("High performance decay detected")
            is_deployment_ready = False
        
        if benchmark_results is None:
            recommendations.append("Benchmark comparison unavailable")
        elif hasattr(benchmark_results, 'outperformance_summary'):
            outperformed_count = sum(benchmark_results.outperformance_summary.values())
            if outperformed_count == 0:
                recommendations.append("Strategy does not outperform any benchmarks")
                is_deployment_ready = False
        
        if not recommendations:
            recommendations.append("Strategy passes all validation criteria")
        
        return {
            'is_deployment_ready': is_deployment_ready,
            'confidence_level': confidence_level,
            'recommendations': recommendations
        }
    
    def _get_price_column(self, data: pd.DataFrame) -> str:
        """Get price column from data"""
        price_columns = ['close', 'Close', 'price', 'Price', 'last', 'Last']
        
        for col in price_columns:
            if col in data.columns:
                return col
        
        raise ValueError(f"No price column found. Available columns: {list(data.columns)}")
    
    def _get_split_id(self, data_split) -> str:
        """Get split ID from data split object"""
        if hasattr(data_split, 'split_id'):
            return data_split.split_id
        elif hasattr(data_split, 'id'):
            return data_split.id
        else:
            return f"split_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    def _optimize_parameters(
        self,
        strategy_definition: Dict[str, Any],
        train_data: pd.DataFrame,
        test_data: pd.DataFrame,
        signal_generator: Callable,
        param_space: Dict[str, Any]
    ) -> Any:
        """Optimize strategy parameters"""
        
        optuna_optimizer = self.component_manager.get_engine('optuna')
        
        def objective_function(params):
            try:
                vectorbt_engine = self.component_manager.get_engine('vectorbt')
                signals = vectorbt_engine.create_strategy_signals(train_data, signal_generator, params)
                
                strategy = Strategy(
                    id=f"opt_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                    name=strategy_definition['name'],
                    parameters=params
                )
                
                result = vectorbt_engine.run_backtest(strategy, train_data, signals)
                return result.metrics.sharpe_ratio
                
            except Exception as e:
                self.logger.warning(f"Objective function failed: {e}")
                return float('-inf')
        
        return optuna_optimizer.optimize_parameters(
            objective_function=objective_function,
            param_space=param_space,
            n_trials=strategy_definition.get('optimization_trials', 100)
        )