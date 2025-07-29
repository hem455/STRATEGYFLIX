from typing import Dict, List, Optional, Tuple, Any, Callable, Union
import pandas as pd
import numpy as np
import optuna
from optuna.samplers import TPESampler, CmaEsSampler
from optuna.pruners import MedianPruner, SuccessiveHalvingPruner
import logging
from dataclasses import dataclass
from datetime import datetime
import pickle
import json
from concurrent.futures import ThreadPoolExecutor
import threading

from ..core.models import Strategy, Metrics
from ..core.config import StatisticalConfig
from ..core.exceptions import InsufficientSampleSizeError
from ..validation.statistical_validator import StatisticalValidator
from .vectorbt_engine import VectorbtEngine, StrategySignals

logger = logging.getLogger(__name__)


@dataclass
class OptimizationConstraints:
    """統計的制約条件"""
    min_trades: int = 30
    max_drawdown_limit: float = 0.3
    min_sharpe_ratio: float = 0.5
    min_win_rate: float = 0.3
    max_performance_decay: float = 0.5
    require_statistical_significance: bool = True


@dataclass
class OptunaOptimizationResult:
    """Optuna最適化結果"""
    study: optuna.Study
    best_trial: optuna.Trial
    best_parameters: Dict[str, Any]
    best_value: float
    best_metrics: Metrics
    optimization_history: List[Dict[str, Any]]
    statistical_validation: Optional[Dict[str, Any]]
    execution_time: float
    total_trials: int
    successful_trials: int


class OptunaOptimizer:
    """
    Optuna最適化エンジン
    
    ベイズ最適化によるパラメータ調整、In-Sample期間限定最適化、
    統計的制約の適用機能を提供
    """
    
    def __init__(
        self, 
        config: StatisticalConfig,
        study_name: Optional[str] = None,
        storage: Optional[str] = None
    ):
        self.config = config
        self.study_name = study_name or f"optuna_study_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.storage = storage
        self.constraints = OptimizationConstraints()
        self.validator = StatisticalValidator(config)
        
        logger.info(f"OptunaOptimizer initialized with study: {self.study_name}")
    
    def optimize_parameters(
        self,
        objective_function: Callable,
        param_space: Dict[str, Dict[str, Any]],
        n_trials: int = 100,
        timeout: Optional[float] = None,
        sampler_type: str = "tpe",
        pruner_type: str = "median",
        constraints: Optional[OptimizationConstraints] = None,
        direction: str = "maximize"
    ) -> OptunaOptimizationResult:
        """
        パラメータ最適化を実行
        
        Args:
            objective_function: 目的関数
            param_space: パラメータ空間定義
            n_trials: 試行回数
            timeout: タイムアウト（秒）
            sampler_type: サンプラー種類（tpe, cmaes, random）
            pruner_type: プルーナー種類（median, successive_halving, none）
            constraints: 統計的制約
            direction: 最適化方向（maximize, minimize）
            
        Returns:
            OptunaOptimizationResult: 最適化結果
        """
        start_time = datetime.now()
        
        if constraints:
            self.constraints = constraints
        
        # サンプラー設定
        sampler = self._create_sampler(sampler_type)
        
        # プルーナー設定
        pruner = self._create_pruner(pruner_type)
        
        # Study作成
        study = optuna.create_study(
            study_name=self.study_name,
            storage=self.storage,
            sampler=sampler,
            pruner=pruner,
            direction=direction,
            load_if_exists=True
        )
        
        # 最適化実行
        logger.info(f"Starting optimization with {n_trials} trials")
        
        # 目的関数をラップして制約を適用
        def constrained_objective(trial):
            return self._constrained_objective_wrapper(
                trial, objective_function, param_space
            )
        
        try:
            study.optimize(
                constrained_objective,
                n_trials=n_trials,
                timeout=timeout,
                n_jobs=1,  # 並列実行は外部で制御
                show_progress_bar=True
            )
        except Exception as e:
            logger.error(f"Optimization failed: {e}")
            raise
        
        # 結果の処理
        execution_time = (datetime.now() - start_time).total_seconds()
        successful_trials = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
        
        # 最適化履歴
        optimization_history = []
        for trial in study.trials:
            if trial.state == optuna.trial.TrialState.COMPLETE:
                history_entry = {
                    'trial_number': trial.number,
                    'value': trial.value,
                    'parameters': trial.params,
                    'datetime': trial.datetime_start
                }
                optimization_history.append(history_entry)
        
        # 統計的検証（最良試行について）
        statistical_validation = None
        if study.best_trial and hasattr(study.best_trial, 'user_attrs'):
            statistical_validation = study.best_trial.user_attrs.get('statistical_validation')
        
        logger.info(f"Optimization completed. Best value: {study.best_value:.6f}")
        logger.info(f"Successful trials: {successful_trials}/{len(study.trials)}")
        
        # メトリクス復元
        best_metrics = self._reconstruct_metrics(study.best_trial)
        
        return OptunaOptimizationResult(
            study=study,
            best_trial=study.best_trial,
            best_parameters=study.best_params,
            best_value=study.best_value,
            best_metrics=best_metrics,
            optimization_history=optimization_history,
            statistical_validation=statistical_validation,
            execution_time=execution_time,
            total_trials=len(study.trials),
            successful_trials=successful_trials
        )
    
    def optimize_with_in_sample_constraint(
        self,
        vectorbt_engine: VectorbtEngine,
        strategy_template: Strategy,
        in_sample_data: pd.DataFrame,
        out_sample_data: pd.DataFrame,
        signal_generator: Callable,
        param_space: Dict[str, Dict[str, Any]],
        n_trials: int = 100,
        objective_metric: str = "sharpe_ratio"
    ) -> OptunaOptimizationResult:
        """
        In-Sample期間限定でパラメータ最適化を実行
        
        Args:
            vectorbt_engine: VectorBTエンジン
            strategy_template: 戦略テンプレート
            in_sample_data: In-Sampleデータ
            out_sample_data: Out-of-Sampleデータ（検証用）
            signal_generator: シグナル生成関数
            param_space: パラメータ空間
            n_trials: 試行回数
            objective_metric: 最適化目標メトリクス
            
        Returns:
            OptunaOptimizationResult: 最適化結果（Out-of-Sample検証付き）
        """
        
        def in_sample_objective(trial):
            """In-Sample最適化用目的関数"""
            # パラメータ提案
            parameters = {}
            for param_name, param_config in param_space.items():
                param_type = param_config['type']
                
                if param_type == 'float':
                    parameters[param_name] = trial.suggest_float(
                        param_name,
                        param_config['low'],
                        param_config['high'],
                        step=param_config.get('step'),
                        log=param_config.get('log', False)
                    )
                elif param_type == 'int':
                    parameters[param_name] = trial.suggest_int(
                        param_name,
                        param_config['low'],
                        param_config['high'],
                        step=param_config.get('step', 1),
                        log=param_config.get('log', False)
                    )
                elif param_type == 'categorical':
                    parameters[param_name] = trial.suggest_categorical(
                        param_name,
                        param_config['choices']
                    )
            
            try:
                # In-Sampleでのバックテスト
                signals = vectorbt_engine.create_strategy_signals(
                    in_sample_data, signal_generator, parameters
                )
                
                strategy = Strategy(
                    id=f"{strategy_template.id}_trial_{trial.number}",
                    name=f"{strategy_template.name}_trial_{trial.number}",
                    parameters=parameters,
                    validation_status=strategy_template.validation_status,
                    certification_level=strategy_template.certification_level,
                    created_at=datetime.now()
                )
                
                result = vectorbt_engine.run_backtest(strategy, in_sample_data, signals)
                
                # 制約チェック
                if not self._check_constraints(result.metrics):
                    return float('-inf')  # 制約違反の場合は最悪値
                
                # メトリクスを試行に保存
                trial.set_user_attr('metrics', {
                    'total_return': result.metrics.total_return,
                    'sharpe_ratio': result.metrics.sharpe_ratio,
                    'max_drawdown': result.metrics.max_drawdown,
                    'win_rate': result.metrics.win_rate,
                    'trade_count': result.metrics.trade_count
                })
                
                return getattr(result.metrics, objective_metric)
                
            except Exception as e:
                logger.warning(f"Trial {trial.number} failed: {e}")
                return float('-inf')
        
        # In-Sample最適化実行
        optimization_result = self.optimize_parameters(
            objective_function=in_sample_objective,
            param_space=param_space,
            n_trials=n_trials,
            direction="maximize"
        )
        
        # Out-of-Sample検証
        if optimization_result.best_parameters:
            out_sample_validation = self._validate_out_of_sample(
                vectorbt_engine,
                strategy_template,
                in_sample_data,
                out_sample_data,
                signal_generator,
                optimization_result.best_parameters,
                objective_metric
            )
            
            # 検証結果を追加
            optimization_result.statistical_validation = out_sample_validation
        
        return optimization_result
    
    def multi_objective_optimization(
        self,
        objective_functions: List[Callable],
        objective_names: List[str],
        param_space: Dict[str, Dict[str, Any]],
        n_trials: int = 100,
        constraints: Optional[OptimizationConstraints] = None
    ) -> OptunaOptimizationResult:
        """
        多目的最適化
        
        Args:
            objective_functions: 目的関数のリスト
            objective_names: 目的関数名のリスト
            param_space: パラメータ空間
            n_trials: 試行回数
            constraints: 制約条件
            
        Returns:
            OptunaOptimizationResult: 最適化結果
        """
        if len(objective_functions) != len(objective_names):
            raise ValueError("Number of objective functions and names must match")
        
        if constraints:
            self.constraints = constraints
        
        # 多目的Study作成
        study = optuna.create_study(
            directions=["maximize"] * len(objective_functions),
            study_name=f"{self.study_name}_multi_objective",
            storage=self.storage
        )
        
        def multi_objective_func(trial):
            """多目的関数"""
            # パラメータ提案
            parameters = self._suggest_parameters(trial, param_space)
            
            # 各目的関数を評価
            values = []
            for obj_func in objective_functions:
                try:
                    value = obj_func(parameters)
                    values.append(value)
                except Exception as e:
                    logger.warning(f"Objective function failed: {e}")
                    values.append(float('-inf'))
            
            return values
        
        # 最適化実行
        study.optimize(multi_objective_func, n_trials=n_trials)
        
        # パレート最適解を取得
        pareto_front = study.best_trials
        
        logger.info(f"Multi-objective optimization completed. Found {len(pareto_front)} Pareto optimal solutions")
        
        # 最初のパレート最適解を"最良"として返す
        best_trial = pareto_front[0] if pareto_front else None
        best_metrics = self._reconstruct_metrics(best_trial) if best_trial else None
        
        return OptunaOptimizationResult(
            study=study,
            best_trial=best_trial,
            best_parameters=best_trial.params if best_trial else {},
            best_value=best_trial.values[0] if best_trial else float('-inf'),
            best_metrics=best_metrics,
            optimization_history=[],
            statistical_validation=None,
            execution_time=0,
            total_trials=len(study.trials),
            successful_trials=len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
        )
    
    def apply_statistical_constraints(
        self,
        trial: optuna.Trial,
        metrics: Metrics,
        returns: Optional[pd.Series] = None
    ) -> bool:
        """
        統計的制約を適用
        
        Args:
            trial: Optuna試行
            metrics: パフォーマンスメトリクス
            returns: リターン系列（統計検定用）
            
        Returns:
            bool: 制約を満たすか
        """
        constraints_met = self._check_constraints(metrics)
        
        # 統計的有意性チェック
        if self.constraints.require_statistical_significance and returns is not None:
            try:
                significance_tests = self.validator.run_significance_tests(returns)
                has_significance = any(test.is_significant for test in significance_tests)
                constraints_met = constraints_met and has_significance
                
                # 統計情報を試行に保存
                trial.set_user_attr('statistical_tests', [
                    {
                        'test_name': test.test_name,
                        'p_value': test.p_value,
                        'is_significant': test.is_significant
                    }
                    for test in significance_tests
                ])
                
            except Exception as e:
                logger.warning(f"Statistical significance test failed: {e}")
                constraints_met = False
        
        # 制約結果を記録
        trial.set_user_attr('constraints_met', constraints_met)
        trial.set_user_attr('constraint_details', {
            'min_trades': metrics.trade_count >= self.constraints.min_trades,
            'max_drawdown': metrics.max_drawdown <= self.constraints.max_drawdown_limit,
            'min_sharpe': metrics.sharpe_ratio >= self.constraints.min_sharpe_ratio,
            'min_win_rate': metrics.win_rate >= self.constraints.min_win_rate
        })
        
        return constraints_met
    
    def save_study(self, study: optuna.Study, filepath: str) -> None:
        """Study結果を保存"""
        try:
            with open(filepath, 'wb') as f:
                pickle.dump(study, f)
            logger.info(f"Study saved to {filepath}")
        except Exception as e:
            logger.error(f"Failed to save study: {e}")
    
    def load_study(self, filepath: str) -> optuna.Study:
        """Study結果を読み込み"""
        try:
            with open(filepath, 'rb') as f:
                study = pickle.load(f)
            logger.info(f"Study loaded from {filepath}")
            return study
        except Exception as e:
            logger.error(f"Failed to load study: {e}")
            raise
    
    def _create_sampler(self, sampler_type: str) -> optuna.samplers.BaseSampler:
        """サンプラーを作成"""
        if sampler_type == "tpe":
            return TPESampler(seed=42)
        elif sampler_type == "cmaes":
            return CmaEsSampler(seed=42)
        elif sampler_type == "random":
            return optuna.samplers.RandomSampler(seed=42)
        else:
            logger.warning(f"Unknown sampler type: {sampler_type}. Using TPE.")
            return TPESampler(seed=42)
    
    def _create_pruner(self, pruner_type: str) -> optuna.pruners.BasePruner:
        """プルーナーを作成"""
        if pruner_type == "median":
            return MedianPruner(n_startup_trials=5, n_warmup_steps=10)
        elif pruner_type == "successive_halving":
            return SuccessiveHalvingPruner()
        elif pruner_type == "none":
            return optuna.pruners.NopPruner()
        else:
            logger.warning(f"Unknown pruner type: {pruner_type}. Using median.")
            return MedianPruner(n_startup_trials=5, n_warmup_steps=10)
    
    def _constrained_objective_wrapper(
        self,
        trial: optuna.Trial,
        objective_function: Callable,
        param_space: Dict[str, Dict[str, Any]]
    ) -> float:
        """制約付き目的関数ラッパー"""
        # パラメータ提案
        parameters = self._suggest_parameters(trial, param_space)
        
        try:
            # 目的関数実行
            result = objective_function(parameters)
            
            # 結果がタプル（値, メトリクス, リターン）の場合
            if isinstance(result, tuple):
                value, metrics, returns = result
                
                # 統計的制約チェック
                if not self.apply_statistical_constraints(trial, metrics, returns):
                    return float('-inf')
                
                return value
            else:
                # 単純な値の場合
                return result
                
        except Exception as e:
            logger.warning(f"Trial {trial.number} failed: {e}")
            return float('-inf')
    
    def _suggest_parameters(
        self,
        trial: optuna.Trial,
        param_space: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """パラメータを提案"""
        parameters = {}
        
        for param_name, param_config in param_space.items():
            param_type = param_config['type']
            
            if param_type == 'float':
                parameters[param_name] = trial.suggest_float(
                    param_name,
                    param_config['low'],
                    param_config['high'],
                    step=param_config.get('step'),
                    log=param_config.get('log', False)
                )
            elif param_type == 'int':
                parameters[param_name] = trial.suggest_int(
                    param_name,
                    param_config['low'],
                    param_config['high'],
                    step=param_config.get('step', 1),
                    log=param_config.get('log', False)
                )
            elif param_type == 'categorical':
                parameters[param_name] = trial.suggest_categorical(
                    param_name,
                    param_config['choices']
                )
        
        return parameters
    
    def _check_constraints(self, metrics: Metrics) -> bool:
        """制約条件をチェック"""
        return (
            metrics.trade_count >= self.constraints.min_trades and
            metrics.max_drawdown <= self.constraints.max_drawdown_limit and
            metrics.sharpe_ratio >= self.constraints.min_sharpe_ratio and
            metrics.win_rate >= self.constraints.min_win_rate
        )
    
    def _validate_out_of_sample(
        self,
        vectorbt_engine: VectorbtEngine,
        strategy_template: Strategy,
        in_sample_data: pd.DataFrame,
        out_sample_data: pd.DataFrame,
        signal_generator: Callable,
        best_parameters: Dict[str, Any],
        objective_metric: str
    ) -> Dict[str, Any]:
        """Out-of-Sample検証"""
        try:
            # In-Sample結果
            in_signals = vectorbt_engine.create_strategy_signals(
                in_sample_data, signal_generator, best_parameters
            )
            in_strategy = Strategy(
                id=f"{strategy_template.id}_in_sample",
                name=f"{strategy_template.name}_in_sample",
                parameters=best_parameters,
                validation_status=strategy_template.validation_status,
                certification_level=strategy_template.certification_level,
                created_at=datetime.now()
            )
            in_result = vectorbt_engine.run_backtest(in_strategy, in_sample_data, in_signals)
            
            # Out-of-Sample結果
            out_signals = vectorbt_engine.create_strategy_signals(
                out_sample_data, signal_generator, best_parameters
            )
            out_strategy = Strategy(
                id=f"{strategy_template.id}_out_sample",
                name=f"{strategy_template.name}_out_sample",
                parameters=best_parameters,
                validation_status=strategy_template.validation_status,
                certification_level=strategy_template.certification_level,
                created_at=datetime.now()
            )
            out_result = vectorbt_engine.run_backtest(out_strategy, out_sample_data, out_signals)
            
            # Performance Decay計算
            performance_decay = self.validator.calculate_performance_decay(
                in_result.metrics, out_result.metrics
            )
            
            # 統計的検証
            oos_validation = self.validator.validate_out_of_sample(
                strategy_template.id,
                in_result.returns,
                out_result.returns
            )
            
            return {
                'in_sample_metric': getattr(in_result.metrics, objective_metric),
                'out_sample_metric': getattr(out_result.metrics, objective_metric),
                'performance_decay': performance_decay.decay_percentage,
                'is_acceptable_decay': performance_decay.is_acceptable,
                'certification_level': oos_validation.certification_level.value,
                'is_statistically_valid': oos_validation.is_statistically_valid
            }
            
        except Exception as e:
            logger.error(f"Out-of-sample validation failed: {e}")
            return {
                'validation_failed': True,
                'error': str(e)
            }
    
    def _reconstruct_metrics(self, trial: optuna.Trial) -> Optional[Metrics]:
        """試行からメトリクスを復元"""
        if not trial or 'metrics' not in trial.user_attrs:
            return None
        
        metrics_dict = trial.user_attrs['metrics']
        return Metrics(
            total_return=metrics_dict.get('total_return', 0),
            sharpe_ratio=metrics_dict.get('sharpe_ratio', 0),
            max_drawdown=metrics_dict.get('max_drawdown', 0),
            win_rate=metrics_dict.get('win_rate', 0),
            profit_factor=metrics_dict.get('profit_factor', 0),
            trade_count=metrics_dict.get('trade_count', 0),
            statistical_significance=metrics_dict.get('statistical_significance', 0)
        )