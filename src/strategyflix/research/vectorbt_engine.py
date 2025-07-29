from typing import Dict, List, Optional, Tuple, Any, Callable, Union
import pandas as pd
import numpy as np
import vectorbt as vbt
from concurrent.futures import ProcessPoolExecutor, as_completed
import logging
from dataclasses import dataclass
from datetime import datetime
import itertools
import multiprocessing as mp
import random

from ..core.models import (
    Strategy, 
    BacktestResult, 
    Metrics, 
    Trade, 
    DateRange
)
from ..core.config import BacktestConfig
from ..core.exceptions import InsufficientSampleSizeError
from ..validation.statistical_validator import StatisticalValidator

logger = logging.getLogger(__name__)


@dataclass
class OptimizationResult:
    """最適化結果"""
    best_parameters: Dict[str, Any]
    best_metrics: Metrics
    all_results: List[Dict[str, Any]]
    optimization_time: float
    total_combinations: int


@dataclass
class StrategySignals:
    """戦略シグナル"""
    entries: pd.Series  # エントリーシグナル
    exits: pd.Series    # エグジットシグナル
    sizes: Optional[pd.Series] = None  # ポジションサイズ


class VectorbtEngine:
    """
    vectorbt研究エンジン
    
    高速並列バックテスト、複数戦略同時実行、パフォーマンス最適化機能を提供
    統計的制約下でのパラメータ最適化を実現
    """
    
    def __init__(self, config: BacktestConfig):
        self.config = config
        self.commission = config.commission
        self.slippage = config.slippage
        self.max_parallel_processes = min(config.max_parallel_processes, mp.cpu_count())
        
        # vectorbt設定
        vbt.settings.set_theme("dark")
        vbt.settings.array_wrapper['freq'] = 'D'
        
        logger.info(f"VectorbtEngine initialized with {self.max_parallel_processes} parallel processes")
    
    def _get_default_validator_config(self):
        """デフォルトのバリデータ設定を取得"""
        return type('Config', (), {
            'significance_level': 0.05,
            'min_sample_size': 30,
            'max_performance_decay': 0.5,
            'confidence_level': 0.95,
            'bonferroni_correction': True
        })()
    
    def run_backtest(
        self,
        strategy: Strategy,
        data: pd.DataFrame,
        signals: StrategySignals,
        fees: float = None,
        slippage: float = None
    ) -> BacktestResult:
        """
        単一戦略のバックテストを実行
        
        Args:
            strategy: 戦略オブジェクト
            data: OHLCV データ
            signals: エントリー・エグジットシグナル
            fees: 取引手数料（デフォルト: config値）
            slippage: スリッページ（デフォルト: config値）
            
        Returns:
            BacktestResult: バックテスト結果
        """
        start_time = datetime.now()
        
        if fees is None:
            fees = self.commission
        if slippage is None:
            slippage = self.slippage
        
        try:
            # データの前処理
            close_prices = data['close'] if 'close' in data.columns else data.iloc[:, -1]
            
            # vectorbtポートフォリオ作成
            portfolio = vbt.Portfolio.from_signals(
                close=close_prices,
                entries=signals.entries,
                exits=signals.exits,
                size=signals.sizes if signals.sizes is not None else np.inf,
                fees=fees,
                slippage=slippage,
                freq='D'
            )
            
            # 取引履歴の取得
            trades_df = portfolio.trades.records_readable
            trades = self._convert_to_trade_objects(trades_df, strategy.id)
            
            # リターン計算
            returns = portfolio.returns()
            
            # メトリクス計算
            validator = StatisticalValidator(self._get_default_validator_config())
            metrics = validator.calculate_metrics(returns)
            
            # 実行時間計算
            execution_time = (datetime.now() - start_time).total_seconds()
            
            # データ期間
            data_period = DateRange(
                start=data.index[0] if hasattr(data.index[0], 'to_pydatetime') else data.index[0],
                end=data.index[-1] if hasattr(data.index[-1], 'to_pydatetime') else data.index[-1]
            )
            
            logger.info(f"Backtest completed for {strategy.name} in {execution_time:.2f}s")
            
            return BacktestResult(
                strategy_id=strategy.id,
                returns=returns,
                trades=trades,
                metrics=metrics,
                execution_time=execution_time,
                data_period=data_period
            )
            
        except Exception as e:
            logger.error(f"Backtest failed for strategy {strategy.name}: {e}")
            raise
    
    def parallel_optimization(
        self,
        strategy_template: Strategy,
        data: pd.DataFrame,
        signal_generator: Callable,
        param_space: Dict[str, List[Any]],
        objective_metric: str = "sharpe_ratio",
        max_combinations: Optional[int] = None
    ) -> OptimizationResult:
        """
        並列パラメータ最適化
        
        Args:
            strategy_template: 戦略テンプレート
            data: OHLCV データ
            signal_generator: シグナル生成関数
            param_space: パラメータ空間
            objective_metric: 最適化目標メトリクス
            max_combinations: 最大組み合わせ数
            
        Returns:
            OptimizationResult: 最適化結果
        """
        start_time = datetime.now()
        
        # パラメータ組み合わせ生成
        param_names = list(param_space.keys())
        param_values = list(param_space.values())
        combinations = list(itertools.product(*param_values))
        
        if max_combinations and len(combinations) > max_combinations:
            # ランダムサンプリング
            combinations = random.sample(combinations, max_combinations)
            logger.info(f"Sampled {max_combinations} combinations from {len(list(itertools.product(*param_values)))}")
        
        logger.info(f"Starting parallel optimization with {len(combinations)} parameter combinations")
        
        # 並列実行のためのタスク準備
        tasks = []
        for i, param_combination in enumerate(combinations):
            param_dict = dict(zip(param_names, param_combination))
            tasks.append((i, param_dict, strategy_template, data, signal_generator))
        
        # 並列実行
        results = []
        with ProcessPoolExecutor(max_workers=self.max_parallel_processes) as executor:
            future_to_task = {
                executor.submit(self._run_single_optimization, task): task 
                for task in tasks
            }
            
            for future in as_completed(future_to_task):
                try:
                    result = future.result()
                    if result:
                        results.append(result)
                except Exception as e:
                    task = future_to_task[future]
                    logger.warning(f"Optimization failed for parameters {task[1]}: {e}")
        
        if not results:
            raise ValueError("All optimization runs failed")
        
        # 最適結果の選択
        best_result = max(results, key=lambda x: x['metrics'].__dict__[objective_metric])
        
        execution_time = (datetime.now() - start_time).total_seconds()
        
        logger.info(f"Optimization completed in {execution_time:.2f}s. Best {objective_metric}: {best_result['metrics'].__dict__[objective_metric]:.4f}")
        
        return OptimizationResult(
            best_parameters=best_result['parameters'],
            best_metrics=best_result['metrics'],
            all_results=results,
            optimization_time=execution_time,
            total_combinations=len(combinations)
        )
    
    def run_multiple_strategies(
        self,
        strategies_data: List[Tuple[Strategy, pd.DataFrame, StrategySignals]],
        comparison_mode: bool = True
    ) -> List[BacktestResult]:
        """
        複数戦略の同時バックテスト
        
        Args:
            strategies_data: (戦略, データ, シグナル)のリスト
            comparison_mode: 比較モード（統計的補正を適用）
            
        Returns:
            List[BacktestResult]: バックテスト結果のリスト
        """
        logger.info(f"Running backtest for {len(strategies_data)} strategies")
        
        results = []
        with ProcessPoolExecutor(max_workers=self.max_parallel_processes) as executor:
            future_to_strategy = {
                executor.submit(self._run_backtest_worker, strategy_data): strategy_data[0]
                for strategy_data in strategies_data
            }
            
            for future in as_completed(future_to_strategy):
                strategy = future_to_strategy[future]
                try:
                    result = future.result()
                    results.append(result)
                    logger.info(f"Completed backtest for {strategy.name}")
                except Exception as e:
                    logger.error(f"Backtest failed for {strategy.name}: {e}")
        
        # 比較モードの場合、多重検定補正を適用
        if comparison_mode and len(results) > 1:
            results = self._apply_multiple_testing_correction(results)
        
        return results
    
    def create_strategy_signals(
        self,
        data: pd.DataFrame,
        strategy_func: Callable,
        parameters: Dict[str, Any]
    ) -> StrategySignals:
        """
        戦略シグナルを生成
        
        Args:
            data: OHLCV データ
            strategy_func: 戦略関数
            parameters: パラメータ
            
        Returns:
            StrategySignals: 生成されたシグナル
        """
        try:
            signals = strategy_func(data, **parameters)
            
            # シグナルの検証
            if not isinstance(signals, StrategySignals):
                # 辞書形式の場合は変換
                if isinstance(signals, dict):
                    signals = StrategySignals(
                        entries=signals.get('entries', pd.Series(False, index=data.index)),
                        exits=signals.get('exits', pd.Series(False, index=data.index)),
                        sizes=signals.get('sizes', None)
                    )
                else:
                    raise ValueError("Invalid signal format")
            
            # インデックスの整合性チェック
            if not signals.entries.index.equals(data.index):
                signals.entries = signals.entries.reindex(data.index, fill_value=False)
            if not signals.exits.index.equals(data.index):
                signals.exits = signals.exits.reindex(data.index, fill_value=False)
            
            return signals
            
        except Exception as e:
            logger.error(f"Signal generation failed: {e}")
            # フォールバック: 空のシグナル
            return StrategySignals(
                entries=pd.Series(False, index=data.index),
                exits=pd.Series(False, index=data.index)
            )
    
    def calculate_portfolio_metrics(
        self,
        returns: pd.Series,
        benchmark_returns: Optional[pd.Series] = None
    ) -> Dict[str, float]:
        """
        ポートフォリオメトリクスを計算
        
        Args:
            returns: リターンシリーズ
            benchmark_returns: ベンチマークリターン
            
        Returns:
            Dict[str, float]: メトリクス辞書
        """
        # vectorbtの統計関数を使用
        stats = vbt.returns.ReturnsAccessor(returns)
        
        metrics = {
            'total_return': stats.total(),
            'annual_return': stats.annual(),
            'annual_volatility': stats.annual_volatility(),
            'sharpe_ratio': stats.sharpe_ratio(),
            'calmar_ratio': stats.calmar_ratio(),
            'max_drawdown': stats.max_drawdown(),
            'max_drawdown_duration': stats.max_dd_duration(),
            'win_rate': (returns > 0).mean(),
            'profit_factor': returns[returns > 0].sum() / abs(returns[returns < 0].sum()) if (returns < 0).any() else np.inf,
            'skewness': returns.skew(),
            'kurtosis': returns.kurtosis()
        }
        
        # ベンチマーク比較メトリクス
        if benchmark_returns is not None:
            try:
                aligned_returns, aligned_benchmark = returns.align(benchmark_returns, join='inner')
                excess_returns = aligned_returns - aligned_benchmark
                
                metrics.update({
                    'alpha': excess_returns.mean() * 252,  # 年率化
                    'beta': np.cov(aligned_returns, aligned_benchmark)[0, 1] / np.var(aligned_benchmark) if np.var(aligned_benchmark) > 0 else 0,
                    'information_ratio': excess_returns.mean() / excess_returns.std() if excess_returns.std() > 0 else 0,
                    'tracking_error': excess_returns.std() * np.sqrt(252)
                })
            except Exception as e:
                logger.warning(f"Benchmark comparison failed: {e}")
        
        return metrics
    
    def _run_single_optimization(
        self, 
        task: Tuple[int, Dict[str, Any], Strategy, pd.DataFrame, Callable]
    ) -> Optional[Dict[str, Any]]:
        """単一の最適化タスクを実行（並列処理用）"""
        try:
            task_id, parameters, strategy_template, data, signal_generator = task
            
            # 戦略インスタンス作成
            strategy = Strategy(
                id=f"{strategy_template.id}_{task_id}",
                name=f"{strategy_template.name}_{task_id}",
                parameters=parameters,
                validation_status=strategy_template.validation_status,
                certification_level=strategy_template.certification_level,
                created_at=datetime.now()
            )
            
            # シグナル生成
            signals = self.create_strategy_signals(data, signal_generator, parameters)
            
            # バックテスト実行
            result = self.run_backtest(strategy, data, signals)
            
            return {
                'task_id': task_id,
                'parameters': parameters,
                'metrics': result.metrics,
                'returns': result.returns,
                'trade_count': len(result.trades)
            }
            
        except Exception as e:
            logger.warning(f"Single optimization failed for task {task[0]}: {e}")
            return None
    
    def _run_backtest_worker(
        self, 
        strategy_data: Tuple[Strategy, pd.DataFrame, StrategySignals]
    ) -> BacktestResult:
        """バックテストワーカー（並列処理用）"""
        strategy, data, signals = strategy_data
        return self.run_backtest(strategy, data, signals)
    
    def _convert_to_trade_objects(
        self, 
        trades_df: pd.DataFrame, 
        strategy_id: str
    ) -> List[Trade]:
        """vectorbtの取引記録をTradeオブジェクトに変換"""
        trades = []
        
        if trades_df.empty:
            return trades
        
        for _, trade_row in trades_df.iterrows():
            try:
                # タイムスタンプの取得を改善
                timestamp = None
                if 'Entry Timestamp' in trade_row:
                    timestamp = trade_row['Entry Timestamp']
                elif hasattr(trade_row.name, 'to_pydatetime'):
                    timestamp = trade_row.name
                
                # タイムスタンプが取得できない場合はエラーを発生させる
                if timestamp is None:
                    raise ValueError(f"Unable to determine timestamp for trade in strategy {strategy_id}")
                
                trade = Trade(
                    id=f"{strategy_id}_{len(trades)}",
                    strategy_id=strategy_id,
                    symbol="DEFAULT",  # データから取得できない場合のデフォルト
                    side="buy" if trade_row.get('Size', 0) > 0 else "sell",
                    quantity=abs(trade_row.get('Size', 0)),
                    price=trade_row.get('Avg Price', 0),
                    timestamp=timestamp,
                    pnl=trade_row.get('PnL', 0)
                )
                trades.append(trade)
            except Exception as e:
                logger.warning(f"Failed to convert trade record: {e}")
        
        return trades
    
    def _apply_multiple_testing_correction(
        self, 
        results: List[BacktestResult]
    ) -> List[BacktestResult]:
        """多重検定補正を適用"""
        # Bonferroni補正を適用して統計的有意性を調整
        correction_factor = len(results)
        
        for result in results:
            # 統計的有意性を補正
            original_significance = result.metrics.statistical_significance
            corrected_significance = min(original_significance * correction_factor, 1.0)
            
            # メトリクスを更新（新しいオブジェクトを作成）
            corrected_metrics = Metrics(
                total_return=result.metrics.total_return,
                sharpe_ratio=result.metrics.sharpe_ratio,
                max_drawdown=result.metrics.max_drawdown,
                win_rate=result.metrics.win_rate,
                profit_factor=result.metrics.profit_factor,
                trade_count=result.metrics.trade_count,
                statistical_significance=corrected_significance
            )
            
            # BacktestResultを更新
            result.metrics = corrected_metrics
        
        return results