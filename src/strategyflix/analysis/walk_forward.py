from typing import Dict, List, Optional, Tuple, Any, Callable
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools

from ..core.models import (
    Strategy, 
    BacktestResult, 
    Metrics, 
    DataSplit, 
    DateRange
)
from ..core.config import StatisticalConfig
from ..core.interfaces import IWalkForwardAnalyzer
from ..data.split_manager import DataSplitManager
from ..research.vectorbt_engine import VectorbtEngine, StrategySignals
from ..validation.statistical_validator import StatisticalValidator

logger = logging.getLogger(__name__)


@dataclass
class WalkForwardPeriod:
    """Walk-Forward分析の1期間の定義"""
    period_id: str
    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime
    train_data: Optional[pd.DataFrame] = None
    test_data: Optional[pd.DataFrame] = None


@dataclass
class WalkForwardResult:
    """Walk-Forward分析の結果"""
    period_id: str
    in_sample_result: BacktestResult
    out_of_sample_result: BacktestResult
    optimal_parameters: Dict[str, Any]
    parameter_stability: float
    performance_consistency: float
    overfitting_score: float


@dataclass
class WalkForwardAnalysis:
    """Walk-Forward分析の包括的結果"""
    strategy_name: str
    total_periods: int
    period_results: List[WalkForwardResult]
    consistency_metrics: Dict[str, float]
    parameter_stability_analysis: Dict[str, Any]
    temporal_performance_analysis: Dict[str, Any]
    overall_assessment: Dict[str, Any]
    aggregate_performance: Dict[str, Any]


class WalkForwardAnalyzer(IWalkForwardAnalyzer):
    """
    Walk-Forward分析エンジン
    
    ローリング検証機能、時期別パフォーマンス記録機能、
    一貫性スコア計算機能を提供
    """
    
    def __init__(
        self, 
        config: StatisticalConfig,
        split_manager: DataSplitManager,
        backtest_engine: VectorbtEngine,
        min_train_periods: Optional[int] = None,
        min_test_periods: Optional[int] = None
    ):
        self.config = config
        self.split_manager = split_manager
        self.backtest_engine = backtest_engine
        self.validator = StatisticalValidator(config)
        
        # Walk-Forward固有の設定
        # 設定から取得するか、デフォルト値を使用
        self.min_train_periods = min_train_periods or getattr(config, 'min_train_periods', 252)  # 最小訓練期間（1年相当）
        self.min_test_periods = min_test_periods or getattr(config, 'min_test_periods', 63)    # 最小テスト期間（3ヶ月相当）
        
    def run_walk_forward_analysis(
        self,
        strategy: Strategy,
        data: pd.DataFrame,
        signal_generator: Callable,
        param_space: Dict[str, List[Any]],
        walk_forward_config: Optional[Dict[str, Any]] = None
    ) -> WalkForwardAnalysis:
        """
        Walk-Forward分析を実行
        
        Args:
            strategy: 分析対象戦略
            data: 全期間のOHLCVデータ
            signal_generator: シグナル生成関数
            param_space: パラメータ空間
            walk_forward_config: Walk-Forward設定
            
        Returns:
            WalkForwardAnalysis: 分析結果
        """
        start_time = datetime.now()
        
        # 設定の初期化
        config = self._init_walk_forward_config(walk_forward_config)
        
        # Walk-Forward期間の生成
        periods = self._generate_walk_forward_periods(data, config)
        
        if len(periods) < 2:
            raise ValueError("Insufficient data for Walk-Forward analysis")
        
        logger.info(f"Starting Walk-Forward analysis for {strategy.name} with {len(periods)} periods")
        
        # 各期間でのローリング検証実行
        period_results = []
        
        if config.get('parallel_processing', True):
            # 並列処理を使用
            with ProcessPoolExecutor(max_workers=min(len(periods), 4)) as executor:
                # 各期間の処理を並列で実行
                future_to_period = {
                    executor.submit(
                        self._run_single_walk_forward_period,
                        strategy, period, signal_generator, param_space
                    ): period for period in periods
                }
                
                for i, future in enumerate(as_completed(future_to_period)):
                    period = future_to_period[future]
                    logger.info(f"Processing period {i+1}/{len(periods)}: {period.period_id}")
                    
                    try:
                        result = future.result(timeout=config.get('optimization_timeout', 300))
                        period_results.append(result)
                        
                    except Exception as e:
                        logger.warning(f"Failed to process period {period.period_id}: {e}")
                        continue
        else:
            # 順次処理
            for i, period in enumerate(periods):
                logger.info(f"Processing period {i+1}/{len(periods)}: {period.period_id}")
                
                try:
                    result = self._run_single_walk_forward_period(
                        strategy, period, signal_generator, param_space
                    )
                    period_results.append(result)
                    
                except Exception as e:
                    logger.warning(f"Failed to process period {period.period_id}: {e}")
                    continue
        
        if not period_results:
            raise ValueError("All Walk-Forward periods failed")
        
        # 一貫性メトリクスの計算
        consistency_metrics = self._calculate_consistency_metrics(period_results)
        
        # パラメータ安定性分析
        parameter_stability = self._analyze_parameter_stability(period_results)
        
        # 時期別パフォーマンス分析
        temporal_analysis = self._analyze_temporal_performance(period_results)
        
        # 総合評価
        overall_assessment = self._assess_overall_performance(
            period_results, consistency_metrics, parameter_stability
        )
        
        # 集約パフォーマンス
        aggregate_performance = self._calculate_aggregate_performance(period_results)
        
        execution_time = (datetime.now() - start_time).total_seconds()
        logger.info(f"Walk-Forward analysis completed in {execution_time:.2f}s")
        
        return WalkForwardAnalysis(
            strategy_name=strategy.name,
            total_periods=len(period_results),
            period_results=period_results,
            consistency_metrics=consistency_metrics,
            parameter_stability_analysis=parameter_stability,
            temporal_performance_analysis=temporal_analysis,
            overall_assessment=overall_assessment,
            aggregate_performance=aggregate_performance
        )
    
    def analyze(self, strategy: Strategy, **kwargs) -> Any:
        """IAnalyzerインターフェースの実装"""
        return self.run_walk_forward_analysis(strategy, **kwargs)
    
    def _init_walk_forward_config(
        self, 
        config: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Walk-Forward設定の初期化"""
        default_config = {
            'train_period_months': 12,     # 訓練期間（月）
            'test_period_months': 3,       # テスト期間（月）
            'step_size_months': 1,         # ステップサイズ（月）
            'min_periods_required': 5,     # 最小期間数
            'parallel_processing': True,   # 並列処理有効
            'optimization_timeout': 300    # 最適化タイムアウト（秒）
        }
        
        if config:
            default_config.update(config)
        
        return default_config
    
    def _generate_walk_forward_periods(
        self,
        data: pd.DataFrame,
        config: Dict[str, Any]
    ) -> List[WalkForwardPeriod]:
        """Walk-Forward期間を生成"""
        periods = []
        
        start_date = data.index[0]
        end_date = data.index[-1]
        
        train_months = config['train_period_months']
        test_months = config['test_period_months']
        step_months = config['step_size_months']
        
        current_date = start_date
        period_counter = 0
        
        while True:
            # 訓練期間の設定
            train_start = current_date
            train_end = train_start + pd.DateOffset(months=train_months)
            
            # テスト期間の設定
            test_start = train_end
            test_end = test_start + pd.DateOffset(months=test_months)
            
            # データ範囲チェック
            if test_end > end_date:
                break
            
            # データの抽出
            train_mask = (data.index >= train_start) & (data.index < train_end)
            test_mask = (data.index >= test_start) & (data.index < test_end)
            
            train_data = data[train_mask]
            test_data = data[test_mask]
            
            # 最小期間チェック
            if len(train_data) < self.min_train_periods or len(test_data) < self.min_test_periods:
                current_date += pd.DateOffset(months=step_months)
                continue
            
            period = WalkForwardPeriod(
                period_id=f"WF_{period_counter:03d}",
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                train_data=train_data,
                test_data=test_data
            )
            
            periods.append(period)
            period_counter += 1
            
            # 次の期間に移動
            current_date += pd.DateOffset(months=step_months)
        
        logger.info(f"Generated {len(periods)} Walk-Forward periods")
        return periods
    
    def _run_single_walk_forward_period(
        self,
        strategy: Strategy,
        period: WalkForwardPeriod,
        signal_generator: Callable,
        param_space: Dict[str, List[Any]]
    ) -> WalkForwardResult:
        """単一期間のWalk-Forward分析を実行"""
        
        # 1. In-Sample最適化（訓練期間）
        logger.debug(f"Optimizing parameters for period {period.period_id}")
        
        optimization_result = self.backtest_engine.parallel_optimization(
            strategy_template=strategy,
            data=period.train_data,
            signal_generator=signal_generator,
            param_space=param_space,
            objective_metric="sharpe_ratio"
        )
        
        optimal_params = optimization_result.best_parameters
        
        # 2. In-Sample結果の記録
        in_sample_signals = self.backtest_engine.create_strategy_signals(
            period.train_data, signal_generator, optimal_params
        )
        
        in_sample_result = self.backtest_engine.run_backtest(
            strategy, period.train_data, in_sample_signals
        )
        
        # 3. Out-of-Sample検証（テスト期間）
        logger.debug(f"Running out-of-sample test for period {period.period_id}")
        
        out_sample_signals = self.backtest_engine.create_strategy_signals(
            period.test_data, signal_generator, optimal_params
        )
        
        out_sample_result = self.backtest_engine.run_backtest(
            strategy, period.test_data, out_sample_signals
        )
        
        # 4. パフォーマンス分析
        parameter_stability = self._calculate_parameter_stability(
            optimal_params, param_space
        )
        
        performance_consistency = self._calculate_performance_consistency(
            in_sample_result, out_sample_result
        )
        
        overfitting_score = self._calculate_overfitting_score(
            in_sample_result, out_sample_result
        )
        
        return WalkForwardResult(
            period_id=period.period_id,
            in_sample_result=in_sample_result,
            out_of_sample_result=out_sample_result,
            optimal_parameters=optimal_params,
            parameter_stability=parameter_stability,
            performance_consistency=performance_consistency,
            overfitting_score=overfitting_score
        )
    
    def _calculate_parameter_stability(
        self,
        current_params: Dict[str, Any],
        param_space: Dict[str, List[Any]]
    ) -> float:
        """パラメータ安定性を計算"""
        stability_scores = []
        
        for param_name, param_value in current_params.items():
            if param_name in param_space:
                param_range = param_space[param_name]
                
                if isinstance(param_value, (int, float)):
                    # 数値パラメータ：正規化された位置を計算
                    min_val = min(param_range)
                    max_val = max(param_range)
                    
                    if max_val != min_val:
                        normalized_pos = (param_value - min_val) / (max_val - min_val)
                        # 中央値からの距離（0.5が最安定）
                        stability = 1 - abs(normalized_pos - 0.5) * 2
                    else:
                        stability = 1.0
                else:
                    # カテゴリカルパラメータ：選択肢の中央付近が安定
                    param_index = param_range.index(param_value) if param_value in param_range else 0
                    center_index = len(param_range) / 2
                    distance = abs(param_index - center_index) / (len(param_range) / 2)
                    stability = 1 - min(distance, 1)
                
                stability_scores.append(stability)
        
        return np.mean(stability_scores) if stability_scores else 0.5
    
    def _calculate_performance_consistency(
        self,
        in_sample: BacktestResult,
        out_sample: BacktestResult
    ) -> float:
        """パフォーマンス一貫性を計算"""
        # シャープレシオの一貫性
        is_sharpe = in_sample.metrics.sharpe_ratio
        oos_sharpe = out_sample.metrics.sharpe_ratio
        
        if is_sharpe == 0:
            sharpe_consistency = 0.5
        else:
            sharpe_ratio = oos_sharpe / is_sharpe
            # 1.0に近いほど一貫性が高い
            sharpe_consistency = 1 - min(abs(sharpe_ratio - 1), 1)
        
        # 勝率の一貫性
        is_win_rate = in_sample.metrics.win_rate
        oos_win_rate = out_sample.metrics.win_rate
        
        win_rate_consistency = 1 - abs(is_win_rate - oos_win_rate)
        
        # 総合一貫性
        consistency = (sharpe_consistency * 0.6 + win_rate_consistency * 0.4)
        
        return max(0, min(1, consistency))
    
    def _calculate_overfitting_score(
        self,
        in_sample: BacktestResult,
        out_sample: BacktestResult
    ) -> float:
        """オーバーフィッティングスコアを計算（高いほど悪い）"""
        
        # シャープレシオの劣化
        is_sharpe = in_sample.metrics.sharpe_ratio
        oos_sharpe = out_sample.metrics.sharpe_ratio
        
        sharpe_decay = max(0, is_sharpe - oos_sharpe) / max(abs(is_sharpe), 0.1)
        
        # リターンの劣化
        is_return = in_sample.metrics.total_return
        oos_return = out_sample.metrics.total_return
        
        return_decay = max(0, is_return - oos_return) / max(abs(is_return), 0.01)
        
        # 複合オーバーフィッティングスコア
        overfitting_score = (sharpe_decay * 0.7 + return_decay * 0.3)
        
        return min(1, overfitting_score)
    
    def _calculate_consistency_metrics(
        self,
        period_results: List[WalkForwardResult]
    ) -> Dict[str, float]:
        """一貫性メトリクスを計算"""
        
        # Out-of-Sample パフォーマンスの抽出
        oos_sharpe_ratios = [r.out_of_sample_result.metrics.sharpe_ratio for r in period_results]
        oos_returns = [r.out_of_sample_result.metrics.total_return for r in period_results]
        oos_win_rates = [r.out_of_sample_result.metrics.win_rate for r in period_results]
        
        # パフォーマンス一貫性スコア
        performance_scores = [r.performance_consistency for r in period_results]
        
        # オーバーフィッティングスコア
        overfitting_scores = [r.overfitting_score for r in period_results]
        
        return {
            'mean_oos_sharpe': np.mean(oos_sharpe_ratios),
            'std_oos_sharpe': np.std(oos_sharpe_ratios),
            'sharpe_consistency': 1 - (np.std(oos_sharpe_ratios) / max(abs(np.mean(oos_sharpe_ratios)), 0.1)),
            'mean_oos_return': np.mean(oos_returns),
            'return_consistency': 1 - (np.std(oos_returns) / max(abs(np.mean(oos_returns)), 0.01)),
            'mean_win_rate': np.mean(oos_win_rates),
            'win_rate_stability': 1 - np.std(oos_win_rates),
            'average_performance_consistency': np.mean(performance_scores),
            'average_overfitting_score': np.mean(overfitting_scores),
            'positive_periods_ratio': sum(1 for r in oos_returns if r > 0) / len(oos_returns)
        }
    
    def _analyze_parameter_stability(
        self,
        period_results: List[WalkForwardResult]
    ) -> Dict[str, Any]:
        """パラメータ安定性分析"""
        
        if not period_results:
            return {}
        
        # 全期間のパラメータを収集
        all_params = [r.optimal_parameters for r in period_results]
        param_names = list(all_params[0].keys())
        
        stability_analysis = {}
        
        for param_name in param_names:
            param_values = [params[param_name] for params in all_params]
            
            if isinstance(param_values[0], (int, float)):
                # 数値パラメータの安定性
                mean_val = np.mean(param_values)
                std_val = np.std(param_values)
                cv = std_val / abs(mean_val) if mean_val != 0 else float('inf')
                
                stability_analysis[param_name] = {
                    'type': 'numeric',
                    'mean': mean_val,
                    'std': std_val,
                    'coefficient_of_variation': cv,
                    'stability_score': 1 / (1 + cv) if cv != float('inf') else 0,
                    'values': param_values
                }
            else:
                # カテゴリカルパラメータの安定性
                unique_values = list(set(param_values))
                value_counts = {val: param_values.count(val) for val in unique_values}
                most_common_ratio = max(value_counts.values()) / len(param_values)
                
                stability_analysis[param_name] = {
                    'type': 'categorical',
                    'unique_values': unique_values,
                    'value_counts': value_counts,
                    'most_common_ratio': most_common_ratio,
                    'stability_score': most_common_ratio,
                    'values': param_values
                }
        
        # 全体的な安定性スコア
        individual_scores = [analysis['stability_score'] for analysis in stability_analysis.values()]
        overall_stability = np.mean(individual_scores) if individual_scores else 0
        
        return {
            'parameter_details': stability_analysis,
            'overall_stability_score': overall_stability,
            'parameter_count': len(param_names),
            'stable_parameters': sum(1 for score in individual_scores if score > 0.7)
        }
    
    def _analyze_temporal_performance(
        self,
        period_results: List[WalkForwardResult]
    ) -> Dict[str, Any]:
        """時期別パフォーマンス分析"""
        
        # 時系列パフォーマンスデータの準備
        periods = []
        oos_sharpe = []
        oos_returns = []
        consistency_scores = []
        overfitting_scores = []
        
        for result in period_results:
            periods.append(result.period_id)
            oos_sharpe.append(result.out_of_sample_result.metrics.sharpe_ratio)
            oos_returns.append(result.out_of_sample_result.metrics.total_return)
            consistency_scores.append(result.performance_consistency)
            overfitting_scores.append(result.overfitting_score)
        
        # トレンド分析
        sharpe_trend = np.polyfit(range(len(oos_sharpe)), oos_sharpe, 1)[0] if len(oos_sharpe) > 1 else 0
        return_trend = np.polyfit(range(len(oos_returns)), oos_returns, 1)[0] if len(oos_returns) > 1 else 0
        
        # 季節性分析（四半期別）
        quarterly_performance = self._analyze_quarterly_performance(period_results)
        
        return {
            'time_series_data': {
                'periods': periods,
                'oos_sharpe_ratios': oos_sharpe,
                'oos_returns': oos_returns,
                'consistency_scores': consistency_scores,
                'overfitting_scores': overfitting_scores
            },
            'trend_analysis': {
                'sharpe_trend_slope': sharpe_trend,
                'return_trend_slope': return_trend,
                'performance_deterioration': sharpe_trend < -0.01,
                'improvement_trend': sharpe_trend > 0.01
            },
            'quarterly_analysis': quarterly_performance,
            'volatility_metrics': {
                'sharpe_volatility': np.std(oos_sharpe),
                'return_volatility': np.std(oos_returns),
                'consistency_volatility': np.std(consistency_scores)
            }
        }
    
    def _analyze_quarterly_performance(
        self,
        period_results: List[WalkForwardResult]
    ) -> Dict[str, Any]:
        """四半期別パフォーマンス分析"""
        quarterly_data = {1: [], 2: [], 3: [], 4: []}
        
        for result in period_results:
            # テスト期間の開始月から四半期を判定
            test_start = result.out_of_sample_result.data_period.start
            if isinstance(test_start, datetime):
                quarter = (test_start.month - 1) // 3 + 1
                quarterly_data[quarter].append(result.out_of_sample_result.metrics.sharpe_ratio)
        
        quarterly_stats = {}
        for quarter, sharpe_ratios in quarterly_data.items():
            if sharpe_ratios:
                quarterly_stats[f'Q{quarter}'] = {
                    'mean_sharpe': np.mean(sharpe_ratios),
                    'std_sharpe': np.std(sharpe_ratios),
                    'sample_count': len(sharpe_ratios),
                    'positive_ratio': sum(1 for s in sharpe_ratios if s > 0) / len(sharpe_ratios)
                }
        
        return quarterly_stats
    
    def _assess_overall_performance(
        self,
        period_results: List[WalkForwardResult],
        consistency_metrics: Dict[str, float],
        parameter_stability: Dict[str, Any]
    ) -> Dict[str, Any]:
        """総合パフォーマンス評価"""
        
        # 評価基準
        excellent_threshold = 0.8
        good_threshold = 0.6
        acceptable_threshold = 0.4
        
        # 主要指標の取得
        avg_consistency = consistency_metrics.get('average_performance_consistency', 0)
        avg_overfitting = consistency_metrics.get('average_overfitting_score', 1)
        sharpe_consistency = consistency_metrics.get('sharpe_consistency', 0)
        positive_ratio = consistency_metrics.get('positive_periods_ratio', 0)
        param_stability = parameter_stability.get('overall_stability_score', 0)
        
        # 総合スコア計算
        consistency_score = avg_consistency * 0.3
        overfitting_penalty = (1 - avg_overfitting) * 0.2
        sharpe_score = sharpe_consistency * 0.2
        profitability_score = positive_ratio * 0.2
        stability_score = param_stability * 0.1
        
        total_score = (consistency_score + overfitting_penalty + 
                      sharpe_score + profitability_score + stability_score)
        
        # 評価レベル判定
        if total_score >= excellent_threshold:
            rating = "Excellent"
            recommendation = "Strategy shows excellent robustness and consistency"
        elif total_score >= good_threshold:
            rating = "Good"
            recommendation = "Strategy is reliable with minor optimization needed"
        elif total_score >= acceptable_threshold:
            rating = "Acceptable"
            recommendation = "Strategy requires significant improvements"
        else:
            rating = "Poor"
            recommendation = "Strategy not recommended for live trading"
        
        # 詳細な分析
        strengths = []
        weaknesses = []
        
        if avg_consistency > 0.7:
            strengths.append("High performance consistency")
        elif avg_consistency < 0.4:
            weaknesses.append("Poor performance consistency")
        
        if avg_overfitting < 0.3:
            strengths.append("Low overfitting risk")
        elif avg_overfitting > 0.6:
            weaknesses.append("High overfitting risk")
        
        if positive_ratio > 0.7:
            strengths.append("High profitability frequency")
        elif positive_ratio < 0.4:
            weaknesses.append("Low profitability frequency")
        
        if param_stability > 0.7:
            strengths.append("Stable parameter selection")
        elif param_stability < 0.4:
            weaknesses.append("Unstable parameter selection")
        
        return {
            'overall_score': total_score,
            'rating': rating,
            'recommendation': recommendation,
            'component_scores': {
                'consistency': consistency_score,
                'overfitting_resistance': overfitting_penalty,
                'sharpe_stability': sharpe_score,
                'profitability': profitability_score,
                'parameter_stability': stability_score
            },
            'strengths': strengths,
            'weaknesses': weaknesses,
            'detailed_metrics': {
                'avg_performance_consistency': avg_consistency,
                'avg_overfitting_score': avg_overfitting,
                'sharpe_consistency': sharpe_consistency,
                'positive_periods_ratio': positive_ratio,
                'parameter_stability_score': param_stability
            }
        }
    
    def _calculate_aggregate_performance(
        self,
        period_results: List[WalkForwardResult]
    ) -> Dict[str, Any]:
        """集約パフォーマンス計算"""
        
        # 全期間のOut-of-Sampleリターンを結合
        all_oos_returns = []
        all_periods = []
        
        for result in period_results:
            oos_returns = result.out_of_sample_result.returns
            all_oos_returns.append(oos_returns)
            all_periods.append(result.period_id)
        
        # 連結リターンシリーズの作成
        if all_oos_returns:
            combined_returns = pd.concat(all_oos_returns)
            
            # 統計的メトリクス計算
            aggregate_metrics = self.validator.calculate_metrics(combined_returns)
            
            # 期間別統計
            period_stats = []
            for i, returns in enumerate(all_oos_returns):
                period_stats.append({
                    'period_id': all_periods[i],
                    'total_return': (1 + returns).prod() - 1,
                    'sharpe_ratio': returns.mean() / returns.std() if returns.std() > 0 else 0,
                    'max_drawdown': self._calculate_max_drawdown(returns),
                    'days': len(returns)
                })
            
            return {
                'aggregate_metrics': aggregate_metrics,
                'combined_returns': combined_returns,
                'period_statistics': period_stats,
                'total_periods': len(period_results),
                'total_days': len(combined_returns),
                'compound_return': (1 + combined_returns).prod() - 1
            }
        
        return {}
    
    def _calculate_max_drawdown(self, returns: pd.Series) -> float:
        """最大ドローダウンを計算"""
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        return abs(drawdown.min())