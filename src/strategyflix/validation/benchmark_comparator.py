from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import numpy as np
from scipy import stats
import random
import logging
from dataclasses import dataclass
from datetime import datetime

from ..core.models import Metrics
from ..core.config import StatisticalConfig
from .statistical_validator import SignificanceTestResult

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkStrategy:
    """ベンチマーク戦略の定義"""
    name: str
    description: str
    returns: pd.Series
    metrics: Metrics


@dataclass
class BenchmarkComparison:
    """ベンチマーク比較結果"""
    strategy_name: str
    strategy_metrics: Metrics
    benchmarks: List[BenchmarkStrategy]
    comparison_tests: List[SignificanceTestResult]
    outperformance_summary: Dict[str, bool]
    risk_adjusted_comparison: Dict[str, float]
    statistical_significance: Dict[str, float]


class BenchmarkComparator:
    """
    ベンチマーク比較システム
    
    Buy&Hold戦略、ランダム取引戦略との比較機能を提供し、
    統計的優位性を確認する
    """
    
    def __init__(self, config: StatisticalConfig):
        self.config = config
        self.significance_level = config.significance_level
        self.min_sample_size = config.min_sample_size
    
    def create_buy_and_hold_benchmark(
        self,
        price_data: pd.Series,
        transaction_cost: float = 0.001
    ) -> BenchmarkStrategy:
        """
        Buy&Hold戦略のベンチマークを作成
        
        Args:
            price_data: 価格データ（終値）
            transaction_cost: 取引コスト
            
        Returns:
            BenchmarkStrategy: Buy&Hold戦略
        """
        if len(price_data) < 2:
            raise ValueError("Insufficient price data for Buy&Hold benchmark")
        
        # Buy&Hold戦略のリターン計算
        price_returns = price_data.pct_change().fillna(0)
        buy_hold_returns = price_returns.copy()
        buy_hold_returns.iloc[0] -= transaction_cost  # 初回購入コスト
        buy_hold_returns.iloc[-1] -= transaction_cost  # 最終売却コスト
        
        # メトリクス計算
        from .statistical_validator import StatisticalValidator
        validator = StatisticalValidator(self.config)
        metrics = validator.calculate_metrics(buy_hold_returns)
        
        return BenchmarkStrategy(
            name="Buy & Hold",
            description="市場全体の動きに追従する受動的投資戦略",
            returns=buy_hold_returns,
            metrics=metrics
        )
    
    def create_random_trading_benchmark(
        self,
        price_data: pd.Series,
        trade_frequency: float = 0.1,
        transaction_cost: float = 0.001,
        seed: Optional[int] = 42
    ) -> BenchmarkStrategy:
        """
        ランダム取引戦略のベンチマークを作成
        
        Args:
            price_data: 価格データ
            trade_frequency: 取引頻度（0-1）
            transaction_cost: 取引コスト
            seed: 乱数シード
            
        Returns:
            BenchmarkStrategy: ランダム取引戦略
        """
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        
        if len(price_data) < 2:
            raise ValueError("Insufficient price data for Random Trading benchmark")
        
        price_returns = price_data.pct_change().fillna(0)
        random_returns = []
        position = 0  # 0: neutral, 1: long, -1: short
        
        for i, market_return in enumerate(price_returns):
            # ランダムに取引判定
            if random.random() < trade_frequency:
                # ランダムにポジション決定
                new_position = random.choice([-1, 0, 1])
                
                # ポジション変更時の取引コスト
                if new_position != position:
                    cost = transaction_cost
                    position = new_position
                else:
                    cost = 0
            else:
                cost = 0
            
            # ポジションに基づくリターン計算
            if position == 1:  # Long
                period_return = market_return - cost
            elif position == -1:  # Short
                period_return = -market_return - cost
            else:  # Neutral
                period_return = -cost if cost > 0 else 0
            
            random_returns.append(period_return)
        
        random_returns_series = pd.Series(random_returns, index=price_data.index)
        
        # メトリクス計算
        from .statistical_validator import StatisticalValidator
        validator = StatisticalValidator(self.config)
        metrics = validator.calculate_metrics(random_returns_series)
        
        return BenchmarkStrategy(
            name="Random Trading",
            description=f"ランダムな売買判定による取引戦略（取引頻度: {trade_frequency:.1%}）",
            returns=random_returns_series,
            metrics=metrics
        )
    
    def create_market_neutral_benchmark(
        self,
        price_data: pd.Series,
        target_volatility: float = 0.1,
        seed: Optional[int] = 42
    ) -> BenchmarkStrategy:
        """
        マーケットニュートラル戦略のベンチマークを作成
        
        Args:
            price_data: 価格データ
            target_volatility: 目標ボラティリティ
            seed: 乱数シード
            
        Returns:
            BenchmarkStrategy: マーケットニュートラル戦略
        """
        # データ頻度の確認（日次データを想定）
        if len(price_data) > 1:
            time_diff = price_data.index[1] - price_data.index[0]
            if hasattr(time_diff, 'days') and time_diff.days != 1:
                logger.warning(f"Price data frequency may not be daily. Time difference: {time_diff}")
        
        # 乱数シード設定
        if seed is not None:
            np.random.seed(seed)
        
        # 市場リターンに対してニュートラルなリターンを生成
        market_returns = price_data.pct_change().fillna(0)
        market_vol = market_returns.std()
        
        if market_vol == 0:
            neutral_returns = pd.Series([0] * len(price_data), index=price_data.index)
        else:
            # 目標ボラティリティに調整したノイズを生成（日次頻度を想定）
            noise = np.random.normal(0, target_volatility / np.sqrt(252), len(price_data))
            neutral_returns = pd.Series(noise, index=price_data.index)
        
        # メトリクス計算
        from .statistical_validator import StatisticalValidator
        validator = StatisticalValidator(self.config)
        metrics = validator.calculate_metrics(neutral_returns)
        
        return BenchmarkStrategy(
            name="Market Neutral",
            description=f"マーケットニュートラル戦略（目標ボラティリティ: {target_volatility:.1%}）",
            returns=neutral_returns,
            metrics=metrics
        )
    
    def compare_with_benchmarks(
        self,
        strategy_name: str,
        strategy_returns: pd.Series,
        price_data: pd.Series,
        custom_benchmarks: Optional[List[BenchmarkStrategy]] = None
    ) -> BenchmarkComparison:
        """
        戦略をベンチマークと比較
        
        Args:
            strategy_name: 戦略名
            strategy_returns: 戦略のリターン
            price_data: 市場価格データ
            custom_benchmarks: カスタムベンチマークのリスト
            
        Returns:
            BenchmarkComparison: 比較結果
        """
        # 戦略メトリクス計算
        from .statistical_validator import StatisticalValidator
        validator = StatisticalValidator(self.config)
        strategy_metrics = validator.calculate_metrics(strategy_returns)
        
        # デフォルトベンチマーク作成
        benchmarks = []
        
        # Buy & Hold
        try:
            buy_hold = self.create_buy_and_hold_benchmark(price_data)
            benchmarks.append(buy_hold)
        except Exception as e:
            logger.warning(f"Failed to create Buy&Hold benchmark: {e}")
        
        # Random Trading
        try:
            random_trading = self.create_random_trading_benchmark(price_data)
            benchmarks.append(random_trading)
        except Exception as e:
            logger.warning(f"Failed to create Random Trading benchmark: {e}")
        
        # Market Neutral
        try:
            market_neutral = self.create_market_neutral_benchmark(price_data)
            benchmarks.append(market_neutral)
        except Exception as e:
            logger.warning(f"Failed to create Market Neutral benchmark: {e}")
        
        # カスタムベンチマーク追加
        if custom_benchmarks:
            benchmarks.extend(custom_benchmarks)
        
        # 統計的比較実行
        comparison_tests = []
        outperformance_summary = {}
        risk_adjusted_comparison = {}
        statistical_significance = {}
        
        for benchmark in benchmarks:
            # リターン期間を合わせる
            aligned_strategy, aligned_benchmark = self._align_returns(
                strategy_returns, benchmark.returns
            )
            
            if len(aligned_strategy) < self.min_sample_size:
                logger.warning(f"Insufficient data for comparison with {benchmark.name}")
                continue
            
            # 超過リターンの計算
            excess_returns = aligned_strategy - aligned_benchmark
            
            # 統計的有意性検定
            if len(excess_returns) > 1:
                try:
                    t_stat, p_value = stats.ttest_1samp(excess_returns, 0)
                    
                    test_result = SignificanceTestResult(
                        test_name=f"{benchmark.name} outperformance test",
                        statistic=t_stat,
                        p_value=p_value,
                        is_significant=p_value < self.significance_level and t_stat > 0
                    )
                    comparison_tests.append(test_result)
                    
                    # サマリー情報
                    outperformance_summary[benchmark.name] = test_result.is_significant
                    statistical_significance[benchmark.name] = 1 - p_value
                    
                except Exception as e:
                    logger.warning(f"Statistical test failed for {benchmark.name}: {e}")
            
            # リスク調整後比較（シャープレシオ比較）
            if benchmark.metrics.sharpe_ratio != 0:
                risk_adjusted_ratio = strategy_metrics.sharpe_ratio / benchmark.metrics.sharpe_ratio
                risk_adjusted_comparison[benchmark.name] = risk_adjusted_ratio
            else:
                # ベンチマークのシャープレシオが0の場合の適切な処理
                if strategy_metrics.sharpe_ratio > 0:
                    risk_adjusted_comparison[benchmark.name] = 999.0  # 大きな正の値で代替
                elif strategy_metrics.sharpe_ratio < 0:
                    risk_adjusted_comparison[benchmark.name] = -999.0  # 大きな負の値で代替
                else:
                    risk_adjusted_comparison[benchmark.name] = 0.0  # 両方とも0の場合
        
        return BenchmarkComparison(
            strategy_name=strategy_name,
            strategy_metrics=strategy_metrics,
            benchmarks=benchmarks,
            comparison_tests=comparison_tests,
            outperformance_summary=outperformance_summary,
            risk_adjusted_comparison=risk_adjusted_comparison,
            statistical_significance=statistical_significance
        )
    
    def generate_benchmark_report(
        self,
        comparison: BenchmarkComparison
    ) -> Dict[str, Any]:
        """
        ベンチマーク比較レポートを生成
        
        Args:
            comparison: ベンチマーク比較結果
            
        Returns:
            Dict[str, Any]: レポート内容
        """
        report = {
            "strategy_name": comparison.strategy_name,
            "strategy_performance": {
                "total_return": comparison.strategy_metrics.total_return,
                "sharpe_ratio": comparison.strategy_metrics.sharpe_ratio,
                "max_drawdown": comparison.strategy_metrics.max_drawdown,
                "win_rate": comparison.strategy_metrics.win_rate
            },
            "benchmark_comparisons": [],
            "summary": {
                "total_benchmarks": len(comparison.benchmarks),
                "outperformed_count": sum(comparison.outperformance_summary.values()),
                "statistically_significant_count": sum(1 for sig in comparison.statistical_significance.values() if sig > 0.95),
                "average_risk_adjusted_outperformance": np.mean(list(comparison.risk_adjusted_comparison.values())) if comparison.risk_adjusted_comparison else 0
            }
        }
        
        # 各ベンチマークとの詳細比較
        for benchmark in comparison.benchmarks:
            benchmark_info = {
                "name": benchmark.name,
                "description": benchmark.description,
                "performance": {
                    "total_return": benchmark.metrics.total_return,
                    "sharpe_ratio": benchmark.metrics.sharpe_ratio,
                    "max_drawdown": benchmark.metrics.max_drawdown,
                    "win_rate": benchmark.metrics.win_rate
                },
                "comparison": {
                    "outperforms": comparison.outperformance_summary.get(benchmark.name, False),
                    "statistical_significance": comparison.statistical_significance.get(benchmark.name, 0),
                    "risk_adjusted_ratio": comparison.risk_adjusted_comparison.get(benchmark.name, 0)
                }
            }
            report["benchmark_comparisons"].append(benchmark_info)
        
        # 総合評価
        if report["summary"]["total_benchmarks"] > 0:
            outperformance_rate = report["summary"]["outperformed_count"] / report["summary"]["total_benchmarks"]
            if outperformance_rate >= 0.8:
                overall_rating = "Excellent"
            elif outperformance_rate >= 0.6:
                overall_rating = "Good"
            elif outperformance_rate >= 0.4:
                overall_rating = "Average"
            else:
                overall_rating = "Poor"
        else:
            overall_rating = "No Data"
        
        report["summary"]["overall_rating"] = overall_rating
        
        return report
    
    def _align_returns(
        self,
        returns1: pd.Series,
        returns2: pd.Series
    ) -> Tuple[pd.Series, pd.Series]:
        """
        2つのリターンシリーズの期間を合わせる
        
        Args:
            returns1: 第1のリターンシリーズ
            returns2: 第2のリターンシリーズ
            
        Returns:
            Tuple[pd.Series, pd.Series]: 期間を合わせたリターンシリーズ
        """
        # 共通のインデックスを取得
        common_index = returns1.index.intersection(returns2.index)
        
        if len(common_index) == 0:
            # インデックスが全く重複しない場合、長さを合わせる
            min_length = min(len(returns1), len(returns2))
            aligned1 = returns1.iloc[:min_length].reset_index(drop=True)
            aligned2 = returns2.iloc[:min_length].reset_index(drop=True)
        else:
            # 共通インデックスでデータを合わせる
            aligned1 = returns1.loc[common_index]
            aligned2 = returns2.loc[common_index]
        
        return aligned1, aligned2