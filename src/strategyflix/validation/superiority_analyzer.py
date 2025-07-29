from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import mannwhitneyu, kruskal
import logging
from dataclasses import dataclass
from datetime import datetime

from ..core.models import Metrics
from ..core.config import StatisticalConfig
from .statistical_validator import SignificanceTestResult

logger = logging.getLogger(__name__)


@dataclass
class SuperiorityTest:
    """統計的優位性検定結果"""
    test_name: str
    hypothesis: str
    test_statistic: float
    p_value: Optional[float]  # None for failed tests
    effect_size: float
    confidence_interval: Optional[Tuple[float, float]]
    is_superior: bool
    interpretation: str


@dataclass
class SuperiorityAnalysis:
    """統計的優位性分析結果"""
    strategy_name: str
    benchmark_name: str
    superiority_tests: List[SuperiorityTest]
    overall_superiority: bool
    superiority_score: float  # 0-100のスコア
    risk_adjusted_superiority: Dict[str, Any]
    robustness_analysis: Dict[str, Any]


class StatisticalSuperiorityAnalyzer:
    """
    統計的優位性分析クラス
    
    戦略がベンチマークに対して統計的に優位であるかを
    多角的な検定手法で厳密に検証する
    """
    
    def __init__(self, config: StatisticalConfig):
        self.config = config
        self.significance_level = config.significance_level
        self.confidence_level = config.confidence_level
    
    def analyze_superiority(
        self,
        strategy_name: str,
        strategy_returns: pd.Series,
        benchmark_name: str,
        benchmark_returns: pd.Series
    ) -> SuperiorityAnalysis:
        """
        統計的優位性の包括的分析
        
        Args:
            strategy_name: 戦略名
            strategy_returns: 戦略リターン
            benchmark_name: ベンチマーク名
            benchmark_returns: ベンチマークリターン
            
        Returns:
            SuperiorityAnalysis: 優位性分析結果
        """
        # データの前処理と整合性チェック
        aligned_strategy, aligned_benchmark = self._align_and_validate_data(
            strategy_returns, benchmark_returns
        )
        
        # 各種統計的優位性検定を実行
        superiority_tests = []
        
        # 1. 平均リターンの優位性検定（対応のあるt検定）
        mean_superiority = self._test_mean_superiority(
            aligned_strategy, aligned_benchmark
        )
        superiority_tests.append(mean_superiority)
        
        # 2. 分布の優位性検定（Mann-Whitney U検定）
        distribution_superiority = self._test_distribution_superiority(
            aligned_strategy, aligned_benchmark
        )
        superiority_tests.append(distribution_superiority)
        
        # 3. シャープレシオの優位性検定
        sharpe_superiority = self._test_sharpe_superiority(
            aligned_strategy, aligned_benchmark
        )
        superiority_tests.append(sharpe_superiority)
        
        # 4. 確率的優位性検定（勝率ベース）
        stochastic_superiority = self._test_stochastic_superiority(
            aligned_strategy, aligned_benchmark
        )
        superiority_tests.append(stochastic_superiority)
        
        # 5. ドローダウン優位性検定
        drawdown_superiority = self._test_drawdown_superiority(
            aligned_strategy, aligned_benchmark
        )
        superiority_tests.append(drawdown_superiority)
        
        # 総合的な優位性判定
        overall_superiority = self._determine_overall_superiority(superiority_tests)
        
        # 優位性スコア計算（0-100）
        superiority_score = self._calculate_superiority_score(superiority_tests)
        
        # リスク調整後優位性分析
        risk_adjusted_superiority = self._analyze_risk_adjusted_superiority(
            aligned_strategy, aligned_benchmark
        )
        
        # ロバスト性分析
        robustness_analysis = self._analyze_robustness(
            aligned_strategy, aligned_benchmark
        )
        
        return SuperiorityAnalysis(
            strategy_name=strategy_name,
            benchmark_name=benchmark_name,
            superiority_tests=superiority_tests,
            overall_superiority=overall_superiority,
            superiority_score=superiority_score,
            risk_adjusted_superiority=risk_adjusted_superiority,
            robustness_analysis=robustness_analysis
        )
    
    def _test_mean_superiority(
        self,
        strategy_returns: pd.Series,
        benchmark_returns: pd.Series
    ) -> SuperiorityTest:
        """平均リターンの優位性検定"""
        excess_returns = strategy_returns - benchmark_returns
        
        if len(excess_returns) < 2:
            return SuperiorityTest(
                test_name="Mean Return Superiority Test",
                hypothesis="H1: Strategy mean return > Benchmark mean return",
                test_statistic=0,
                p_value=1.0,
                effect_size=0,
                confidence_interval=None,
                is_superior=False,
                interpretation="Insufficient data for testing"
            )
        
        # 対応のあるt検定（片側検定）
        t_stat, p_value_two_sided = stats.ttest_rel(strategy_returns, benchmark_returns)
        p_value = p_value_two_sided / 2 if t_stat > 0 else 1 - (p_value_two_sided / 2)
        
        # 効果量（Cohen's d）
        pooled_std = np.sqrt((strategy_returns.var() + benchmark_returns.var()) / 2)
        effect_size = (strategy_returns.mean() - benchmark_returns.mean()) / pooled_std if pooled_std > 0 else 0
        
        # 信頼区間（片側検定に対応）
        excess_mean = excess_returns.mean()
        excess_se = excess_returns.std() / np.sqrt(len(excess_returns))
        # 片側検定の信頼区間のため、confidence_levelを調整
        adjusted_confidence = (1 + self.confidence_level) / 2
        t_critical = stats.t.ppf(adjusted_confidence, len(excess_returns) - 1)
        ci_lower = excess_mean - t_critical * excess_se
        ci_upper = excess_mean + t_critical * excess_se
        
        is_superior = p_value < self.significance_level and t_stat > 0
        
        interpretation = self._interpret_effect_size(effect_size, "mean return")
        
        return SuperiorityTest(
            test_name="Mean Return Superiority Test",
            hypothesis="H1: Strategy mean return > Benchmark mean return",
            test_statistic=t_stat,
            p_value=p_value,
            effect_size=effect_size,
            confidence_interval=(ci_lower, ci_upper),
            is_superior=is_superior,
            interpretation=interpretation
        )
    
    def _test_distribution_superiority(
        self,
        strategy_returns: pd.Series,
        benchmark_returns: pd.Series
    ) -> SuperiorityTest:
        """分布の優位性検定（Mann-Whitney U検定）"""
        try:
            # Mann-Whitney U検定（片側検定）
            u_stat, p_value_two_sided = mannwhitneyu(
                strategy_returns, benchmark_returns, alternative='two-sided'
            )
            
            # 片側p値に変換
            u_stat_greater, p_value = mannwhitneyu(
                strategy_returns, benchmark_returns, alternative='greater'
            )
            
            # 効果量（rank-biserial correlation）
            n1, n2 = len(strategy_returns), len(benchmark_returns)
            effect_size = 1 - (2 * u_stat) / (n1 * n2)
            
            is_superior = p_value < self.significance_level
            
        except Exception as e:
            logger.warning(f"Mann-Whitney U test failed: {e}")
            return SuperiorityTest(
                test_name="Distribution Superiority Test",
                hypothesis="H1: Strategy distribution > Benchmark distribution",
                test_statistic=0,
                p_value=1.0,
                effect_size=0,
                confidence_interval=None,
                is_superior=False,
                interpretation="Test failed due to data issues"
            )
        
        interpretation = self._interpret_effect_size(effect_size, "distribution")
        
        return SuperiorityTest(
            test_name="Distribution Superiority Test",
            hypothesis="H1: Strategy distribution > Benchmark distribution",
            test_statistic=u_stat_greater,
            p_value=p_value,
            effect_size=effect_size,
            confidence_interval=None,
            is_superior=is_superior,
            interpretation=interpretation
        )
    
    def _test_sharpe_superiority(
        self,
        strategy_returns: pd.Series,
        benchmark_returns: pd.Series
    ) -> SuperiorityTest:
        """シャープレシオの優位性検定"""
        strategy_sharpe = strategy_returns.mean() / strategy_returns.std() if strategy_returns.std() > 0 else 0
        benchmark_sharpe = benchmark_returns.mean() / benchmark_returns.std() if benchmark_returns.std() > 0 else 0
        
        # Jobson & Korkie (1981) のシャープレシオ検定
        n = len(strategy_returns)
        if n < 10:
            return SuperiorityTest(
                test_name="Sharpe Ratio Superiority Test",
                hypothesis="H1: Strategy Sharpe ratio > Benchmark Sharpe ratio",
                test_statistic=0,
                p_value=1.0,
                effect_size=0,
                confidence_interval=None,
                is_superior=False,
                interpretation="Insufficient data for Sharpe ratio testing"
            )
        
        # 相関係数
        correlation = strategy_returns.corr(benchmark_returns)
        
        # 検定統計量の計算
        if abs(correlation) < 1:
            variance_diff = (strategy_returns.var() + benchmark_returns.var() - 
                           2 * correlation * strategy_returns.std() * benchmark_returns.std()) / n
            
            if variance_diff > 0:
                t_stat = (strategy_sharpe - benchmark_sharpe) / np.sqrt(variance_diff)
                p_value = 1 - stats.t.cdf(t_stat, n - 1)
            else:
                t_stat = 0
                p_value = 0.5
        else:
            t_stat = 0
            p_value = 0.5
        
        effect_size = strategy_sharpe - benchmark_sharpe
        is_superior = p_value < self.significance_level and strategy_sharpe > benchmark_sharpe
        
        interpretation = f"Strategy Sharpe: {strategy_sharpe:.3f}, Benchmark Sharpe: {benchmark_sharpe:.3f}"
        
        return SuperiorityTest(
            test_name="Sharpe Ratio Superiority Test",
            hypothesis="H1: Strategy Sharpe ratio > Benchmark Sharpe ratio",
            test_statistic=t_stat,
            p_value=p_value,
            effect_size=effect_size,
            confidence_interval=None,
            is_superior=is_superior,
            interpretation=interpretation
        )
    
    def _test_stochastic_superiority(
        self,
        strategy_returns: pd.Series,
        benchmark_returns: pd.Series
    ) -> SuperiorityTest:
        """確率的優位性検定（勝率ベース）"""
        # 戦略がベンチマークを上回る期間の比率
        outperformance = (strategy_returns > benchmark_returns).astype(int)
        win_rate = outperformance.mean()
        n = len(outperformance)
        
        # 二項検定（片側検定、H0: p = 0.5, H1: p > 0.5）
        successes = outperformance.sum()
        p_value = 1 - stats.binom.cdf(successes - 1, n, 0.5)
        
        # 効果量（勝率 - 0.5）
        effect_size = win_rate - 0.5
        
        # 検定統計量（z-score近似）
        z_stat = (win_rate - 0.5) / np.sqrt(0.25 / n) if n > 0 else 0
        
        is_superior = p_value < self.significance_level and win_rate > 0.5
        
        interpretation = f"Win rate: {win_rate:.1%} (wins {successes}/{n} periods)"
        
        return SuperiorityTest(
            test_name="Stochastic Superiority Test",
            hypothesis="H1: P(Strategy > Benchmark) > 0.5",
            test_statistic=z_stat,
            p_value=p_value,
            effect_size=effect_size,
            confidence_interval=None,
            is_superior=is_superior,
            interpretation=interpretation
        )
    
    def _test_drawdown_superiority(
        self,
        strategy_returns: pd.Series,
        benchmark_returns: pd.Series
    ) -> SuperiorityTest:
        """ドローダウン優位性検定"""
        # 累積リターンとドローダウン計算
        strategy_cumret = (1 + strategy_returns).cumprod()
        benchmark_cumret = (1 + benchmark_returns).cumprod()
        
        strategy_drawdowns = (strategy_cumret / strategy_cumret.expanding().max() - 1)
        benchmark_drawdowns = (benchmark_cumret / benchmark_cumret.expanding().max() - 1)
        
        strategy_max_dd = abs(strategy_drawdowns.min())
        benchmark_max_dd = abs(benchmark_drawdowns.min())
        
        # ドローダウン期間の比較（Mann-Whitney検定）
        try:
            u_stat, p_value = mannwhitneyu(
                abs(benchmark_drawdowns), abs(strategy_drawdowns), 
                alternative='greater'
            )
            
            effect_size = benchmark_max_dd - strategy_max_dd
            is_superior = p_value < self.significance_level
            
        except Exception:
            # フォールバック：単純な最大ドローダウン比較
            effect_size = benchmark_max_dd - strategy_max_dd
            is_superior = strategy_max_dd < benchmark_max_dd
            p_value = None  # テスト失敗を示す
            u_stat = 1 if is_superior else 0
        
        interpretation = f"Strategy Max DD: {strategy_max_dd:.1%}, Benchmark Max DD: {benchmark_max_dd:.1%}"
        
        return SuperiorityTest(
            test_name="Drawdown Superiority Test",
            hypothesis="H1: Strategy drawdown < Benchmark drawdown",
            test_statistic=u_stat,
            p_value=p_value,
            effect_size=effect_size,
            confidence_interval=None,
            is_superior=is_superior,
            interpretation=interpretation
        )
    
    def _determine_overall_superiority(
        self,
        superiority_tests: List[SuperiorityTest]
    ) -> bool:
        """総合的な優位性判定"""
        if not superiority_tests:
            return False
        
        # 有意な結果の数と全体の数
        significant_count = sum(1 for test in superiority_tests if test.is_superior)
        total_count = len(superiority_tests)
        
        # 少なくとも60%以上の検定で優位性が確認された場合に総合的に優位と判定
        return significant_count / total_count >= 0.6
    
    def _calculate_superiority_score(
        self,
        superiority_tests: List[SuperiorityTest]
    ) -> float:
        """優位性スコア計算（0-100）"""
        if not superiority_tests:
            return 0
        
        total_score = 0
        valid_tests = 0
        for test in superiority_tests:
            # p値がNoneの場合はテスト失敗としてスキップ
            if test.p_value is None:
                continue
                
            # p値から貢献度を計算
            significance_score = max(0, (1 - test.p_value) * 100) if test.is_superior else 0
            
            # 効果量から貢献度を計算
            effect_score = min(abs(test.effect_size) * 20, 25)  # 最大25点
            
            test_score = (significance_score * 0.7 + effect_score * 0.3)
            total_score += test_score
            valid_tests += 1
        
        # 平均スコア（有効なテストのみ）
        average_score = total_score / valid_tests if valid_tests > 0 else 0
        return min(100, max(0, average_score))
    
    def _analyze_risk_adjusted_superiority(
        self,
        strategy_returns: pd.Series,
        benchmark_returns: pd.Series
    ) -> Dict[str, Any]:
        """リスク調整後優位性分析"""
        strategy_vol = strategy_returns.std()
        benchmark_vol = benchmark_returns.std()
        
        strategy_sharpe = strategy_returns.mean() / strategy_vol if strategy_vol > 0 else 0
        benchmark_sharpe = benchmark_returns.mean() / benchmark_vol if benchmark_vol > 0 else 0
        
        return {
            "volatility_ratio": strategy_vol / benchmark_vol if benchmark_vol > 0 else float('inf'),
            "sharpe_ratio_difference": strategy_sharpe - benchmark_sharpe,
            "risk_adjusted_outperformance": strategy_sharpe > benchmark_sharpe,
            "volatility_efficiency": (strategy_returns.mean() / strategy_vol) / (benchmark_returns.mean() / benchmark_vol) if benchmark_vol > 0 and benchmark_returns.mean() != 0 else 0
        }
    
    def _analyze_robustness(
        self,
        strategy_returns: pd.Series,
        benchmark_returns: pd.Series
    ) -> Dict[str, Any]:
        """ロバスト性分析"""
        # 期間分割による安定性チェック
        n = len(strategy_returns)
        if n < 20:
            return {"robustness_score": 0, "periods_analyzed": 0}
        
        # 4分割して各期間での優位性をチェック
        chunk_size = n // 4
        period_superiority = []
        
        for i in range(4):
            start_idx = i * chunk_size
            end_idx = (i + 1) * chunk_size if i < 3 else n
            
            period_strategy = strategy_returns.iloc[start_idx:end_idx]
            period_benchmark = benchmark_returns.iloc[start_idx:end_idx]
            
            if len(period_strategy) > 5:  # 最小サンプル数
                period_excess = period_strategy.mean() - period_benchmark.mean()
                period_superiority.append(period_excess > 0)
        
        robust_periods = sum(period_superiority)
        robustness_score = robust_periods / len(period_superiority) * 100 if period_superiority else 0
        
        return {
            "robustness_score": robustness_score,
            "periods_analyzed": len(period_superiority),
            "consistent_periods": robust_periods,
            "is_robust": robustness_score >= 75  # 75%以上の期間で優位
        }
    
    def _interpret_effect_size(self, effect_size: float, metric_type: str) -> str:
        """効果量の解釈"""
        abs_effect = abs(effect_size)
        
        if abs_effect < 0.2:
            magnitude = "negligible"
        elif abs_effect < 0.5:
            magnitude = "small"
        elif abs_effect < 0.8:
            magnitude = "medium"
        else:
            magnitude = "large"
        
        direction = "positive" if effect_size > 0 else "negative"
        
        return f"{magnitude.title()} {direction} effect on {metric_type} (Cohen's d = {effect_size:.3f})"
    
    def _align_and_validate_data(
        self,
        returns1: pd.Series,
        returns2: pd.Series
    ) -> Tuple[pd.Series, pd.Series]:
        """データの整合性チェックと前処理"""
        # 共通期間の抽出
        common_index = returns1.index.intersection(returns2.index)
        
        if len(common_index) == 0:
            # インデックスが重複しない場合、長さを合わせる
            min_length = min(len(returns1), len(returns2))
            aligned1 = returns1.iloc[:min_length].reset_index(drop=True)
            aligned2 = returns2.iloc[:min_length].reset_index(drop=True)
        else:
            aligned1 = returns1.loc[common_index]
            aligned2 = returns2.loc[common_index]
        
        # 外れ値の除去（3σルール）
        combined = pd.concat([aligned1, aligned2], axis=1)
        combined_clean = combined[(np.abs(stats.zscore(combined)) < 3).all(axis=1)]
        
        if len(combined_clean) < len(combined) * 0.95:  # 5%以上のデータが除去された場合
            logger.warning(f"Removed {len(combined) - len(combined_clean)} outliers from data")
        
        return combined_clean.iloc[:, 0], combined_clean.iloc[:, 1]