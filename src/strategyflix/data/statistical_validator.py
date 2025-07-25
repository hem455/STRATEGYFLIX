from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import ttest_1samp, wilcoxon, jarque_bera, shapiro
import logging
from dataclasses import dataclass
from datetime import datetime

from ..core.models import (
    ValidationResult, 
    Metrics, 
    PerformanceDecay, 
    CertificationLevel,
    WarningLevel,
    DataSplit
)
from ..core.exceptions import (
    StatisticalValidationError,
    InsufficientSampleSizeError,
    PerformanceDecayError
)
from ..core.config import StatisticalConfig

logger = logging.getLogger(__name__)


@dataclass
class SignificanceTestResult:
    """統計的有意性検定結果"""
    test_name: str
    statistic: float
    p_value: float
    is_significant: bool
    critical_value: Optional[float] = None
    confidence_interval: Optional[Tuple[float, float]] = None


@dataclass
class OutOfSampleResult:
    """Out-of-Sample検証結果"""
    in_sample_metrics: Metrics
    out_of_sample_metrics: Metrics
    performance_decay: PerformanceDecay
    significance_tests: List[SignificanceTestResult]
    is_statistically_valid: bool
    certification_level: CertificationLevel


class StatisticalValidator:
    """
    統計検証エンジン
    
    Out-of-Sample検証、統計的有意性検定、Performance Decay計算など
    統計的厳密性を保証するための包括的な検証機能を提供
    """
    
    def __init__(self, config: StatisticalConfig):
        self.config = config
        self.significance_level = config.significance_level
        self.min_sample_size = config.min_sample_size
        self.max_performance_decay = config.max_performance_decay
        self.confidence_level = config.confidence_level
        self.bonferroni_correction = config.bonferroni_correction
    
    def validate_out_of_sample(
        self,
        strategy_id: str,
        in_sample_returns: pd.Series,
        out_of_sample_returns: pd.Series,
        benchmark_returns: Optional[pd.Series] = None
    ) -> OutOfSampleResult:
        """
        Out-of-Sample検証を実行
        
        Args:
            strategy_id: 戦略ID
            in_sample_returns: In-Sampleリターン
            out_of_sample_returns: Out-of-Sampleリターン
            benchmark_returns: ベンチマークリターン
            
        Returns:
            OutOfSampleResult: 検証結果
            
        Raises:
            InsufficientSampleSizeError: サンプルサイズが不十分
        """
        # サンプルサイズチェック
        if len(in_sample_returns) < self.min_sample_size:
            raise InsufficientSampleSizeError(
                f"In-sample size {len(in_sample_returns)} < {self.min_sample_size}"
            )
        
        if len(out_of_sample_returns) < self.min_sample_size:
            raise InsufficientSampleSizeError(
                f"Out-of-sample size {len(out_of_sample_returns)} < {self.min_sample_size}"
            )
        
        # メトリクス計算
        in_sample_metrics = self.calculate_metrics(in_sample_returns)
        out_of_sample_metrics = self.calculate_metrics(out_of_sample_returns)
        
        # Performance Decay計算
        performance_decay = self.calculate_performance_decay(
            in_sample_metrics,
            out_of_sample_metrics
        )
        
        # 統計的有意性検定
        significance_tests = self.run_significance_tests(
            out_of_sample_returns,
            benchmark_returns
        )
        
        # 統計的妥当性判定
        is_statistically_valid = self._evaluate_statistical_validity(
            performance_decay,
            significance_tests
        )
        
        # 認証レベル決定
        certification_level = self._determine_certification_level(
            performance_decay,
            significance_tests,
            out_of_sample_metrics
        )
        
        result = OutOfSampleResult(
            in_sample_metrics=in_sample_metrics,
            out_of_sample_metrics=out_of_sample_metrics,
            performance_decay=performance_decay,
            significance_tests=significance_tests,
            is_statistically_valid=is_statistically_valid,
            certification_level=certification_level
        )
        
        logger.info(f"Out-of-sample validation completed for {strategy_id}")
        logger.info(f"Performance decay: {performance_decay.decay_percentage:.2%}")
        logger.info(f"Certification level: {certification_level.value}")
        
        return result
    
    def calculate_metrics(self, returns: pd.Series) -> Metrics:
        """
        パフォーマンスメトリクスを計算
        
        Args:
            returns: リターン系列
            
        Returns:
            Metrics: 計算されたメトリクス
        """
        if len(returns) == 0:
            return Metrics(
                total_return=0.0,
                sharpe_ratio=0.0,
                max_drawdown=0.0,
                win_rate=0.0,
                profit_factor=0.0,
                trade_count=0,
                statistical_significance=0.0
            )
        
        # 基本的な収益指標
        total_return = (1 + returns).prod() - 1
        annual_return = (1 + total_return) ** (252 / len(returns)) - 1
        
        # リスク指標
        volatility = returns.std() * np.sqrt(252)
        sharpe_ratio = annual_return / volatility if volatility > 0 else 0
        
        # ドローダウン計算
        cumulative_returns = (1 + returns).cumprod()
        rolling_max = cumulative_returns.expanding().max()
        drawdowns = (cumulative_returns - rolling_max) / rolling_max
        max_drawdown = abs(drawdowns.min())
        
        # 勝率計算
        win_rate = (returns > 0).mean()
        
        # プロフィットファクター
        positive_returns = returns[returns > 0].sum()
        negative_returns = abs(returns[returns < 0].sum())
        profit_factor = positive_returns / negative_returns if negative_returns > 0 else float('inf')
        
        # 統計的有意性（t検定）
        if len(returns) > 1:
            t_stat, p_value = ttest_1samp(returns, 0)
            statistical_significance = 1 - p_value
        else:
            statistical_significance = 0.0
        
        return Metrics(
            total_return=total_return,
            sharpe_ratio=sharpe_ratio,
            max_drawdown=max_drawdown,
            win_rate=win_rate,
            profit_factor=profit_factor,
            trade_count=len(returns),
            statistical_significance=statistical_significance
        )
    
    def calculate_performance_decay(
        self,
        in_sample_metrics: Metrics,
        out_of_sample_metrics: Metrics
    ) -> PerformanceDecay:
        """
        Performance Decayを計算
        
        Args:
            in_sample_metrics: In-Sampleメトリクス
            out_of_sample_metrics: Out-of-Sampleメトリクス
            
        Returns:
            PerformanceDecay: パフォーマンス劣化情報
        """
        # シャープレシオベースの劣化率計算
        if in_sample_metrics.sharpe_ratio <= 0:
            decay_percentage = 1.0  # 100%劣化
        else:
            decay_percentage = 1 - (
                out_of_sample_metrics.sharpe_ratio / in_sample_metrics.sharpe_ratio
            )
        
        # 劣化の許容性判定
        is_acceptable = decay_percentage <= self.max_performance_decay
        
        # 警告レベル決定
        if decay_percentage <= 0.2:  # 20%以下
            warning_level = WarningLevel.LOW
        elif decay_percentage <= 0.3:  # 30%以下
            warning_level = WarningLevel.MEDIUM
        elif decay_percentage <= 0.5:  # 50%以下
            warning_level = WarningLevel.HIGH
        else:
            warning_level = WarningLevel.CRITICAL
        
        return PerformanceDecay(
            decay_percentage=decay_percentage,
            is_acceptable=is_acceptable,
            warning_level=warning_level
        )
    
    def run_significance_tests(
        self,
        returns: pd.Series,
        benchmark_returns: Optional[pd.Series] = None
    ) -> List[SignificanceTestResult]:
        """
        統計的有意性検定を実行
        
        Args:
            returns: 検定対象のリターン
            benchmark_returns: ベンチマークリターン
            
        Returns:
            List[SignificanceTestResult]: 検定結果リスト
        """
        tests = []
        alpha = self.significance_level
        
        # 1. One-sample t-test (returns != 0)
        if len(returns) > 1:
            t_stat, p_value = ttest_1samp(returns, 0)
            tests.append(SignificanceTestResult(
                test_name="One-sample t-test",
                statistic=t_stat,
                p_value=p_value,
                is_significant=p_value < alpha,
                critical_value=stats.t.ppf(1 - alpha/2, len(returns) - 1)
            ))
        
        # 2. Wilcoxon signed-rank test (non-parametric)
        if len(returns) > 1:
            try:
                w_stat, p_value = wilcoxon(returns, alternative='two-sided')
                tests.append(SignificanceTestResult(
                    test_name="Wilcoxon signed-rank test",
                    statistic=w_stat,
                    p_value=p_value,
                    is_significant=p_value < alpha
                ))
            except ValueError as e:
                logger.warning(f"Wilcoxon test failed: {e}")
        
        # 3. Normality tests
        if len(returns) >= 8:  # Shapiro-Wilk requires n >= 3, but more reliable with n >= 8
            try:
                sw_stat, sw_p = shapiro(returns)
                tests.append(SignificanceTestResult(
                    test_name="Shapiro-Wilk normality test",
                    statistic=sw_stat,
                    p_value=sw_p,
                    is_significant=sw_p < alpha  # 正規性の棄却
                ))
            except Exception as e:
                logger.warning(f"Shapiro-Wilk test failed: {e}")
        
        if len(returns) >= 20:  # Jarque-Bera requires larger sample
            try:
                jb_stat, jb_p = jarque_bera(returns)
                tests.append(SignificanceTestResult(
                    test_name="Jarque-Bera normality test",
                    statistic=jb_stat,
                    p_value=jb_p,
                    is_significant=jb_p < alpha  # 正規性の棄却
                ))
            except Exception as e:
                logger.warning(f"Jarque-Bera test failed: {e}")
        
        # 4. Benchmark comparison (if provided)
        if benchmark_returns is not None and len(benchmark_returns) == len(returns):
            excess_returns = returns - benchmark_returns
            if len(excess_returns) > 1:
                t_stat, p_value = ttest_1samp(excess_returns, 0)
                tests.append(SignificanceTestResult(
                    test_name="Benchmark outperformance t-test",
                    statistic=t_stat,
                    p_value=p_value,
                    is_significant=p_value < alpha and t_stat > 0
                ))
        
        # Bonferroni補正の適用
        if self.bonferroni_correction and len(tests) > 1:
            corrected_alpha = alpha / len(tests)
            for test in tests:
                test.is_significant = test.p_value < corrected_alpha
        
        return tests
    
    def calculate_confidence_intervals(
        self,
        returns: pd.Series,
        confidence_level: float = None
    ) -> Dict[str, Tuple[float, float]]:
        """
        信頼区間を計算
        
        Args:
            returns: リターンシリーズ
            confidence_level: 信頼水準
            
        Returns:
            Dict[str, Tuple[float, float]]: メトリクス別信頼区間
        """
        if confidence_level is None:
            confidence_level = self.confidence_level
        
        alpha = 1 - confidence_level
        n = len(returns)
        
        if n < 2:
            return {}
        
        # リターンの信頼区間
        mean_return = returns.mean()
        std_return = returns.std()
        t_critical = stats.t.ppf(1 - alpha/2, n - 1)
        margin_error = t_critical * std_return / np.sqrt(n)
        
        intervals = {
            "mean_return": (
                mean_return - margin_error,
                mean_return + margin_error
            )
        }
        
        # シャープレシオの信頼区間（近似）
        sharpe_ratio = mean_return / std_return if std_return > 0 else 0
        if std_return > 0:
            sharpe_se = np.sqrt((1 + sharpe_ratio**2 / 2) / n)
            intervals["sharpe_ratio"] = (
                sharpe_ratio - t_critical * sharpe_se,
                sharpe_ratio + t_critical * sharpe_se
            )
        
        return intervals
    
    def _evaluate_statistical_validity(
        self,
        performance_decay: PerformanceDecay,
        significance_tests: List[SignificanceTestResult]
    ) -> bool:
        """統計的妥当性を評価"""
        # Performance Decayが許容範囲内かチェック
        if not performance_decay.is_acceptable:
            return False
        
        # 少なくとも1つの有意性検定をパスしているかチェック
        has_significant_result = any(
            test.is_significant and test.test_name.endswith("t-test")
            for test in significance_tests
        )
        
        return has_significant_result
    
    def _determine_certification_level(
        self,
        performance_decay: PerformanceDecay,
        significance_tests: List[SignificanceTestResult],
        metrics: Metrics
    ) -> CertificationLevel:
        """認証レベルを決定"""
        # GOLDレベル: 全条件クリア
        if (performance_decay.decay_percentage <= 0.2 and
            performance_decay.is_acceptable and
            metrics.sharpe_ratio > 1.0 and
            any(test.is_significant for test in significance_tests if test.test_name.endswith("t-test"))):
            return CertificationLevel.GOLD
        
        # SILVERレベル: 基本条件クリア
        if (performance_decay.is_acceptable and
            metrics.sharpe_ratio > 0.5 and
            any(test.is_significant for test in significance_tests if test.test_name.endswith("t-test"))):
            return CertificationLevel.SILVER
        
        # BRONZEレベル: 最低限の条件クリア
        if (performance_decay.decay_percentage <= 0.5 and
            metrics.sharpe_ratio > 0):
            return CertificationLevel.BRONZE
        
        # REDレベル: 統計的に無意味
        return CertificationLevel.RED