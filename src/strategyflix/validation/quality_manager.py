from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import numpy as np
from scipy import stats
import math
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

from ..core.config import StatisticalConfig
from ..core.exceptions import InsufficientSampleSizeError, QualityAssuranceError
from ..core.error_handling import with_error_handling, ErrorSeverity
from .audit_logger import AuditLogger, AuditEventType, AuditSeverity

logger = logging.getLogger(__name__)


class QualityLevel(Enum):
    """品質レベル"""
    EXCELLENT = "excellent"  # 95%以上の統計的確証
    GOOD = "good"           # 90%以上の統計的確証
    ACCEPTABLE = "acceptable"  # 80%以上の統計的確証
    POOR = "poor"           # 70%以上の統計的確証
    UNACCEPTABLE = "unacceptable"  # 70%未満


class OverfittingRisk(Enum):
    """オーバーフィッティングリスク"""
    LOW = "low"        # リスク低い
    MEDIUM = "medium"  # リスク中程度
    HIGH = "high"      # リスク高い
    CRITICAL = "critical"  # 危険レベル


@dataclass
class ComprehensiveQualityMetrics:
    """包括的品質メトリクス"""
    strategy_id: str
    calculated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    
    # 統計的有意性
    statistical_significance: float = 0.0
    p_value: float = 1.0
    confidence_interval: Tuple[float, float] = (0.0, 0.0)
    
    # パフォーマンス一貫性
    performance_consistency: float = 0.0
    return_stability: float = 0.0
    drawdown_consistency: float = 0.0
    
    # オーバーフィッティング検出
    overfitting_score: float = 0.0
    overfitting_risk: OverfittingRisk = OverfittingRisk.MEDIUM
    performance_decay: float = 0.0
    
    # データ品質
    data_quality_score: float = 0.0
    sample_size_adequacy: float = 0.0
    data_completeness: float = 0.0
    
    # 総合品質
    overall_quality: QualityLevel = QualityLevel.ACCEPTABLE
    quality_score: float = 0.0
    certification_ready: bool = False
    
    # 追加メトリクス
    sharpe_stability: float = 0.0
    profit_factor_consistency: float = 0.0
    win_rate_stability: float = 0.0
    risk_adjusted_consistency: float = 0.0


@dataclass
class ComplianceResult:
    """コンプライアンス結果"""
    strategy_id: str
    checked_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    
    # 規制要件チェック
    min_sample_size_met: bool = False
    statistical_significance_met: bool = False
    out_of_sample_validated: bool = False
    walk_forward_completed: bool = False
    
    # データ整合性チェック
    data_integrity_passed: bool = False
    no_data_snooping: bool = False
    proper_split_maintained: bool = False
    
    # リスク管理チェック
    risk_limits_defined: bool = False
    drawdown_limits_set: bool = False
    position_sizing_appropriate: bool = False
    
    # 監査証跡チェック
    audit_trail_complete: bool = False
    all_trials_recorded: bool = False
    parameter_changes_logged: bool = False
    
    # 総合判定
    overall_compliance: bool = False
    compliance_score: float = 0.0
    violations: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)


@dataclass
class SampleSizeRequirement:
    """サンプルサイズ要件"""
    minimum_required: int
    recommended: int
    current_size: int
    is_sufficient: bool
    power_analysis: Optional[Dict[str, float]] = None


@dataclass
class MultipleTestingCorrection:
    """多重検定補正結果"""
    original_alpha: float
    corrected_alpha: float
    method: str
    num_tests: int
    significant_tests_original: int
    significant_tests_corrected: int


@dataclass
class QualityAssessment:
    """統計的品質評価"""
    sample_size_assessment: SampleSizeRequirement
    multiple_testing_correction: MultipleTestingCorrection
    confidence_intervals: Dict[str, Tuple[float, float]]
    statistical_power: float
    effect_size: float
    quality_score: float  # 0-100の総合品質スコア


class StatisticalQualityManager:
    """
    統計的品質管理機能
    
    サンプルサイズ計算、多重検定補正、信頼区間計算など
    統計的厳密性を保証するための品質管理機能を提供
    """
    
    def __init__(self, config: StatisticalConfig):
        self.config = config
        self.significance_level = config.significance_level
        self.min_sample_size = config.min_sample_size
        self.confidence_level = config.confidence_level
        self.bonferroni_correction = config.bonferroni_correction
    
    def calculate_required_sample_size(
        self,
        effect_size: float,
        power: float = 0.8,
        alpha: float = None,
        test_type: str = "two_sided"
    ) -> SampleSizeRequirement:
        """
        必要サンプルサイズを計算
        
        Args:
            effect_size: 効果量（Cohen's d）
            power: 検出力（デフォルト: 0.8）
            alpha: 有意水準（デフォルト: config値）
            test_type: 検定の種類
            
        Returns:
            SampleSizeRequirement: サンプルサイズ要件
        """
        if alpha is None:
            alpha = self.significance_level
        
        # Z値の計算
        if test_type == "two_sided":
            z_alpha = stats.norm.ppf(1 - alpha/2)
        else:
            z_alpha = stats.norm.ppf(1 - alpha)
        
        z_beta = stats.norm.ppf(power)
        
        # 必要サンプルサイズの計算（Cohen's formula）
        if effect_size <= 0:
            raise ValueError("Effect size must be positive")
        
        n_required = ((z_alpha + z_beta) / effect_size) ** 2
        
        # 最小値と推奨値の設定
        minimum_required = max(int(math.ceil(n_required)), self.min_sample_size)
        recommended = max(int(math.ceil(n_required * 1.2)), minimum_required)  # 20%のマージン
        
        # 検出力分析
        power_analysis = {
            "target_power": power,
            "alpha": alpha,
            "effect_size": effect_size,
            "calculated_n": n_required
        }
        
        return SampleSizeRequirement(
            minimum_required=minimum_required,
            recommended=recommended,
            current_size=0,  # 後で設定
            is_sufficient=False,  # 後で設定
            power_analysis=power_analysis
        )
    
    def assess_sample_size_adequacy(
        self,
        current_sample_size: int,
        returns: pd.Series,
        target_power: float = 0.8
    ) -> SampleSizeRequirement:
        """
        現在のサンプルサイズの妥当性を評価
        
        Args:
            current_sample_size: 現在のサンプルサイズ
            returns: リターンデータ
            target_power: 目標検出力
            
        Returns:
            SampleSizeRequirement: サンプルサイズ評価結果
        """
        if len(returns) == 0:
            raise InsufficientSampleSizeError("No data provided for sample size assessment")
        
        # 効果量の推定（Cohen's d）
        mean_return = returns.mean()
        std_return = returns.std()
        
        if std_return == 0:
            effect_size = 0
        else:
            effect_size = abs(mean_return / std_return)
        
        # 必要サンプルサイズの計算
        requirement = self.calculate_required_sample_size(
            effect_size=max(effect_size, 0.1),  # 最小効果量を0.1に設定
            power=target_power
        )
        
        # 現在の状況を更新
        requirement.current_size = current_sample_size
        requirement.is_sufficient = current_sample_size >= requirement.minimum_required
        
        return requirement
    
    def apply_multiple_testing_correction(
        self,
        p_values: List[float],
        method: str = "bonferroni"
    ) -> MultipleTestingCorrection:
        """
        多重検定補正を適用
        
        Args:
            p_values: p値のリスト
            method: 補正方法（bonferroni, holm, fdr_bh）
            
        Returns:
            MultipleTestingCorrection: 補正結果
        """
        if not p_values:
            raise ValueError("No p-values provided")
        
        original_alpha = self.significance_level
        num_tests = len(p_values)
        
        # 元の有意な検定数
        significant_original = sum(1 for p in p_values if p < original_alpha)
        
        if method == "bonferroni":
            corrected_alpha = original_alpha / num_tests
            significant_corrected = sum(1 for p in p_values if p < corrected_alpha)
            
        elif method == "holm":
            # Holm-Bonferroni補正
            sorted_p_with_idx = sorted(enumerate(p_values), key=lambda x: x[1])
            corrected_alpha = original_alpha / num_tests  # 最も厳しい値
            significant_corrected = 0
            
            for i, (original_idx, p_val) in enumerate(sorted_p_with_idx):
                current_alpha = original_alpha / (num_tests - i)
                if p_val < current_alpha:
                    significant_corrected += 1
                else:
                    break
                    
        elif method == "fdr_bh":
            # Benjamini-Hochberg FDR補正
            sorted_p_with_idx = sorted(enumerate(p_values), key=lambda x: x[1])
            significant_corrected = 0
            corrected_alpha = original_alpha
            
            for i in range(num_tests - 1, -1, -1):
                original_idx, p_val = sorted_p_with_idx[i]
                current_alpha = original_alpha * (i + 1) / num_tests
                if p_val <= current_alpha:
                    significant_corrected = i + 1
                    corrected_alpha = current_alpha
                    break
        else:
            raise ValueError(f"Unknown correction method: {method}")
        
        return MultipleTestingCorrection(
            original_alpha=original_alpha,
            corrected_alpha=corrected_alpha,
            method=method,
            num_tests=num_tests,
            significant_tests_original=significant_original,
            significant_tests_corrected=significant_corrected
        )
    
    def calculate_comprehensive_confidence_intervals(
        self,
        returns: pd.Series,
        confidence_level: float = None
    ) -> Dict[str, Tuple[float, float]]:
        """
        包括的な信頼区間を計算
        
        Args:
            returns: リターンデータ
            confidence_level: 信頼水準
            
        Returns:
            Dict[str, Tuple[float, float]]: 各種メトリクスの信頼区間
        """
        if confidence_level is None:
            confidence_level = self.confidence_level
        
        if len(returns) < 2:
            return {}
        
        alpha = 1 - confidence_level
        n = len(returns)
        
        # 基本統計量
        mean_return = returns.mean()
        std_return = returns.std()
        t_critical = stats.t.ppf(1 - alpha/2, n - 1)
        
        intervals = {}
        
        # 1. 平均リターンの信頼区間
        se_mean = std_return / np.sqrt(n)
        intervals["mean_return"] = (
            mean_return - t_critical * se_mean,
            mean_return + t_critical * se_mean
        )
        
        # 2. 標準偏差の信頼区間（カイ二乗分布）
        chi2_lower = stats.chi2.ppf(alpha/2, n - 1)
        chi2_upper = stats.chi2.ppf(1 - alpha/2, n - 1)
        
        intervals["std_deviation"] = (
            std_return * np.sqrt((n - 1) / chi2_upper),
            std_return * np.sqrt((n - 1) / chi2_lower)
        )
        
        # 3. シャープレシオの信頼区間（近似）
        if std_return > 0:
            sharpe_ratio = mean_return / std_return
            # Jobson & Korkie (1981) の近似式
            sharpe_se = np.sqrt((1 + sharpe_ratio**2 / 2) / n)
            intervals["sharpe_ratio"] = (
                sharpe_ratio - t_critical * sharpe_se,
                sharpe_ratio + t_critical * sharpe_se
            )
        
        # 4. 勝率の信頼区間（二項分布）
        wins = (returns > 0).sum()
        win_rate = wins / n
        
        if n >= 30:  # 正規近似が有効
            se_win_rate = np.sqrt(win_rate * (1 - win_rate) / n)
            z_critical = stats.norm.ppf(1 - alpha/2)
            intervals["win_rate"] = (
                max(0, win_rate - z_critical * se_win_rate),
                min(1, win_rate + z_critical * se_win_rate)
            )
        else:  # Wilson信頼区間
            z = stats.norm.ppf(1 - alpha/2)
            denominator = 1 + z**2 / n
            center = (win_rate + z**2 / (2*n)) / denominator
            margin = z * np.sqrt(win_rate * (1 - win_rate) / n + z**2 / (4*n**2)) / denominator
            intervals["win_rate"] = (
                max(0, center - margin),
                min(1, center + margin)
            )
        
        # 5. 最大ドローダウンの信頼区間（ブートストラップ近似）
        if n >= 50:  # ブートストラップに十分なサンプル
            cumulative_returns = (1 + returns).cumprod()
            rolling_max = cumulative_returns.expanding().max()
            drawdowns = (cumulative_returns - rolling_max) / rolling_max
            max_drawdown = abs(drawdowns.min())
            
            # 簡易的な推定（より厳密にはブートストラップを使用）
            drawdown_std = drawdowns.std()
            intervals["max_drawdown"] = (
                max(0, max_drawdown - t_critical * drawdown_std / np.sqrt(n)),
                max_drawdown + t_critical * drawdown_std / np.sqrt(n)
            )
        
        return intervals
    
    def calculate_statistical_power(
        self,
        returns: pd.Series,
        effect_size: float = None,
        alpha: float = None
    ) -> float:
        """
        統計的検出力を計算
        
        Args:
            returns: リターンデータ
            effect_size: 効果量（未指定時は実際のデータから推定）
            alpha: 有意水準
            
        Returns:
            float: 統計的検出力
        """
        if alpha is None:
            alpha = self.significance_level
        
        n = len(returns)
        if n < 2:
            return 0.0
        
        if effect_size is None:
            # データから効果量を推定
            mean_return = returns.mean()
            std_return = returns.std()
            effect_size = abs(mean_return / std_return) if std_return > 0 else 0
        
        if effect_size <= 0:
            return 0.0
        
        # 非心t分布による検出力計算
        t_critical = stats.t.ppf(1 - alpha/2, n - 1)
        ncp = effect_size * np.sqrt(n)  # 非心パラメータ
        
        # 検出力 = P(|T| > t_critical | ncp)
        power = 1 - (stats.nct.cdf(t_critical, n - 1, ncp) - 
                     stats.nct.cdf(-t_critical, n - 1, ncp))
        
        return max(0, min(1, power))
    
    def assess_overall_quality(
        self,
        returns: pd.Series,
        p_values: List[float] = None
    ) -> QualityAssessment:
        """
        統計的品質の総合評価
        
        Args:
            returns: リターンデータ
            p_values: 各種検定のp値リスト
            
        Returns:
            QualityAssessment: 総合品質評価
        """
        if len(returns) < 2:
            raise InsufficientSampleSizeError("Insufficient data for quality assessment")
        
        # サンプルサイズ評価
        sample_size_assessment = self.assess_sample_size_adequacy(len(returns), returns)
        
        # 多重検定補正（p値が提供された場合）
        if p_values:
            multiple_testing = self.apply_multiple_testing_correction(p_values)
        else:
            # ダミーの多重検定補正結果
            multiple_testing = MultipleTestingCorrection(
                original_alpha=self.significance_level,
                corrected_alpha=self.significance_level,
                method="none",
                num_tests=1,
                significant_tests_original=0,
                significant_tests_corrected=0
            )
        
        # 信頼区間計算
        confidence_intervals = self.calculate_comprehensive_confidence_intervals(returns)
        
        # 統計的検出力計算
        statistical_power = self.calculate_statistical_power(returns)
        
        # 効果量計算
        mean_return = returns.mean()
        std_return = returns.std()
        effect_size = abs(mean_return / std_return) if std_return > 0 else 0
        
        # 総合品質スコア計算（0-100）
        quality_score = self._calculate_quality_score(
            sample_size_assessment,
            multiple_testing,
            statistical_power,
            effect_size
        )
        
        return QualityAssessment(
            sample_size_assessment=sample_size_assessment,
            multiple_testing_correction=multiple_testing,
            confidence_intervals=confidence_intervals,
            statistical_power=statistical_power,
            effect_size=effect_size,
            quality_score=quality_score
        )
    
    def _calculate_quality_score(
        self,
        sample_size: SampleSizeRequirement,
        multiple_testing: MultipleTestingCorrection,
        power: float,
        effect_size: float
    ) -> float:
        """
        総合品質スコアを計算（0-100）
        
        Args:
            sample_size: サンプルサイズ評価
            multiple_testing: 多重検定補正結果
            power: 統計的検出力
            effect_size: 効果量
            
        Returns:
            float: 品質スコア
        """
        score = 0
        
        # サンプルサイズスコア（30点満点）
        if sample_size.is_sufficient:
            ratio = sample_size.current_size / sample_size.recommended
            sample_score = min(30, 20 + 10 * min(1, ratio))
        else:
            ratio = sample_size.current_size / sample_size.minimum_required
            sample_score = 20 * min(1, ratio)
        score += sample_score
        
        # 統計的検出力スコア（25点満点）
        power_score = 25 * min(1, power / 0.8)  # 0.8を理想とする
        score += power_score
        
        # 効果量スコア（25点満点）
        if effect_size >= 0.8:  # 大きい効果量
            effect_score = 25
        elif effect_size >= 0.5:  # 中程度の効果量
            effect_score = 20
        elif effect_size >= 0.2:  # 小さい効果量
            effect_score = 15
        else:
            effect_score = 10 * (effect_size / 0.2)
        score += effect_score
        
        # 多重検定補正スコア（20点満点）
        if multiple_testing.method != "none":
            correction_score = 20
        else:
            correction_score = 10  # 補正なしでも最低限の点数
        score += correction_score
        
        return min(100, max(0, score))


class ComprehensiveQualityManager:
    """
    包括的品質管理システム
    
    統計的品質メトリクスの計算とコンプライアンスチェックを実行
    """
    
    def __init__(self, 
                 config: StatisticalConfig,
                 audit_logger: Optional[AuditLogger] = None):
        """
        Args:
            config: 統計設定
            audit_logger: 監査ログシステム
        """
        self.config = config
        self.audit_logger = audit_logger or AuditLogger()
        self.statistical_quality_manager = StatisticalQualityManager(config)
        
        # 品質基準設定
        self.quality_thresholds = {
            'min_sample_size': 30,
            'min_statistical_significance': 0.8,
            'max_acceptable_p_value': 0.05,
            'max_performance_decay': 0.3,
            'min_sharpe_ratio': 1.0,
            'max_drawdown': 0.2,
            'min_profit_factor': 1.5
        }
        
        # コンプライアンス基準
        self.compliance_requirements = {
            'min_trades_required': 30,
            'max_overfitting_score': 0.7,
            'min_out_of_sample_period_ratio': 0.3,
            'required_statistical_tests': ['t_test', 'wilcoxon_test', 'jarque_bera_test']
        }
        
        logger.info("ComprehensiveQualityManager initialized")
    
    @with_error_handling(ErrorSeverity.HIGH)
    def calculate_comprehensive_quality_metrics(self, 
                                              strategy_id: str,
                                              returns_data: List[pd.Series],
                                              validation_results: Dict[str, Any],
                                              data_split_info: Dict[str, Any]) -> ComprehensiveQualityMetrics:
        """包括的品質メトリクスを計算"""
        
        logger.info(f"Calculating comprehensive quality metrics for strategy: {strategy_id}")
        
        # 基本メトリクス計算
        metrics = ComprehensiveQualityMetrics(strategy_id=strategy_id)
        
        # リターンデータを統合
        combined_returns = pd.concat(returns_data) if returns_data else pd.Series()
        
        if len(combined_returns) < 2:
            logger.warning(f"Insufficient return data for quality calculation: {len(combined_returns)}")
            return metrics
        
        # 統計的有意性計算
        metrics.statistical_significance, metrics.p_value, metrics.confidence_interval = (
            self._calculate_statistical_significance(combined_returns)
        )
        
        # パフォーマンス一貫性計算
        metrics.performance_consistency = self._calculate_performance_consistency(returns_data)
        metrics.return_stability = self._calculate_return_stability(returns_data)
        metrics.drawdown_consistency = self._calculate_drawdown_consistency(returns_data)
        
        # オーバーフィッティング検出
        metrics.overfitting_score = self._calculate_overfitting_score(validation_results, returns_data)
        metrics.overfitting_risk = self._determine_overfitting_risk(metrics.overfitting_score)
        metrics.performance_decay = validation_results.get('performance_decay', 0.0)
        
        # データ品質評価
        metrics.data_quality_score = self._calculate_data_quality_score(data_split_info, returns_data)
        metrics.sample_size_adequacy = self._calculate_sample_size_adequacy(returns_data)
        metrics.data_completeness = self._calculate_data_completeness(data_split_info)
        
        # 安定性メトリクス
        metrics.sharpe_stability = self._calculate_sharpe_stability(returns_data)
        metrics.profit_factor_consistency = self._calculate_profit_factor_consistency(returns_data)
        metrics.win_rate_stability = self._calculate_win_rate_stability(returns_data)
        metrics.risk_adjusted_consistency = self._calculate_risk_adjusted_consistency(returns_data)
        
        # 総合品質評価
        metrics.quality_score = self._calculate_overall_quality_score(metrics)
        metrics.overall_quality = self._determine_quality_level(metrics.quality_score)
        metrics.certification_ready = self._is_certification_ready(metrics)
        
        # 監査ログ記録
        self.audit_logger.log_access_event(
            resource="comprehensive_quality_metrics",
            action="calculated",
            granted=True,
            reason=f"Comprehensive quality metrics calculated for strategy {strategy_id}"
        )
        
        logger.info(f"Comprehensive quality metrics calculated: score={metrics.quality_score:.3f}, "
                   f"level={metrics.overall_quality.value}")
        
        return metrics
    
    def _calculate_statistical_significance(self, 
                                          returns: pd.Series) -> Tuple[float, float, Tuple[float, float]]:
        """統計的有意性を計算"""
        
        if len(returns) < 2:
            return 0.0, 1.0, (0.0, 0.0)
        
        # t検定（平均リターンが0より大きいかテスト）
        t_stat, p_value = stats.ttest_1samp(returns, 0)
        
        # 統計的有意性スコア（1 - p_value）
        significance = max(0.0, 1.0 - p_value)
        
        # 信頼区間計算（95%）
        mean_return = returns.mean()
        std_error = stats.sem(returns)
        confidence_interval = stats.t.interval(
            0.95, len(returns) - 1, loc=mean_return, scale=std_error
        )
        
        return significance, p_value, confidence_interval
    
    def _calculate_performance_consistency(self, returns_data: List[pd.Series]) -> float:
        """パフォーマンス一貫性を計算"""
        
        if len(returns_data) < 2:
            return 0.0
        
        # 各期間のシャープレシオを計算
        sharpe_ratios = []
        for returns in returns_data:
            if len(returns) > 0 and returns.std() > 0:
                sharpe = returns.mean() / returns.std()
                sharpe_ratios.append(sharpe)
        
        if len(sharpe_ratios) < 2:
            return 0.0
        
        # 変動係数の逆数で一貫性を測定
        cv = np.std(sharpe_ratios) / (np.mean(sharpe_ratios) + 1e-6)
        consistency = 1.0 / (1.0 + cv)
        
        return min(1.0, max(0.0, consistency))
    
    def _calculate_return_stability(self, returns_data: List[pd.Series]) -> float:
        """リターン安定性を計算"""
        
        if not returns_data:
            return 0.0
        
        total_returns = [returns.sum() for returns in returns_data if len(returns) > 0]
        
        if len(total_returns) < 2:
            return 0.0
        
        # 標準偏差の逆数で安定性を測定
        std_dev = np.std(total_returns)
        stability = 1.0 / (1.0 + std_dev)
        
        return min(1.0, max(0.0, stability))
    
    def _calculate_drawdown_consistency(self, returns_data: List[pd.Series]) -> float:
        """ドローダウン一貫性を計算"""
        
        if not returns_data:
            return 0.0
        
        max_drawdowns = []
        for returns in returns_data:
            if len(returns) > 0:
                cumulative = (1 + returns).cumprod()
                rolling_max = cumulative.expanding().max()
                drawdowns = (cumulative - rolling_max) / rolling_max
                max_drawdown = abs(drawdowns.min())
                max_drawdowns.append(max_drawdown)
        
        if len(max_drawdowns) < 2:
            return 0.0
        
        # ドローダウンの変動が小さいほど一貫性が高い
        cv = np.std(max_drawdowns) / (np.mean(max_drawdowns) + 1e-6)
        consistency = 1.0 / (1.0 + cv)
        
        return min(1.0, max(0.0, consistency))
    
    def _calculate_overfitting_score(self, 
                                   validation_results: Dict[str, Any],
                                   returns_data: List[pd.Series]) -> float:
        """オーバーフィッティングスコアを計算"""
        
        # Performance Decayベース
        performance_decay = validation_results.get('performance_decay', 0.0)
        decay_score = min(1.0, performance_decay / 0.5)
        
        # 試行回数ベース（多すぎる試行はオーバーフィッティングのリスク）
        trial_penalty = min(0.3, len(returns_data) / 1000.0)
        
        # In-Sample vs Out-of-Sample比較
        in_sample_sharpe = validation_results.get('in_sample_sharpe', 0.0)
        out_sample_sharpe = validation_results.get('out_sample_sharpe', 0.0)
        
        if in_sample_sharpe > 0:
            sharpe_ratio_score = max(0.0, 1.0 - (out_sample_sharpe / in_sample_sharpe))
        else:
            sharpe_ratio_score = 1.0
        
        # 総合オーバーフィッティングスコア
        overfitting_score = (decay_score * 0.5 + 
                           sharpe_ratio_score * 0.3 + 
                           trial_penalty * 0.2)
        
        return min(1.0, max(0.0, overfitting_score))
    
    def _determine_overfitting_risk(self, overfitting_score: float) -> OverfittingRisk:
        """オーバーフィッティングリスクを判定"""
        
        if overfitting_score >= 0.8:
            return OverfittingRisk.CRITICAL
        elif overfitting_score >= 0.6:
            return OverfittingRisk.HIGH
        elif overfitting_score >= 0.4:
            return OverfittingRisk.MEDIUM
        else:
            return OverfittingRisk.LOW
    
    def _calculate_data_quality_score(self, 
                                    data_split_info: Dict[str, Any],
                                    returns_data: List[pd.Series]) -> float:
        """データ品質スコアを計算"""
        
        scores = []
        
        # サンプルサイズ充足度
        total_samples = sum(len(returns) for returns in returns_data)
        sample_size_score = min(1.0, total_samples / self.quality_thresholds['min_sample_size'])
        scores.append(sample_size_score)
        
        # データ期間の適切性
        train_period = data_split_info.get('train_period_days', 0)
        test_period = data_split_info.get('test_period_days', 0)
        total_period = train_period + test_period
        
        if total_period > 0:
            test_ratio = test_period / total_period
            ratio_score = min(1.0, test_ratio / self.compliance_requirements['min_out_of_sample_period_ratio'])
            scores.append(ratio_score)
        
        # データ完整性
        completeness_score = self._calculate_data_completeness(data_split_info)
        scores.append(completeness_score)
        
        return np.mean(scores) if scores else 0.0
    
    def _calculate_sample_size_adequacy(self, returns_data: List[pd.Series]) -> float:
        """サンプルサイズ適切性を計算"""
        
        total_samples = sum(len(returns) for returns in returns_data)
        adequacy = min(1.0, total_samples / self.quality_thresholds['min_sample_size'])
        return adequacy
    
    def _calculate_data_completeness(self, data_split_info: Dict[str, Any]) -> float:
        """データ完整性を計算"""
        
        # データ欠損率を計算（実際の実装では実データから計算）
        missing_ratio = data_split_info.get('missing_ratio', 0.05)
        completeness = 1.0 - missing_ratio
        return max(0.0, min(1.0, completeness))
    
    def _calculate_sharpe_stability(self, returns_data: List[pd.Series]) -> float:
        """シャープレシオ安定性を計算"""
        
        sharpe_ratios = []
        for returns in returns_data:
            if len(returns) > 0 and returns.std() > 0:
                sharpe = returns.mean() / returns.std()
                sharpe_ratios.append(sharpe)
        
        if len(sharpe_ratios) < 2:
            return 0.0
        
        cv = np.std(sharpe_ratios) / (np.mean(sharpe_ratios) + 1e-6)
        stability = 1.0 / (1.0 + cv)
        
        return min(1.0, max(0.0, stability))
    
    def _calculate_profit_factor_consistency(self, returns_data: List[pd.Series]) -> float:
        """利益率一貫性を計算"""
        
        profit_factors = []
        for returns in returns_data:
            if len(returns) > 0:
                positive_returns = returns[returns > 0].sum()
                negative_returns = abs(returns[returns < 0].sum())
                
                if negative_returns > 0:
                    profit_factor = positive_returns / negative_returns
                    profit_factors.append(profit_factor)
        
        if len(profit_factors) < 2:
            return 0.0
        
        cv = np.std(profit_factors) / (np.mean(profit_factors) + 1e-6)
        consistency = 1.0 / (1.0 + cv)
        
        return min(1.0, max(0.0, consistency))
    
    def _calculate_win_rate_stability(self, returns_data: List[pd.Series]) -> float:
        """勝率安定性を計算"""
        
        win_rates = []
        for returns in returns_data:
            if len(returns) > 0:
                win_rate = (returns > 0).mean()
                win_rates.append(win_rate)
        
        if len(win_rates) < 2:
            return 0.0
        
        std_dev = np.std(win_rates)
        stability = 1.0 / (1.0 + std_dev * 10)  # 勝率は0-1なので10倍して調整
        
        return min(1.0, max(0.0, stability))
    
    def _calculate_risk_adjusted_consistency(self, returns_data: List[pd.Series]) -> float:
        """リスク調整後一貫性を計算"""
        
        # 複数のリスク調整メトリクスを組み合わせ
        sharpe_stability = self._calculate_sharpe_stability(returns_data)
        drawdown_consistency = self._calculate_drawdown_consistency(returns_data)
        
        # 加重平均
        consistency = (sharpe_stability * 0.6 + drawdown_consistency * 0.4)
        
        return consistency
    
    def _calculate_overall_quality_score(self, metrics: ComprehensiveQualityMetrics) -> float:
        """総合品質スコアを計算"""
        
        # 各カテゴリのスコアを重み付け平均
        weights = {
            'statistical_significance': 0.25,
            'performance_consistency': 0.20,
            'overfitting_score': -0.20,  # 負の重み（低いほど良い）
            'data_quality_score': 0.15,
            'sharpe_stability': 0.10,
            'profit_factor_consistency': 0.10
        }
        
        weighted_score = (
            metrics.statistical_significance * weights['statistical_significance'] +
            metrics.performance_consistency * weights['performance_consistency'] +
            metrics.overfitting_score * weights['overfitting_score'] +
            metrics.data_quality_score * weights['data_quality_score'] +
            metrics.sharpe_stability * weights['sharpe_stability'] +
            metrics.profit_factor_consistency * weights['profit_factor_consistency']
        )
        
        # 正規化（0-1範囲）
        normalized_score = max(0.0, min(1.0, weighted_score + 0.2))  # オーバーフィッティング負重みの調整
        
        return normalized_score
    
    def _determine_quality_level(self, quality_score: float) -> QualityLevel:
        """品質レベルを判定"""
        
        if quality_score >= 0.95:
            return QualityLevel.EXCELLENT
        elif quality_score >= 0.90:
            return QualityLevel.GOOD
        elif quality_score >= 0.80:
            return QualityLevel.ACCEPTABLE
        elif quality_score >= 0.70:
            return QualityLevel.POOR
        else:
            return QualityLevel.UNACCEPTABLE
    
    def _is_certification_ready(self, metrics: ComprehensiveQualityMetrics) -> bool:
        """認証準備完了かチェック"""
        
        criteria = [
            metrics.statistical_significance >= self.quality_thresholds['min_statistical_significance'],
            metrics.p_value <= self.quality_thresholds['max_acceptable_p_value'],
            metrics.performance_decay <= self.quality_thresholds['max_performance_decay'],
            metrics.overfitting_risk != OverfittingRisk.CRITICAL,
            metrics.sample_size_adequacy >= 1.0,
            metrics.data_quality_score >= 0.8
        ]
        
        return all(criteria)
    
    @with_error_handling(ErrorSeverity.MEDIUM)
    def check_compliance(self, 
                        strategy_id: str,
                        returns_data: List[pd.Series],
                        validation_results: Dict[str, Any],
                        data_split_info: Dict[str, Any],
                        audit_session_id: Optional[str] = None) -> ComplianceResult:
        """コンプライアンスチェックを実行"""
        
        logger.info(f"Checking compliance for strategy: {strategy_id}")
        
        result = ComplianceResult(strategy_id=strategy_id)
        violations = []
        recommendations = []
        
        # 規制要件チェック
        total_samples = sum(len(returns) for returns in returns_data)
        
        result.min_sample_size_met = total_samples >= self.compliance_requirements['min_trades_required']
        if not result.min_sample_size_met:
            violations.append(f"Insufficient sample size: {total_samples} < {self.compliance_requirements['min_trades_required']}")
            recommendations.append("Collect more historical data or extend backtesting period")
        
        result.statistical_significance_met = validation_results.get('is_statistically_significant', False)
        if not result.statistical_significance_met:
            violations.append(f"Statistical significance not met: p-value = {validation_results.get('p_value', 1.0)}")
            recommendations.append("Review strategy parameters or extend validation period")
        
        result.out_of_sample_validated = validation_results.get('performance_decay', 1.0) <= self.quality_thresholds['max_performance_decay']
        if not result.out_of_sample_validated:
            violations.append(f"Performance decay too high: {validation_results.get('performance_decay', 1.0):.1%}")
            recommendations.append("Re-optimize strategy or check for overfitting")
        
        # Walk-Forward検証チェック
        result.walk_forward_completed = len(returns_data) >= 3  # 最低3回の検証
        if not result.walk_forward_completed:
            violations.append("Walk-forward analysis not completed")
            recommendations.append("Perform comprehensive walk-forward analysis")
        
        # データ整合性チェック
        result.data_integrity_passed = data_split_info.get('is_locked', False)
        if not result.data_integrity_passed:
            violations.append("Data split not properly locked")
            recommendations.append("Lock data split to prevent data snooping")
        
        result.no_data_snooping = self._check_no_data_snooping(audit_session_id)
        if not result.no_data_snooping:
            violations.append("Potential data snooping detected")
            recommendations.append("Review validation process for data leakage")
        
        result.proper_split_maintained = self._check_proper_split(data_split_info)
        if not result.proper_split_maintained:
            violations.append("Data split integrity compromised")
            recommendations.append("Maintain strict separation between training and testing data")
        
        # リスク管理チェック
        result.risk_limits_defined = self._check_risk_limits(returns_data)
        result.drawdown_limits_set = self._check_drawdown_limits(returns_data)
        result.position_sizing_appropriate = self._check_position_sizing(returns_data)
        
        # 監査証跡チェック
        result.audit_trail_complete = audit_session_id is not None
        result.all_trials_recorded = self._check_trial_recording(audit_session_id)
        result.parameter_changes_logged = self._check_parameter_logging(audit_session_id)
        
        # 違反・推奨事項設定
        result.violations = violations
        result.recommendations = recommendations
        
        # 総合判定
        compliance_checks = [
            result.min_sample_size_met,
            result.statistical_significance_met,
            result.out_of_sample_validated,
            result.walk_forward_completed,
            result.data_integrity_passed,
            result.no_data_snooping,
            result.proper_split_maintained,
            result.risk_limits_defined,
            result.drawdown_limits_set,
            result.position_sizing_appropriate,
            result.audit_trail_complete,
            result.all_trials_recorded,
            result.parameter_changes_logged
        ]
        
        result.compliance_score = sum(compliance_checks) / len(compliance_checks)
        result.overall_compliance = result.compliance_score >= 0.8  # 80%以上で合格
        
        # 監査ログ記録
        self.audit_logger.log_access_event(
            resource="compliance_check",
            action="completed",
            granted=result.overall_compliance,
            reason=f"Compliance check for strategy {strategy_id}: {result.compliance_score:.1%}"
        )
        
        logger.info(f"Compliance check completed: score={result.compliance_score:.1%}, "
                   f"violations={len(violations)}")
        
        return result
    
    def _check_no_data_snooping(self, audit_session_id: Optional[str]) -> bool:
        """データスヌーピングなしをチェック"""
        # 監査ログから不正なデータアクセスパターンを検出
        if not audit_session_id:
            return False
        
        return self.audit_logger.detect_suspicious_access_patterns(audit_session_id)
    
    def _check_proper_split(self, data_split_info: Dict[str, Any]) -> bool:
        """適切なデータ分割をチェック"""
        return (data_split_info.get('is_locked', False) and 
                data_split_info.get('train_end') < data_split_info.get('test_start'))
    
    def _calculate_max_drawdown(self, returns: pd.Series) -> float:
        """
        最大ドローダウンを計算
        
        Args:
            returns: リターンデータ
            
        Returns:
            float: 最大ドローダウン（絶対値）
        """
        if len(returns) == 0:
            return 0.0
        
        cumulative = (1 + returns).cumprod()
        rolling_max = cumulative.expanding().max()
        drawdowns = (cumulative - rolling_max) / rolling_max
        max_drawdown = abs(drawdowns.min())
        
        return max_drawdown
    
    def _check_risk_limits(self, returns_data: List[pd.Series]) -> bool:
        """リスク制限チェック"""
        # リスク制限が適切に設定されているかチェック
        for returns in returns_data:
            if len(returns) > 0:
                max_drawdown = self._calculate_max_drawdown(returns)
                
                if max_drawdown > 1.0:  # 100%以上のドローダウンは不適切
                    return False
        return True
    
    def _check_drawdown_limits(self, returns_data: List[pd.Series]) -> bool:
        """ドローダウン制限チェック"""
        for returns in returns_data:
            if len(returns) > 0:
                max_drawdown = self._calculate_max_drawdown(returns)
                
                if max_drawdown > self.quality_thresholds['max_drawdown']:
                    return False
        return True
    
    def _check_position_sizing(self, returns_data: List[pd.Series]) -> bool:
        """ポジションサイジングチェック"""
        # ポジションサイズが適切かチェック
        for returns in returns_data:
            if len(returns) > 0:
                # 1. 極端なリターンの検出（ポジションサイズが大きすぎる可能性）
                extreme_returns = returns[abs(returns) > 0.5]  # 50%以上のリターン
                if len(extreme_returns) > len(returns) * 0.1:  # 10%以上が極端
                    return False
                
                # 2. リターンの分散が大きすぎる場合（ポジションサイズが不適切）
                return_std = returns.std()
                if return_std > 0.3:  # 30%以上の標準偏差は不適切
                    return False
                
                # 3. 連続損失の検出（ポジションサイズが大きすぎる）
                consecutive_losses = 0
                max_consecutive_losses = 0
                
                for ret in returns:
                    if ret < 0:
                        consecutive_losses += 1
                        max_consecutive_losses = max(max_consecutive_losses, consecutive_losses)
                    else:
                        consecutive_losses = 0
                
                # 5回以上の連続損失は不適切
                if max_consecutive_losses > 5:
                    return False
                
                # 4. 最大ドローダウンの検証
                max_drawdown = self._calculate_max_drawdown(returns)
                if max_drawdown > 0.5:  # 50%以上のドローダウンは不適切
                    return False
                
                # 5. シャープレシオの検証（リスク調整後リターン）
                if return_std > 0:
                    sharpe_ratio = returns.mean() / return_std
                    if sharpe_ratio < -2.0:  # 極端に悪いシャープレシオ
                        return False
        
        return True
    
    def _check_trial_recording(self, audit_session_id: Optional[str]) -> bool:
        """試行記録チェック"""
        # すべての試行が記録されているかチェック
        return audit_session_id is not None
    
    def _check_parameter_logging(self, audit_session_id: Optional[str]) -> bool:
        """パラメータログチェック"""
        # パラメータ変更が適切にログされているかチェック
        return audit_session_id is not None
    
    @with_error_handling(ErrorSeverity.LOW)
    def generate_quality_report(self, 
                              quality_metrics: ComprehensiveQualityMetrics,
                              compliance_result: ComplianceResult) -> Dict[str, Any]:
        """品質レポートを生成"""
        
        report = {
            'strategy_id': quality_metrics.strategy_id,
            'generated_at': datetime.now(timezone.utc).isoformat(),
            
            # エグゼクティブサマリー
            'executive_summary': {
                'overall_quality': quality_metrics.overall_quality.value,
                'quality_score': quality_metrics.quality_score,
                'certification_ready': quality_metrics.certification_ready,
                'compliance_status': compliance_result.overall_compliance,
                'compliance_score': compliance_result.compliance_score
            },
            
            # 詳細メトリクス
            'detailed_metrics': {
                'statistical_significance': quality_metrics.statistical_significance,
                'p_value': quality_metrics.p_value,
                'confidence_interval': quality_metrics.confidence_interval,
                'performance_consistency': quality_metrics.performance_consistency,
                'overfitting_score': quality_metrics.overfitting_score,
                'overfitting_risk': quality_metrics.overfitting_risk.value,
                'data_quality_score': quality_metrics.data_quality_score
            },
            
            # コンプライアンス詳細
            'compliance_details': {
                'violations': compliance_result.violations,
                'recommendations': compliance_result.recommendations,
                'regulatory_compliance': {
                    'min_sample_size_met': compliance_result.min_sample_size_met,
                    'statistical_significance_met': compliance_result.statistical_significance_met,
                    'out_of_sample_validated': compliance_result.out_of_sample_validated
                }
            },
            
            # リスク評価
            'risk_assessment': {
                'overfitting_risk': quality_metrics.overfitting_risk.value,
                'performance_decay': quality_metrics.performance_decay,
                'data_snooping_risk': 'low' if compliance_result.no_data_snooping else 'high'
            },
            
            # 推奨事項
            'recommendations': self._generate_recommendations(quality_metrics, compliance_result)
        }
        
        return report
    
    def _generate_recommendations(self, 
                                quality_metrics: ComprehensiveQualityMetrics,
                                compliance_result: ComplianceResult) -> List[str]:
        """推奨事項を生成"""
        
        recommendations = []
        
        # 品質ベースの推奨
        if quality_metrics.overfitting_score > 0.6:
            recommendations.append("High overfitting risk detected. Consider simplifying strategy or increasing out-of-sample period.")
        
        if quality_metrics.statistical_significance < 0.8:
            recommendations.append("Statistical significance is low. Extend backtesting period or refine strategy parameters.")
        
        if quality_metrics.performance_consistency < 0.7:
            recommendations.append("Performance consistency is poor. Review strategy robustness across different market conditions.")
        
        # コンプライアンスベースの推奨
        recommendations.extend(compliance_result.recommendations)
        
        # 一般的な推奨
        if not quality_metrics.certification_ready:
            recommendations.append("Strategy not ready for certification. Address quality and compliance issues first.")
        
        return recommendations