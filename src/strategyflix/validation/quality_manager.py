from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import numpy as np
from scipy import stats
import math
import logging
from dataclasses import dataclass
from datetime import datetime

from ..core.config import StatisticalConfig
from ..core.exceptions import InsufficientSampleSizeError

logger = logging.getLogger(__name__)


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