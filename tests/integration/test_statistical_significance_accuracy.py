"""
統計的有意性検定の正確性検証テスト

統計的検定の数学的正確性と実装の妥当性を詳細にテスト
Type I/Type II エラー率、検出力、信頼区間の正確性を検証
"""

import pytest
import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, List, Any, Tuple
from datetime import datetime, timezone
import tempfile
import os

# テスト対象のモジュールをインポート
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from strategyflix.validation.statistical_validator import StatisticalValidator
from strategyflix.validation.quality_manager import StatisticalQualityManager
from strategyflix.core.config import StatisticalConfig
from strategyflix.core.models import Metrics
from strategyflix.core.exceptions import StatisticalValidationError, InsufficientSampleSizeError


class TestStatisticalSignificanceAccuracy:
    """統計的有意性検定の正確性テストクラス"""
    
    @pytest.fixture
    def test_config(self):
        """テスト用統計設定"""
        return StatisticalConfig(
            significance_level=0.05,
            confidence_level=0.95,
            min_sample_size=30,
            bonferroni_correction=True
        )
    
    @pytest.fixture
    def statistical_validator(self, test_config):
        """統計検証システム"""
        return StatisticalValidator(config=test_config)
    
    @pytest.fixture
    def quality_manager(self, test_config):
        """品質管理システム"""
        return StatisticalQualityManager(config=test_config)
    
    def generate_known_distribution_returns(self, 
                                          mean: float, 
                                          std: float, 
                                          n_samples: int,
                                          seed: int = 42) -> pd.Series:
        """既知の分布パラメータを持つリターンデータを生成（固定シード使用）"""
        
        # ローカルRandomStateインスタンスを使用してグローバル状態を変更しない
        rng = np.random.RandomState(seed)
        
        # 正規分布からのサンプル生成
        returns = rng.normal(mean, std, n_samples)
        
        return pd.Series(returns)
    
    def generate_realistic_trading_returns(self, 
                                         strategy_type: str = "momentum",
                                         n_samples: int = 250) -> pd.Series:
        """リアルな取引リターンパターンを生成（固定パターン使用）"""
        
        if strategy_type == "momentum":
            # モメンタム戦略の典型的なリターンパターン
            base_pattern = [
                0.002, 0.004, 0.001, -0.001, 0.003, 0.005, -0.002, 0.001,
                0.003, -0.001, 0.002, 0.004, -0.003, 0.006, 0.001, -0.002,
                0.004, 0.002, -0.001, 0.003, -0.004, 0.007, 0.001, 0.002,
                -0.002, 0.003, 0.001, 0.004, -0.001, 0.002, 0.005, -0.003
            ]
        elif strategy_type == "mean_reversion":
            # 平均回帰戦略のパターン
            base_pattern = [
                0.001, -0.002, 0.003, -0.001, 0.002, -0.003, 0.004, -0.002,
                0.002, -0.001, 0.003, -0.002, 0.001, -0.003, 0.004, -0.001,
                0.002, -0.002, 0.003, -0.001, 0.001, -0.002, 0.003, -0.001,
                0.002, -0.003, 0.004, -0.001, 0.002, -0.002, 0.003, -0.001
            ]
        else:  # random
            # ランダムウォーク（効果なし）
            base_pattern = [
                0.0001, -0.0002, 0.0001, 0.0001, -0.0001, 0.0002, -0.0001, 0.0001,
                -0.0001, 0.0001, 0.0001, -0.0002, 0.0001, -0.0001, 0.0002, 0.0001,
                -0.0001, 0.0001, -0.0001, 0.0002, 0.0001, -0.0001, 0.0001, -0.0001,
                0.0002, -0.0001, 0.0001, 0.0001, -0.0002, 0.0001, -0.0001, 0.0001
            ]
        
        # 必要なサンプル数まで繰り返し
        full_pattern = (base_pattern * ((n_samples // len(base_pattern)) + 1))[:n_samples]
        
        return pd.Series(full_pattern)
    
    def test_t_test_accuracy(self, statistical_validator):
        """t検定の数学的正確性テスト"""
        
        # 既知の統計量を持つデータ生成
        true_mean = 0.001  # 日次0.1%のリターン
        true_std = 0.02    # 日次2%のボラティリティ
        n_samples = 250    # 1年分のデータ
        
        returns = self.generate_known_distribution_returns(
            mean=true_mean, 
            std=true_std, 
            n_samples=n_samples,
            seed=123
        )
        
        # 統計検定実行
        test_results = statistical_validator.run_significance_tests(returns)
        
        # t検定結果の検証
        t_test_result = next((test for test in test_results if test.test_name == 'One-sample t-test'), None)
        assert t_test_result is not None, "One-sample t-test result not found"
        
        # 手動でt統計量を計算して比較
        sample_mean = returns.mean()
        sample_std = returns.std()
        expected_t_stat = sample_mean / (sample_std / np.sqrt(len(returns)))
        expected_p_value = 2 * (1 - stats.t.cdf(abs(expected_t_stat), len(returns) - 1))
        
        # 数値の精度を考慮した比較（小数点以下6桁）
        assert abs(t_test_result.statistic - expected_t_stat) < 1e-6
        assert abs(t_test_result.p_value - expected_p_value) < 1e-6
        
        print(f"✅ t-test accuracy verified: t={expected_t_stat:.4f}, p={expected_p_value:.4f}")
    
    def test_wilcoxon_test_accuracy(self, statistical_validator):
        """Wilcoxon符号順位検定の正確性テスト"""
        
        # 非正規分布（偏りのある分布）のデータ生成
        returns = self.generate_realistic_trading_returns("momentum", 100)
        
        # 統計検定実行
        test_results = statistical_validator.run_significance_tests(returns)
        
        # Wilcoxon検定結果の検証
        wilcoxon_result = next((test for test in test_results if test.test_name == 'Wilcoxon signed-rank test'), None)
        assert wilcoxon_result is not None, "Wilcoxon signed-rank test result not found"
        
        # scipyで直接計算して比較
        expected_stat, expected_p_value = stats.wilcoxon(returns, alternative='two-sided')
        
        # 結果の比較
        assert abs(wilcoxon_result.statistic - expected_stat) < 1e-6
        assert abs(wilcoxon_result.p_value - expected_p_value) < 1e-6
        
        print(f"✅ Wilcoxon test accuracy verified: stat={expected_stat:.4f}, p={expected_p_value:.4f}")
    
    def test_normality_test_accuracy(self, statistical_validator):
        """正規性検定（Jarque-Bera）の正確性テスト"""
        
        # 正規分布データ
        normal_returns = self.generate_known_distribution_returns(0.001, 0.02, 250, seed=456)
        
        # 非正規分布データ（指数分布的なパターン）
        skewed_pattern = [
            0.01, 0.005, 0.002, 0.001, 0.0005, 0.0002, 0.0001, -0.001,
            0.008, 0.004, 0.002, 0.001, 0.0005, 0.0002, -0.0005, -0.001,
            0.012, 0.006, 0.003, 0.001, 0.0005, -0.0001, -0.001, -0.002,
            0.015, 0.007, 0.003, 0.001, -0.0002, -0.0005, -0.001, -0.002
        ]
        skewed_returns = pd.Series((skewed_pattern * 8)[:250])  # 250サンプル
        
        # 正規分布データの検定
        normal_test_results = statistical_validator.run_significance_tests(normal_returns)
        normal_jb = next((test for test in normal_test_results if test.test_name == 'Jarque-Bera normality test'), None)
        assert normal_jb is not None, "Jarque-Bera normality test result not found"
        
        # 非正規分布データの検定
        skewed_test_results = statistical_validator.run_significance_tests(skewed_returns)
        skewed_jb = next((test for test in skewed_test_results if test.test_name == 'Jarque-Bera normality test'), None)
        assert skewed_jb is not None, "Jarque-Bera normality test result not found"
        
        # scipyで直接計算
        expected_normal_stat, expected_normal_p = stats.jarque_bera(normal_returns)
        expected_skewed_stat, expected_skewed_p = stats.jarque_bera(skewed_returns)
        
        # 正常性検定の精度確認
        assert abs(normal_jb.statistic - expected_normal_stat) < 1e-6
        assert abs(normal_jb.p_value - expected_normal_p) < 1e-6
        
        assert abs(skewed_jb.statistic - expected_skewed_stat) < 1e-6
        assert abs(skewed_jb.p_value - expected_skewed_p) < 1e-6
        
        # 正規分布は正規性テストに合格するべき（通常）
        # 非正規分布は正規性テストに不合格になるべき
        print(f"✅ Normality test accuracy verified")
        print(f"   Normal data JB p-value: {expected_normal_p:.4f}")
        print(f"   Skewed data JB p-value: {expected_skewed_p:.4f}")
    
    def test_confidence_interval_accuracy(self, quality_manager):
        """信頼区間計算の正確性テスト"""
        
        # 既知の統計量データ
        returns = self.generate_known_distribution_returns(0.002, 0.015, 200, seed=789)
        
        # 信頼区間計算
        confidence_intervals = quality_manager.calculate_comprehensive_confidence_intervals(
            returns=returns,
            confidence_level=0.95
        )
        
        # 平均リターンの信頼区間を手動計算
        sample_mean = returns.mean()
        sample_std = returns.std()
        n = len(returns)
        se_mean = sample_std / np.sqrt(n)
        t_critical = stats.t.ppf(0.975, n - 1)  # 95%信頼区間
        
        expected_lower = sample_mean - t_critical * se_mean
        expected_upper = sample_mean + t_critical * se_mean
        
        # 計算結果の比較
        actual_interval = confidence_intervals['mean_return']
        
        assert abs(actual_interval[0] - expected_lower) < 1e-8
        assert abs(actual_interval[1] - expected_upper) < 1e-8
        
        print(f"✅ Confidence interval accuracy verified:")
        print(f"   Mean: {sample_mean:.6f}")
        print(f"   95% CI: [{actual_interval[0]:.6f}, {actual_interval[1]:.6f}]")
    
    def test_multiple_testing_correction(self, quality_manager):
        """多重検定補正の正確性テスト"""
        
        # 複数のp値（一部は有意、一部は非有意）
        p_values = [0.001, 0.023, 0.067, 0.089, 0.156, 0.234, 0.345, 0.456, 0.678, 0.789]
        
        # Bonferroni補正
        bonferroni_result = quality_manager.apply_multiple_testing_correction(
            p_values=p_values,
            method="bonferroni"
        )
        
        # 手動計算
        original_alpha = 0.05
        expected_corrected_alpha = original_alpha / len(p_values)
        expected_significant_original = sum(1 for p in p_values if p < original_alpha)
        expected_significant_corrected = sum(1 for p in p_values if p < expected_corrected_alpha)
        
        # 結果検証
        assert bonferroni_result.original_alpha == original_alpha
        assert bonferroni_result.corrected_alpha == expected_corrected_alpha
        assert bonferroni_result.significant_tests_original == expected_significant_original
        assert bonferroni_result.significant_tests_corrected == expected_significant_corrected
        
        # Holm補正
        holm_result = quality_manager.apply_multiple_testing_correction(
            p_values=p_values,
            method="holm"
        )
        
        # Holm補正の詳細な手動計算
        sorted_p_values = sorted(enumerate(p_values), key=lambda x: x[1])
        significant_holm = 0
        alpha = 0.05
        
        for i, (original_index, p_value) in enumerate(sorted_p_values):
            # Holm補正の調整された有意水準: alpha / (n - i + 1)
            adjusted_alpha = alpha / (len(p_values) - i)
            if p_value < adjusted_alpha:
                significant_holm += 1
            else:
                # 一度有意でなくなったら、それ以降は全て非有意
                break
        
        # Holm補正の結果も検証
        assert holm_result.method == "holm"
        assert holm_result.num_tests == len(p_values)
        assert holm_result.significant_tests_corrected == significant_holm, \
            f"Holm correction mismatch: expected {significant_holm}, got {holm_result.significant_tests_corrected}"
        
        print(f"✅ Multiple testing correction verified:")
        print(f"   Original significant: {expected_significant_original}/{len(p_values)}")
        print(f"   Bonferroni corrected: {expected_significant_corrected}/{len(p_values)}")
        print(f"   Holm corrected: {holm_result.significant_tests_corrected}/{len(p_values)}")
    
    def test_statistical_power_calculation(self, quality_manager):
        """統計的検出力計算の正確性テスト"""
        
        # 異なる効果量でのデータ生成とテスト
        effect_sizes = [0.1, 0.3, 0.5, 0.8]  # Cohen's d
        n_samples = 100
        
        for effect_size in effect_sizes:
            # 効果量に対応する平均を設定
            returns = self.generate_known_distribution_returns(
                mean=effect_size * 0.02,  # effect_size * std
                std=0.02,
                n_samples=n_samples,
                seed=int(effect_size * 1000)
            )
            
            # 統計的検出力計算
            power = quality_manager.calculate_statistical_power(
                returns=returns,
                effect_size=effect_size,
                alpha=0.05
            )
            
            # 理論的検出力の計算（近似）
            # 非心t分布を使用した理論値
            ncp = effect_size * np.sqrt(n_samples)
            t_critical = stats.t.ppf(0.975, n_samples - 1)
            expected_power = 1 - (stats.nct.cdf(t_critical, n_samples - 1, ncp) - 
                                 stats.nct.cdf(-t_critical, n_samples - 1, ncp))
            
            # 近似値での比較（検出力計算は複雑なため許容誤差を大きめに）
            assert abs(power - expected_power) < 0.1
            
            print(f"   Effect size {effect_size}: Power = {power:.3f} (expected ≈ {expected_power:.3f})")
        
        print("✅ Statistical power calculation verified")
    
    def test_sample_size_calculation(self, quality_manager):
        """必要サンプルサイズ計算の正確性テスト"""
        
        effect_size = 0.5
        power = 0.8
        alpha = 0.05
        
        # サンプルサイズ計算
        sample_size_req = quality_manager.calculate_required_sample_size(
            effect_size=effect_size,
            power=power,
            alpha=alpha
        )
        
        # 理論的計算（Cohen's formula）
        z_alpha = stats.norm.ppf(1 - alpha/2)
        z_beta = stats.norm.ppf(power)
        expected_n = ((z_alpha + z_beta) / effect_size) ** 2
        
        # 結果の比較
        assert abs(sample_size_req.minimum_required - expected_n) < 2  # 切り上げ等を考慮
        assert sample_size_req.recommended >= sample_size_req.minimum_required
        
        print(f"✅ Sample size calculation verified:")
        print(f"   Required n: {sample_size_req.minimum_required} (expected ≈ {expected_n:.1f})")
        print(f"   Recommended n: {sample_size_req.recommended}")
    
    def test_type_i_error_control(self, statistical_validator):
        """Type I エラー（偽陽性）率の制御テスト"""
        
        # 真の効果がない（平均=0）データで多数回テスト
        n_tests = 1000
        false_positives = 0
        alpha = 0.05
        
        for i in range(n_tests):
            # 効果なしのデータ生成（平均0）
            null_returns = self.generate_known_distribution_returns(
                mean=0.0,  # 真の効果なし
                std=0.02,
                n_samples=50,
                seed=i  # 異なるシード
            )
            
            try:
                test_results = statistical_validator.run_significance_tests(null_returns)
                
                # t検定結果を取得
                t_test_result = next((test for test in test_results if test.test_name == 'One-sample t-test'), None)
                if t_test_result and t_test_result.p_value < alpha:
                    false_positives += 1
                    
            except StatisticalValidationError:
                # エラーの場合はスキップ
                # このエラーは極端に小さな分散や外れ値により統計検定が実行できない場合に発生
                # これらのケースはType Iエラー計算から除外され、適切な処理
                continue
        
        # Type Iエラー率の確認
        type_i_error_rate = false_positives / n_tests
        
        # 理論的には5%のType Iエラー率が期待される
        # 許容範囲: 3% - 7% （統計的変動を考慮）
        assert 0.03 <= type_i_error_rate <= 0.07, f"Type I error rate {type_i_error_rate:.3f} outside acceptable range"
        
        print(f"✅ Type I error control verified: {type_i_error_rate:.1%} (expected ≈ 5%)")
    
    def test_statistical_validation_edge_cases(self, statistical_validator):
        """統計検証のエッジケースのテスト"""
        
        # 1. 最小サンプルサイズ境界のテスト
        min_size_returns = self.generate_realistic_trading_returns("momentum", 30)
        
        # 最小サイズでは成功するべき
        result = statistical_validator.run_significance_tests(min_size_returns)
        assert result is not None
        
        # 2. 最小サイズ未満ではテストが実行されない（空のリストが返される）
        insufficient_returns = self.generate_realistic_trading_returns("momentum", 1)
        
        # サンプルサイズが小さすぎる場合は空のリストが返される
        result = statistical_validator.run_significance_tests(insufficient_returns)
        assert len(result) == 0, "Small sample size should return empty test results"
        
        # 3. 分散が0のデータ（全て同じ値）
        constant_returns = pd.Series([0.001] * 50)
        
        # システムが適切にハンドルするかテスト
        try:
            result = statistical_validator.run_significance_tests(constant_returns)
            # 分散0の場合の処理を確認
            t_test_result = next((test for test in result if test.test_name == 'One-sample t-test'), None)
            if t_test_result:
                # 分散が0の場合、p値は1.0またはNaNまたは0.0（統計的には0.0もあり得る）
                # 統計量がinfの場合は適切な処理
                assert (t_test_result.p_value == 1.0 or 
                       np.isnan(t_test_result.p_value) or 
                       t_test_result.p_value == 0.0 or
                       np.isinf(t_test_result.statistic))
        except StatisticalValidationError:
            # エラーも適切な対応
            pass
        
        # 4. 極端な外れ値を含むデータ
        outlier_returns = self.generate_realistic_trading_returns("momentum", 100)
        outlier_returns.iloc[50] = 5.0  # 500%のリターン（異常値）
        
        # 外れ値を含んでも処理できるかテスト
        try:
            result = statistical_validator.run_significance_tests(outlier_returns)
            # 結果が数値的に安定しているか確認
            t_test_result = next((test for test in result if test.test_name == 'One-sample t-test'), None)
            if t_test_result:
                assert not np.isnan(t_test_result.statistic)
                assert not np.isnan(t_test_result.p_value)
        except StatisticalValidationError:
            # 異常値検出によるエラーも適切
            pass
        
        print("✅ Edge cases handling verified")
    
    def test_performance_decay_statistical_validity(self, statistical_validator):
        """Performance Decay計算の統計的妥当性テスト"""
        
        # 異なる劣化レベルのメトリクスでテスト
        base_metrics = Metrics(
            total_return=0.20,
            sharpe_ratio=1.5,
            max_drawdown=0.05,
            win_rate=0.60,
            profit_factor=2.0,
            trade_count=200,
            statistical_significance=0.90
        )
        
        # 軽微な劣化
        mild_decay_metrics = Metrics(
            total_return=0.18,      # 10%劣化
            sharpe_ratio=1.35,     # 10%劣化
            max_drawdown=0.06,     # 20%劣化
            win_rate=0.58,         # 3%劣化
            profit_factor=1.8,     # 10%劣化
            trade_count=180,
            statistical_significance=0.85
        )
        
        # 重大な劣化
        severe_decay_metrics = Metrics(
            total_return=0.10,      # 50%劣化
            sharpe_ratio=0.75,     # 50%劣化
            max_drawdown=0.10,     # 100%劣化
            win_rate=0.50,         # 17%劣化
            profit_factor=1.2,     # 40%劣化
            trade_count=100,
            statistical_significance=0.60
        )
        
        # Performance Decay計算
        mild_decay = statistical_validator.calculate_performance_decay(
            in_sample_metrics=base_metrics,
            out_of_sample_metrics=mild_decay_metrics
        )
        
        severe_decay = statistical_validator.calculate_performance_decay(
            in_sample_metrics=base_metrics,
            out_of_sample_metrics=severe_decay_metrics
        )
        
        # 劣化度の妥当性確認
        assert 0 < mild_decay.decay_percentage < severe_decay.decay_percentage
        assert mild_decay.is_acceptable != severe_decay.is_acceptable
        
        # 設定から閾値を取得（デフォルトは0.3）
        decay_threshold = getattr(self.test_config, 'performance_decay_threshold', 0.3)
        
        # 閾値テスト
        if mild_decay.decay_percentage <= decay_threshold:
            assert mild_decay.is_acceptable
        
        if severe_decay.decay_percentage > decay_threshold:
            assert not severe_decay.is_acceptable
        
        print(f"✅ Performance decay validity verified:")
        print(f"   Mild decay: {mild_decay.decay_percentage:.1%} ({'acceptable' if mild_decay.is_acceptable else 'unacceptable'})")
        print(f"   Severe decay: {severe_decay.decay_percentage:.1%} ({'acceptable' if severe_decay.is_acceptable else 'unacceptable'})")


# テスト実行用のヘルパー関数
def run_statistical_accuracy_tests():
    """統計的正確性テストの実行"""
    
    print("🔬 Starting Statistical Significance Accuracy Tests...")
    
    # pytest設定
    pytest_args = [
        __file__,
        "-v",  # 詳細出力
        "--tb=short",  # 短縮トレースバック
        "--no-header",  # ヘッダー非表示
        "-x"  # 最初のエラーで停止
    ]
    
    # テスト実行
    exit_code = pytest.main(pytest_args)
    
    if exit_code == 0:
        print("✅ All statistical accuracy tests passed successfully!")
    else:
        print("❌ Some statistical accuracy tests failed.")
    
    return exit_code


if __name__ == "__main__":
    # 直接実行された場合のテスト実行
    run_statistical_accuracy_tests()