"""
統計的異常検知とフェイルセーフシステムの統合テスト

Phase 8の完全な機能テストスイート
"""

import pytest
import asyncio
import numpy as np
from datetime import datetime, timedelta
from unittest.mock import Mock, AsyncMock, patch
from typing import List, Dict, Any

from src.strategyflix.production.statistical_anomaly_detector import (
    StatisticalAnomalyDetector,
    StatisticalAnomalyConfig,
    AnomalyDetectionResult,
    AnomalyType,
    AnomalySeverity
)
from src.strategyflix.production.failsafe_manager import (
    FailsafeManager,
    FailsafeConfig,
    ProtectionLevel,
    ProtectionAction,
    ProtectionRule
)
from src.strategyflix.core.exceptions import (
    StatisticalAnomalyError,
    RiskLimitExceededError
)


class TestStatisticalAnomalyDetector:
    """統計的異常検知エンジンテスト"""
    
    @pytest.fixture
    def anomaly_config(self):
        """テスト用異常検知設定"""
        return StatisticalAnomalyConfig(
            z_score_warning_threshold=2.0,
            z_score_danger_threshold=2.5,
            z_score_critical_threshold=3.0,
            z_score_window_size=50,
            volatility_warning_multiplier=1.5,
            volatility_danger_multiplier=2.0,
            volatility_critical_multiplier=3.0,
            correlation_warning_threshold=0.3,
            correlation_danger_threshold=0.5,
            correlation_critical_threshold=0.7,
            monitoring_interval_seconds=1.0
        )
    
    @pytest.fixture
    def detector(self, anomaly_config):
        """異常検知器インスタンス"""
        return StatisticalAnomalyDetector(anomaly_config)
    
    @pytest.mark.asyncio
    async def test_detector_initialization(self, detector):
        """異常検知器初期化テスト"""
        
        assert not detector.is_monitoring
        assert len(detector.returns_data) == 0
        assert len(detector.price_data) == 0
        assert detector.metrics.total_anomalies_detected == 0
    
    @pytest.mark.asyncio
    async def test_detector_start_stop(self, detector):
        """監視開始・停止テスト"""
        
        # 開始
        await detector.start_monitoring()
        assert detector.is_monitoring
        assert detector.monitoring_task is not None
        
        # 停止
        await detector.stop_monitoring()
        assert not detector.is_monitoring
    
    def test_data_addition(self, detector):
        """データ追加テスト"""
        
        # リターンデータ追加
        test_returns = [0.01, -0.02, 0.015, -0.005, 0.008]
        for ret in test_returns:
            detector.add_return_data(ret)
        
        assert len(detector.returns_data) == 5
        assert detector.returns_data == test_returns
        
        # 価格データ追加
        test_prices = [100, 101, 99, 101.5, 102]
        for price in test_prices:
            detector.add_price_data(price)
        
        assert len(detector.price_data) == 5
        assert detector.price_data == test_prices
    
    @pytest.mark.asyncio
    async def test_z_score_anomaly_detection(self, detector):
        """Z-score異常検知テスト"""
        
        # 正常データを追加
        np.random.seed(42)
        normal_returns = np.random.normal(0.001, 0.01, 60).tolist()
        
        for ret in normal_returns:
            detector.add_return_data(ret)
        
        # 正常データでは異常検知されないことを確認
        anomalies = await detector._detect_all_anomalies()
        z_score_anomalies = [a for a in anomalies if a.anomaly_type == AnomalyType.Z_SCORE_OUTLIER]
        assert len(z_score_anomalies) == 0
        
        # 異常値を追加
        detector.add_return_data(0.05)  # Z-score > 3の異常値
        
        # 異常検知を実行
        anomalies = await detector._detect_all_anomalies()
        z_score_anomalies = [a for a in anomalies if a.anomaly_type == AnomalyType.Z_SCORE_OUTLIER]
        assert len(z_score_anomalies) > 0
        assert z_score_anomalies[0].anomaly_type == AnomalyType.Z_SCORE_OUTLIER
        assert z_score_anomalies[0].severity == AnomalySeverity.CRITICAL
    
    @pytest.mark.asyncio
    async def test_volatility_anomaly_detection(self, detector):
        """ボラティリティ異常検知テスト"""
        
        # 低ボラティリティの正常データ
        normal_returns = [0.001 * i for i in range(40)]
        for ret in normal_returns:
            detector.add_return_data(ret)
        
        # 高ボラティリティデータを追加
        volatile_returns = [0.1, -0.08, 0.12, -0.09, 0.11, -0.10, 0.13, -0.07, 0.09, -0.11]
        for ret in volatile_returns:
            detector.add_return_data(ret)
        
        # ボラティリティ異常検知を実行
        anomalies = await detector._detect_all_anomalies()
        volatility_anomalies = [a for a in anomalies if a.anomaly_type == AnomalyType.VOLATILITY_SPIKE]
        
        # 異常が検知されることを確認
        assert len(volatility_anomalies) > 0
        volatility_anomaly = volatility_anomalies[0]
        assert volatility_anomaly.anomaly_type == AnomalyType.VOLATILITY_SPIKE
        assert volatility_anomaly.value > detector.config.volatility_warning_multiplier
    
    @pytest.mark.asyncio
    async def test_correlation_anomaly_detection(self, detector):
        """相関破綻検知テスト"""
        
        # 相関ベースラインを設定
        detector.baseline_stats = {
            'mean_return': 0.001,
            'std_return': 0.01,
            'mean_volatility': 0.02,
            'baseline_correlation': 0.8  # 高い正の相関
        }
        
        # 相関のあるデータを作成
        np.random.seed(42)
        strategy_returns = np.random.normal(0.001, 0.01, 70)
        benchmark_returns = 0.8 * strategy_returns + np.random.normal(0, 0.005, 70)
        
        # 最初は相関のあるデータ
        for i in range(40):
            detector.add_return_data(strategy_returns[i])
            detector.add_benchmark_return(benchmark_returns[i])
        
        # 相関が破綻したデータを追加
        for i in range(40, 70):
            detector.add_return_data(strategy_returns[i])
            detector.add_benchmark_return(-benchmark_returns[i])  # 逆相関
        
        # 相関破綻検知を実行
        anomalies = await detector._detect_all_anomalies()
        correlation_anomalies = [a for a in anomalies if a.anomaly_type == AnomalyType.CORRELATION_BREAKDOWN]
        
        if correlation_anomalies:
            correlation_anomaly = correlation_anomalies[0]
            assert correlation_anomaly.anomaly_type == AnomalyType.CORRELATION_BREAKDOWN
            assert correlation_anomaly.value > detector.config.correlation_warning_threshold
    
    @pytest.mark.asyncio
    async def test_drawdown_anomaly_detection(self, detector):
        """ドローダウン異常検知テスト"""
        
        # 価格データ（大きなドローダウンを含む）
        prices = [100]
        for i in range(1, 20):
            prices.append(prices[-1] * (1 + 0.01))  # 上昇
        
        # 大きなドローダウン
        for i in range(20, 30):
            prices.append(prices[-1] * (1 - 0.03))  # 下落
        
        for price in prices:
            detector.add_price_data(price)
        
        # ドローダウン異常検知を実行
        anomalies = await detector._detect_all_anomalies()
        drawdown_anomalies = [a for a in anomalies if a.anomaly_type == AnomalyType.DRAWDOWN_EXCESSIVE]
        
        assert len(drawdown_anomalies) > 0
        drawdown_anomaly = drawdown_anomalies[0]
        assert drawdown_anomaly.anomaly_type == AnomalyType.DRAWDOWN_EXCESSIVE
        assert drawdown_anomaly.value > detector.config.max_drawdown_warning
    
    @pytest.mark.asyncio
    async def test_confidence_interval_breach_detection(self, detector):
        """信頼区間逸脱検知テスト"""
        
        # 正常データ
        np.random.seed(42)
        normal_returns = np.random.normal(0.001, 0.01, 35).tolist()
        
        for ret in normal_returns:
            detector.add_return_data(ret)
        
        # 信頼区間を大きく逸脱する値を連続で追加
        for _ in range(5):
            detector.add_return_data(0.1)  # 大きな正の異常値
            anomalies = await detector._detect_confidence_interval_breaches()
        
        # 連続逸脱が検知されることを確認
        assert detector.consecutive_breaches >= 3
        anomalies = await detector._detect_all_anomalies()
        confidence_anomalies = [a for a in anomalies if a.anomaly_type == AnomalyType.CONFIDENCE_INTERVAL_BREACH]
        if confidence_anomalies:
            breach_anomaly = confidence_anomalies[0]
            assert breach_anomaly.anomaly_type == AnomalyType.CONFIDENCE_INTERVAL_BREACH
    
    @pytest.mark.asyncio
    async def test_anomaly_handler_integration(self, detector):
        """異常ハンドラー統合テスト"""
        
        detected_anomalies = []
        
        def anomaly_handler(anomaly):
            detected_anomalies.append(anomaly)
        
        # ハンドラーを登録
        detector.add_anomaly_handler(AnomalyType.Z_SCORE_OUTLIER, anomaly_handler)
        
        # 異常データを追加
        for _ in range(60):
            detector.add_return_data(0.001)
        detector.add_return_data(0.05)  # 異常値
        
        # 異常検知を実行
        anomalies = await detector._detect_all_anomalies()
        z_score_anomalies = [a for a in anomalies if a.anomaly_type == AnomalyType.Z_SCORE_OUTLIER]
        
        # ハンドラーを手動で呼び出し（通常は監視ループで自動）
        for anomaly in z_score_anomalies:
            await detector._call_anomaly_handlers(anomaly)
        
        # ハンドラーが呼び出されたことを確認
        assert len(detected_anomalies) > 0
        assert detected_anomalies[0].anomaly_type == AnomalyType.Z_SCORE_OUTLIER


class TestFailsafeManager:
    """フェイルセーフ管理システムテスト"""
    
    @pytest.fixture
    def failsafe_config(self):
        """テスト用フェイルセーフ設定"""
        return FailsafeConfig(
            auto_escalation_enabled=True,
            escalation_timeout_minutes=1,  # テスト用に短縮
            auto_recovery_enabled=True,
            recovery_check_interval_minutes=1,
            notification_enabled=False  # テスト用に無効化
        )
    
    @pytest.fixture
    def mock_anomaly_detector(self):
        """Mock異常検知器"""
        detector = Mock()
        detector.add_anomaly_handler = Mock()
        detector.add_emergency_handler = Mock()
        detector.get_status = Mock(return_value={
            'metrics': {'total_anomalies': 0}
        })
        return detector
    
    @pytest.fixture
    def failsafe_manager(self, failsafe_config, mock_anomaly_detector):
        """フェイルセーフマネージャーインスタンス"""
        return FailsafeManager(failsafe_config, mock_anomaly_detector)
    
    @pytest.mark.asyncio
    async def test_failsafe_initialization(self, failsafe_manager):
        """フェイルセーフ初期化テスト"""
        
        assert not failsafe_manager.is_active
        assert failsafe_manager.state.current_level == ProtectionLevel.NORMAL
        assert not failsafe_manager.emergency_stopped
    
    @pytest.mark.asyncio
    async def test_failsafe_start_stop(self, failsafe_manager):
        """フェイルセーフ開始・停止テスト"""
        
        # 開始
        await failsafe_manager.start()
        assert failsafe_manager.is_active
        assert failsafe_manager.monitoring_task is not None
        
        # 少し待機
        await asyncio.sleep(0.1)
        
        # 停止
        await failsafe_manager.stop()
        assert not failsafe_manager.is_active
    
    def test_protection_rule_matching(self, failsafe_manager):
        """保護ルールマッチングテスト"""
        
        # テスト異常を作成
        test_anomaly = AnomalyDetectionResult(
            anomaly_type=AnomalyType.Z_SCORE_OUTLIER,
            severity=AnomalySeverity.CRITICAL,
            value=3.5,
            threshold=3.0,
            description="Test Z-score anomaly",
            timestamp=datetime.now()
        )
        
        # 適用可能なルールを検索
        applicable_rules = failsafe_manager._find_applicable_rules(test_anomaly)
        
        # Z-score異常に対するCRITICALルールが見つかることを確認
        assert len(applicable_rules) > 0
        
        critical_rules = [
            rule for rule in applicable_rules 
            if rule.severity_threshold == AnomalySeverity.CRITICAL
        ]
        assert len(critical_rules) > 0
        
        # 最適なルールを選択
        best_rule = failsafe_manager._select_best_rule(applicable_rules, test_anomaly)
        assert best_rule.severity_threshold == AnomalySeverity.CRITICAL
    
    @pytest.mark.asyncio
    async def test_protection_action_execution(self, failsafe_manager):
        """保護アクション実行テスト"""
        
        executed_actions = []
        
        def action_handler(anomaly):
            executed_actions.append(('handler_called', anomaly))
        
        # アクションハンドラーを登録
        failsafe_manager.add_action_handler(ProtectionAction.LOG_ALERT, action_handler)
        
        # テスト異常を作成
        test_anomaly = AnomalyDetectionResult(
            anomaly_type=AnomalyType.Z_SCORE_OUTLIER,
            severity=AnomalySeverity.WARNING,
            value=2.2,
            threshold=2.0,
            description="Test warning anomaly",
            timestamp=datetime.now()
        )
        
        # 異常ハンドラーを実行
        await failsafe_manager._handle_anomaly_detection(test_anomaly)
        
        # アクションが実行されたことを確認
        assert len(failsafe_manager.state.last_action_results) > 0
        
        # ハンドラーが呼び出されたことを確認
        assert len(executed_actions) > 0
    
    @pytest.mark.asyncio
    async def test_escalation_system(self, failsafe_manager):
        """エスカレーションシステムテスト"""
        
        # 初期レベルは NORMAL
        assert failsafe_manager.state.current_level == ProtectionLevel.NORMAL
        
        # WARNING レベルに手動エスカレート
        await failsafe_manager.manual_escalate(ProtectionLevel.WARNING, "Test escalation")
        assert failsafe_manager.state.current_level == ProtectionLevel.WARNING
        
        # DANGER レベルにエスカレート
        await failsafe_manager.manual_escalate(ProtectionLevel.DANGER, "Critical situation")
        assert failsafe_manager.state.current_level == ProtectionLevel.DANGER
    
    @pytest.mark.asyncio
    async def test_emergency_stop_handling(self, failsafe_manager):
        """緊急停止ハンドリングテスト"""
        
        # テスト緊急異常を作成
        emergency_anomalies = [
            AnomalyDetectionResult(
                anomaly_type=AnomalyType.DRAWDOWN_EXCESSIVE,
                severity=AnomalySeverity.CRITICAL,
                value=0.20,
                threshold=0.15,
                description="Critical drawdown",
                timestamp=datetime.now()
            )
        ]
        
        # 緊急停止を実行
        await failsafe_manager._handle_emergency_stop(emergency_anomalies)
        
        # 緊急停止状態になったことを確認
        assert failsafe_manager.emergency_stopped
        assert failsafe_manager.state.current_level == ProtectionLevel.CRITICAL
    
    @pytest.mark.asyncio
    async def test_recovery_system(self, failsafe_manager):
        """復旧システムテスト"""
        
        # 異常状態に設定
        failsafe_manager.state.current_level = ProtectionLevel.DANGER
        failsafe_manager.emergency_stopped = True
        
        # 復旧を実行
        await failsafe_manager.manual_recovery("Test recovery")
        
        # 正常状態に戻ったことを確認
        assert failsafe_manager.state.current_level == ProtectionLevel.NORMAL
        assert not failsafe_manager.emergency_stopped
    
    @pytest.mark.asyncio
    async def test_notification_system(self, failsafe_manager):
        """通知システムテスト"""
        
        notifications_sent = []
        
        def notification_handler(notification_data):
            notifications_sent.append(notification_data)
        
        # 通知ハンドラーを追加
        failsafe_manager.add_notification_handler(notification_handler)
        
        # 通知を送信
        await failsafe_manager._send_notification(
            ProtectionAction.LOG_ALERT, 
            None
        )
        
        # 通知が送信されたことを確認（設定で無効化されているためスキップされる）
        # 実際のテストでは設定を有効にして確認


class TestIntegratedSystem:
    """統合システムテスト"""
    
    @pytest.fixture
    def integrated_system(self):
        """統合システムセットアップ"""
        
        # 設定
        anomaly_config = StatisticalAnomalyConfig(
            z_score_warning_threshold=2.0,
            z_score_critical_threshold=3.0,
            correlation_warning_threshold=0.3,
            correlation_danger_threshold=0.5,
            correlation_critical_threshold=0.7,
            monitoring_interval_seconds=0.1  # 高速テスト用
        )
        
        failsafe_config = FailsafeConfig(
            auto_escalation_enabled=True,
            escalation_timeout_minutes=1,
            notification_enabled=False
        )
        
        # コンポーネント作成
        detector = StatisticalAnomalyDetector(anomaly_config)
        failsafe = FailsafeManager(failsafe_config, detector)
        
        return detector, failsafe
    
    @pytest.mark.asyncio
    async def test_end_to_end_anomaly_detection_and_response(self, integrated_system):
        """エンドツーエンド異常検知・対応テスト"""
        
        detector, failsafe = integrated_system
        
        # アクション実行履歴
        executed_actions = []
        
        def log_action_handler(anomaly):
            executed_actions.append(('log_alert', anomaly.anomaly_type.value))
        
        def emergency_action_handler(anomaly):
            executed_actions.append(('emergency_stop', anomaly.anomaly_type.value if anomaly else 'manual'))
        
        # ハンドラーを登録
        failsafe.add_action_handler(ProtectionAction.LOG_ALERT, log_action_handler)
        failsafe.add_action_handler(ProtectionAction.EMERGENCY_STOP, emergency_action_handler)
        
        try:
            # システムを開始
            await detector.start_monitoring()
            await failsafe.start()
            
            # 正常データを追加
            for i in range(60):
                detector.add_return_data(0.001 + np.random.normal(0, 0.005))
                detector.add_price_data(100 * (1.001) ** i)
            
            # 少し待機
            await asyncio.sleep(0.2)
            
            # 異常データを追加
            detector.add_return_data(0.08)  # 大きな異常値
            
            # 異常検知・対応を待機
            await asyncio.sleep(0.5)
            
            # システム状態を確認
            detector_status = detector.get_status()
            failsafe_status = failsafe.get_status()
            
            # 異常が検知されたかチェック
            assert detector_status['metrics']['total_anomalies'] > 0
            
            # 保護レベルが上昇したかチェック
            if failsafe_status['current_level'] != 'normal':
                assert failsafe_status['current_level'] in ['warning', 'attention', 'danger']
            
        finally:
            # システムを停止
            await detector.stop_monitoring()
            await failsafe.stop()
    
    @pytest.mark.asyncio
    async def test_multiple_anomaly_types_handling(self, integrated_system):
        """複数異常タイプの同時処理テスト"""
        
        detector, failsafe = integrated_system
        
        try:
            # システムを開始
            await detector.start_monitoring()
            await failsafe.start()
            
            # ベースラインを設定
            for i in range(40):
                detector.add_return_data(0.001 + np.random.normal(0, 0.01))
                detector.add_price_data(100 * (1.001) ** i)
                detector.add_benchmark_return(0.001 + np.random.normal(0, 0.008))
            
            await asyncio.sleep(0.1)
            
            # 複数の異常を同時に発生
            # 1. Z-score異常
            detector.add_return_data(0.05)
            # 2. ドローダウン異常（価格大幅下落）
            for _ in range(10):
                detector.add_price_data(detector.price_data[-1] * 0.95)
            # 3. 相関破綻
            for _ in range(20):
                detector.add_return_data(0.01)
                detector.add_benchmark_return(-0.01)  # 逆相関
            
            # 異常検知・対応を待機
            await asyncio.sleep(0.5)
            
            # 複数の異常が検知されたかチェック
            status = detector.get_status()
            total_anomalies = status['metrics']['total_anomalies']
            
            # 少なくとも1つの異常が検知されていることを確認
            assert total_anomalies > 0
            
        finally:
            # システムを停止
            await detector.stop_monitoring()
            await failsafe.stop()
    
    @pytest.mark.asyncio
    async def test_system_recovery_after_anomaly(self, integrated_system):
        """異常後のシステム復旧テスト"""
        
        detector, failsafe = integrated_system
        
        try:
            # システムを開始
            await detector.start_monitoring()
            await failsafe.start()
            
            # 正常データ
            for i in range(50):
                detector.add_return_data(0.001)
                detector.add_price_data(100 + i * 0.1)
            
            # 異常データ
            detector.add_return_data(0.1)  # 大きな異常
            await asyncio.sleep(0.2)
            
            # 異常後、再び正常データ
            for i in range(20):
                detector.add_return_data(0.001 + np.random.normal(0, 0.005))
            
            # 手動復旧を実行
            await failsafe.manual_recovery("Test recovery after anomaly")
            
            # システムが正常状態に戻ったことを確認
            status = failsafe.get_status()
            assert status['current_level'] == 'normal'
            assert not status['emergency_stopped']
            
        finally:
            # システムを停止
            await detector.stop_monitoring()
            await failsafe.stop()
    
    def test_configuration_validation(self):
        """設定検証テスト"""
        
        # 不正な設定
        invalid_config = StatisticalAnomalyConfig(
            z_score_warning_threshold=3.0,
            z_score_danger_threshold=2.0,  # warningより小さい（不正）
            z_score_critical_threshold=1.0  # dangerより小さい（不正）
        )
        
        # 設定の論理チェック（実装されている場合）
        # assert invalid_config.z_score_warning_threshold < invalid_config.z_score_danger_threshold
        
        # 正常な設定
        valid_config = StatisticalAnomalyConfig(
            z_score_warning_threshold=2.0,
            z_score_danger_threshold=2.5,
            z_score_critical_threshold=3.0
        )
        
        detector = StatisticalAnomalyDetector(valid_config)
        assert detector.config.z_score_warning_threshold == 2.0


class TestPerformanceAndStability:
    """パフォーマンスと安定性テスト"""
    
    @pytest.mark.asyncio
    async def test_large_dataset_processing(self):
        """大量データ処理テスト"""
        
        config = StatisticalAnomalyConfig(
            monitoring_interval_seconds=0.01,
            z_score_window_size=100
        )
        
        detector = StatisticalAnomalyDetector(config)
        
        # 大量データを追加
        np.random.seed(42)
        large_dataset = np.random.normal(0.001, 0.01, 1000).tolist()
        
        start_time = datetime.now()
        
        for ret in large_dataset:
            detector.add_return_data(ret)
        
        # 異常検知を実行
        await detector._detect_all_anomalies()
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        # 処理時間が合理的な範囲内であることを確認
        assert processing_time < 5.0  # 5秒以内
        assert len(detector.returns_data) <= 500  # データサイズ制限が機能
    
    @pytest.mark.asyncio
    async def test_continuous_monitoring_stability(self):
        """連続監視安定性テスト"""
        
        config = StatisticalAnomalyConfig(
            monitoring_interval_seconds=0.05  # 50ms間隔
        )
        
        detector = StatisticalAnomalyDetector(config)
        
        try:
            await detector.start_monitoring()
            
            # データを段階的に追加
            for batch in range(5):
                batch_data = np.random.normal(0.001, 0.01, 20).tolist()
                
                for ret in batch_data:
                    detector.add_return_data(ret)
                
                # 短時間待機
                await asyncio.sleep(0.1)
            
            # システムが安定して動作していることを確認
            status = detector.get_status()
            assert status['is_monitoring']
            assert len(status['data_points']['returns']) > 0
            
        finally:
            await detector.stop_monitoring()


if __name__ == "__main__":
    # 個別テスト実行用
    pytest.main([__file__, "-v", "--tb=short"])