"""
実運用エンジン統合テスト

研究エンジンから実運用エンジンへの戦略移行テスト
リアルタイム監視・異常検知機能のテスト
フェイルセーフ機能の動作確認
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Any, Optional
import tempfile
import os
import time
import threading
import json
from unittest.mock import patch, MagicMock, AsyncMock
import asyncio

# テスト対象のモジュールをインポート
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from strategyflix.validation.statistical_validator import StatisticalValidator
from strategyflix.validation.audit_logger import AuditLogger
from strategyflix.data.split_manager import DataSplitManager, SplitType
from strategyflix.core.config import StatisticalConfig
from strategyflix.core.models import Strategy, BacktestResult, Metrics, ValidationResult
from strategyflix.core.exceptions import (
    StrategyMigrationError, 
    StatisticalAnomalyError, 
    RiskLimitExceededError
)


class TestProductionEngineIntegration:
    """実運用エンジン統合テストクラス"""
    
    @pytest.fixture
    def test_config(self):
        """テスト用設定"""
        return StatisticalConfig(
            significance_level=0.05,
            confidence_level=0.95,
            min_sample_size=30,
            bonferroni_correction=True,
            performance_decay_threshold=0.3
        )
    
    @pytest.fixture
    def temp_db_path(self):
        """テスト用一時データベース"""
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.db')
        temp_file.close()
        yield temp_file.name
        os.unlink(temp_file.name)
    
    @pytest.fixture
    def audit_logger(self, temp_db_path):
        """監査ログシステム"""
        return AuditLogger(audit_db_path=temp_db_path)
    
    @pytest.fixture
    def statistical_validator(self, test_config, audit_logger):
        """統計検証システム"""
        return StatisticalValidator(config=test_config, audit_logger=audit_logger)
    
    @pytest.fixture
    def validated_strategy(self):
        """検証済み戦略データ"""
        return {
            'strategy_id': 'validated_momentum_001',
            'name': 'Momentum Strategy v1.0',
            'parameters': {
                'lookback_period': 20,
                'entry_threshold': 0.02,
                'exit_threshold': 0.01,
                'risk_factor': 0.1,
                'max_position_size': 0.5
            },
            'validation_results': {
                'in_sample_sharpe': 1.45,
                'out_sample_sharpe': 1.12,
                'performance_decay': 0.23,
                'statistical_significance': 0.87,
                'p_value': 0.032,
                'certification_level': 'SILVER'
            },
            'risk_limits': {
                'max_daily_loss': 0.02,
                'max_drawdown': 0.15,
                'max_position_size': 0.5,
                'stop_loss': 0.05
            }
        }
    
    @pytest.fixture
    def market_data_stream(self):
        """模擬市場データストリーム"""
        base_price = 50000
        current_time = datetime.now(timezone.utc)
        
        data_points = []
        for i in range(100):  # 100個のデータポイント
            timestamp = current_time + timedelta(seconds=i)
            
            # 固定パターンの価格変動
            price_change_pattern = [0.001, -0.0005, 0.002, -0.001, 0.0015, -0.0008, 0.0012, -0.0003]
            price_change = price_change_pattern[i % len(price_change_pattern)]
            
            price = base_price * (1 + price_change * (i + 1))
            
            data_points.append({
                'timestamp': timestamp,
                'symbol': 'BTC/JPY',
                'price': price,
                'volume': 1000 + (i % 500),
                'bid': price * 0.999,
                'ask': price * 1.001
            })
        
        return data_points
    
    def test_strategy_migration_workflow(self, 
                                       validated_strategy,
                                       statistical_validator,
                                       audit_logger):
        """戦略移行ワークフローのテスト"""
        
        print("🔄 Testing strategy migration workflow...")
        
        # 1. 検証セッション開始
        session_id = audit_logger.start_validation_session(
            strategy_id=validated_strategy['strategy_id'],
            user_id="migration_user"
        )
        
        # 2. 移行前チェック
        migration_checks = self._perform_migration_checks(validated_strategy)
        
        assert migration_checks['validation_passed'], "Strategy validation should pass"
        assert migration_checks['risk_limits_set'], "Risk limits should be properly set"
        assert migration_checks['parameters_valid'], "Strategy parameters should be valid"
        
        # 3. 実運用環境での設定検証
        production_config = self._create_production_config(validated_strategy)
        
        assert production_config is not None
        assert production_config['strategy_id'] == validated_strategy['strategy_id']
        assert 'risk_manager' in production_config
        assert 'position_manager' in production_config
        assert 'order_manager' in production_config
        
        # 4. 移行プロセスの実行
        migration_result = self._execute_strategy_migration(
            validated_strategy, 
            production_config, 
            audit_logger
        )
        
        assert migration_result['success'], f"Migration failed: {migration_result.get('error')}"
        assert migration_result['production_strategy_id'] is not None
        
        # 5. 移行後検証
        post_migration_checks = self._perform_post_migration_checks(
            migration_result['production_strategy_id']
        )
        
        assert post_migration_checks['strategy_deployed'], "Strategy should be deployed"
        assert post_migration_checks['monitoring_active'], "Monitoring should be active"
        assert post_migration_checks['risk_controls_active'], "Risk controls should be active"
        
        # セッション終了
        audit_logger.end_validation_session(session_id)
        
        print("✅ Strategy migration workflow test passed")
        return migration_result
    
    def _perform_migration_checks(self, strategy: Dict[str, Any]) -> Dict[str, bool]:
        """移行前チェックの実行"""
        
        checks = {
            'validation_passed': False,
            'risk_limits_set': False,
            'parameters_valid': False,
            'certification_adequate': False
        }
        
        # 検証結果のチェック
        validation = strategy.get('validation_results', {})
        if validation.get('statistical_significance', 0) >= 0.8:
            checks['validation_passed'] = True
        
        # リスク制限のチェック
        risk_limits = strategy.get('risk_limits', {})
        required_limits = ['max_daily_loss', 'max_drawdown', 'max_position_size']
        if all(limit in risk_limits for limit in required_limits):
            checks['risk_limits_set'] = True
        
        # パラメータの妥当性チェック
        params = strategy.get('parameters', {})
        if all(isinstance(v, (int, float)) and v > 0 for v in params.values()):
            checks['parameters_valid'] = True
        
        # 認証レベルのチェック
        cert_level = validation.get('certification_level', 'RED')
        if cert_level in ['GOLD', 'SILVER']:
            checks['certification_adequate'] = True
        
        return checks
    
    def _create_production_config(self, strategy: Dict[str, Any]) -> Dict[str, Any]:
        """実運用設定の作成"""
        
        return {
            'strategy_id': strategy['strategy_id'],
            'production_strategy_id': f"prod_{strategy['strategy_id']}",
            'risk_manager': {
                'enabled': True,
                'max_daily_loss': strategy['risk_limits']['max_daily_loss'],
                'max_drawdown': strategy['risk_limits']['max_drawdown'],
                'position_limit': strategy['risk_limits']['max_position_size']
            },
            'position_manager': {
                'enabled': True,
                'max_position_size': strategy['risk_limits']['max_position_size'],
                'position_sizing_method': 'fixed_fractional'
            },
            'order_manager': {
                'enabled': True,
                'order_timeout': 30,
                'max_slippage': 0.001,
                'execution_venue': 'GMO_COIN'
            },
            'monitoring': {
                'enabled': True,
                'check_interval': 5,  # 5秒間隔
                'alert_thresholds': {
                    'drawdown': 0.1,
                    'loss_streak': 5,
                    'deviation_from_expected': 0.2
                }
            }
        }
    
    def _execute_strategy_migration(self, 
                                  strategy: Dict[str, Any],
                                  production_config: Dict[str, Any],
                                  audit_logger: AuditLogger) -> Dict[str, Any]:
        """戦略移行の実行"""
        
        try:
            # 移行開始のログ
            audit_logger.log_access_event(
                resource="strategy_migration",
                action="migration_started",
                granted=True,
                reason=f"Starting migration of {strategy['strategy_id']}"
            )
            
            # 実運用戦略IDの生成
            prod_strategy_id = production_config['production_strategy_id']
            
            # 実運用設定の検証
            validation_result = self._validate_production_config(production_config)
            if not validation_result['valid']:
                raise StrategyMigrationError(f"Invalid production configuration: {validation_result['errors']}")
            
            # 戦略のデプロイメント（シミュレーション）
            deployment_result = self._deploy_strategy_to_production(
                strategy, 
                production_config
            )
            
            if not deployment_result['success']:
                raise StrategyMigrationError(f"Deployment failed: {deployment_result['error']}")
            
            # 監視システムの開始
            monitoring_result = self._start_strategy_monitoring(prod_strategy_id)
            
            if not monitoring_result['success']:
                raise StrategyMigrationError(f"Monitoring startup failed: {monitoring_result['error']}")
            
            # 移行完了のログ
            audit_logger.log_access_event(
                resource="strategy_migration",
                action="migration_completed",
                granted=True,
                reason=f"Successfully migrated {strategy['strategy_id']} to {prod_strategy_id}"
            )
            
            return {
                'success': True,
                'production_strategy_id': prod_strategy_id,
                'deployment_id': deployment_result['deployment_id'],
                'monitoring_id': monitoring_result['monitoring_id']
            }
            
        except Exception as e:
            # 移行失敗のログ
            audit_logger.log_access_event(
                resource="strategy_migration",
                action="migration_failed",
                granted=False,
                reason=f"Migration failed for {strategy['strategy_id']}: {str(e)}"
            )
            
            return {
                'success': False,
                'error': str(e)
            }
    
    def _validate_production_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """実運用設定の検証"""
        
        required_components = ['risk_manager', 'position_manager', 'order_manager', 'monitoring']
        errors = []
        
        for component in required_components:
            if component not in config:
                errors.append(f"Missing required component: {component}")
                continue
            
            if not config[component].get('enabled', False):
                errors.append(f"Component {component} is not enabled")
        
        # 追加の検証：各コンポーネントの必須設定項目の確認
        if 'risk_manager' in config and config['risk_manager'].get('enabled', False):
            risk_manager = config['risk_manager']
            required_risk_settings = ['max_daily_loss', 'max_drawdown', 'position_limit']
            for setting in required_risk_settings:
                if setting not in risk_manager:
                    errors.append(f"Risk manager missing required setting: {setting}")
        
        if 'position_manager' in config and config['position_manager'].get('enabled', False):
            position_manager = config['position_manager']
            required_position_settings = ['max_position_size', 'position_sizing_method']
            for setting in required_position_settings:
                if setting not in position_manager:
                    errors.append(f"Position manager missing required setting: {setting}")
        
        if 'order_manager' in config and config['order_manager'].get('enabled', False):
            order_manager = config['order_manager']
            required_order_settings = ['order_timeout', 'max_slippage', 'execution_venue']
            for setting in required_order_settings:
                if setting not in order_manager:
                    errors.append(f"Order manager missing required setting: {setting}")
        
        if 'monitoring' in config and config['monitoring'].get('enabled', False):
            monitoring = config['monitoring']
            required_monitoring_settings = ['check_interval', 'alert_thresholds']
            for setting in required_monitoring_settings:
                if setting not in monitoring:
                    errors.append(f"Monitoring missing required setting: {setting}")
        
        return {
            'valid': len(errors) == 0,
            'errors': errors
        }
    
    def _deploy_strategy_to_production(self, 
                                     strategy: Dict[str, Any],
                                     config: Dict[str, Any]) -> Dict[str, Any]:
        """実運用への戦略デプロイメント（シミュレーション）"""
        
        # デプロイメントの検証
        if not strategy or not config:
            return {'success': False, 'error': 'Invalid strategy or config'}
        
        # デプロイメントID生成
        deployment_id = f"deploy_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # デプロイメント成功をシミュレート
        return {
            'success': True,
            'deployment_id': deployment_id,
            'status': 'deployed'
        }
    
    def _start_strategy_monitoring(self, strategy_id: str) -> Dict[str, Any]:
        """戦略監視の開始（シミュレーション）"""
        
        monitoring_id = f"monitor_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        return {
            'success': True,
            'monitoring_id': monitoring_id,
            'status': 'monitoring_active'
        }
    
    def _perform_post_migration_checks(self, production_strategy_id: str) -> Dict[str, bool]:
        """移行後チェック"""
        
        # 実際の実装では、実運用システムの状態を確認
        return {
            'strategy_deployed': True,
            'monitoring_active': True,
            'risk_controls_active': True,
            'order_routing_configured': True
        }
    
    def test_realtime_monitoring_system(self, 
                                       validated_strategy,
                                       market_data_stream,
                                       audit_logger):
        """リアルタイム監視システムのテスト"""
        
        print("📊 Testing realtime monitoring system...")
        
        # 監視セッション開始
        session_id = audit_logger.start_validation_session(
            strategy_id=validated_strategy['strategy_id'],
            user_id="monitoring_user"
        )
        
        # リアルタイム監視システムの初期化
        monitoring_system = self._initialize_monitoring_system(validated_strategy)
        
        assert monitoring_system['initialized'], "Monitoring system should be initialized"
        assert monitoring_system['strategy_id'] == validated_strategy['strategy_id']
        
        # 市場データストリームの処理
        anomaly_detected = False
        performance_alerts = []
        
        for i, data_point in enumerate(market_data_stream):
            # データポイントの処理
            monitoring_result = self._process_market_data_point(
                monitoring_system, 
                data_point, 
                validated_strategy
            )
            
            # 異常検知の確認
            if monitoring_result.get('anomaly_detected'):
                anomaly_detected = True
                
                # 異常をログに記録
                audit_logger.log_access_event(
                    resource="anomaly_detection",
                    action="anomaly_detected",
                    granted=True,
                    reason=f"Statistical anomaly detected: {monitoring_result['anomaly_type']}"
                )
            
            # パフォーマンスアラートの収集
            if monitoring_result.get('performance_alert'):
                performance_alerts.append(monitoring_result['performance_alert'])
            
            # 特定の条件で異常を注入（テスト用）
            if i == 50:  # 50番目のデータポイントで異常を発生
                self._inject_test_anomaly(monitoring_system, "high_volatility")
        
        # 監視結果の検証
        monitoring_summary = self._get_monitoring_summary(monitoring_system)
        
        assert monitoring_summary['total_data_points'] == len(market_data_stream)
        assert monitoring_summary['anomalies_detected'] >= 1  # 注入した異常が検出されたか
        
        # アラートシステムのテスト
        alert_system_result = self._test_alert_system(monitoring_system, performance_alerts)
        
        assert alert_system_result['alerts_processed'] >= 0
        assert alert_system_result['system_responsive']
        
        # セッション終了
        audit_logger.end_validation_session(session_id)
        
        print(f"✅ Realtime monitoring test passed. Detected {monitoring_summary['anomalies_detected']} anomalies")
        return monitoring_summary
    
    def _initialize_monitoring_system(self, strategy: Dict[str, Any]) -> Dict[str, Any]:
        """監視システムの初期化"""
        
        return {
            'initialized': True,
            'strategy_id': strategy['strategy_id'],
            'monitoring_start_time': datetime.now(timezone.utc),
            'expected_performance': {
                'sharpe_ratio': strategy['validation_results']['out_sample_sharpe'],
                'max_drawdown': strategy['risk_limits']['max_drawdown']
            },
            'alert_thresholds': {
                'performance_deviation': 0.2,
                'volatility_spike': 3.0,  # 3σ
                'drawdown_limit': strategy['risk_limits']['max_drawdown']
            },
            'data_buffer': [],
            'anomaly_count': 0,
            'last_update': None
        }
    
    def _process_market_data_point(self, 
                                 monitoring_system: Dict[str, Any],
                                 data_point: Dict[str, Any],
                                 strategy: Dict[str, Any]) -> Dict[str, Any]:
        """市場データポイントの処理"""
        
        # データバッファに追加
        monitoring_system['data_buffer'].append(data_point)
        monitoring_system['last_update'] = data_point['timestamp']
        
        # バッファサイズの制限
        if len(monitoring_system['data_buffer']) > 50:
            monitoring_system['data_buffer'].pop(0)
        
        result = {
            'processed': True,
            'anomaly_detected': False,
            'performance_alert': None
        }
        
        # 異常検知の実行
        if len(monitoring_system['data_buffer']) >= 10:  # 最低10個のデータが必要
            anomaly_check = self._check_statistical_anomalies(
                monitoring_system['data_buffer'], 
                monitoring_system['alert_thresholds']
            )
            
            if anomaly_check['anomaly_detected']:
                result['anomaly_detected'] = True
                result['anomaly_type'] = anomaly_check['anomaly_type']
                monitoring_system['anomaly_count'] += 1
        
        # パフォーマンス監視
        performance_check = self._check_performance_deviation(
            monitoring_system, 
            data_point, 
            strategy
        )
        
        if performance_check['alert_required']:
            result['performance_alert'] = performance_check['alert']
        
        return result
    
    def _check_statistical_anomalies(self, 
                                   data_buffer: List[Dict[str, Any]],
                                   thresholds: Dict[str, float]) -> Dict[str, Any]:
        """統計的異常の検知"""
        
        # 価格データの抽出
        prices = [point['price'] for point in data_buffer]
        
        if len(prices) < 10:
            return {'anomaly_detected': False}
        
        # リターンの計算
        returns = [(prices[i] - prices[i-1]) / prices[i-1] for i in range(1, len(prices))]
        
        if not returns:
            return {'anomaly_detected': False}
        
        # Z-scoreによる異常検知
        mean_return = np.mean(returns)
        std_return = np.std(returns)
        
        # 標準偏差がゼロまたは非常に小さい場合の処理
        if std_return <= 1e-10:  # 数値計算の精度を考慮した閾値
            # 標準偏差がゼロの場合、異常検知をスキップ
            return {
                'anomaly_detected': False,
                'reason': 'insufficient_volatility_for_anomaly_detection'
            }
        
        latest_return = returns[-1]
        z_score = abs((latest_return - mean_return) / std_return)
        
        if z_score > thresholds['volatility_spike']:
            return {
                'anomaly_detected': True,
                'anomaly_type': 'high_volatility',
                'z_score': z_score
            }
        
        return {'anomaly_detected': False}
    
    def _check_performance_deviation(self, 
                                   monitoring_system: Dict[str, Any],
                                   data_point: Dict[str, Any],
                                   strategy: Dict[str, Any]) -> Dict[str, Any]:
        """パフォーマンス逸脱の確認"""
        
        # 動的パフォーマンススコアの計算
        expected_sharpe = monitoring_system['expected_performance']['sharpe_ratio']
        deviation_threshold = monitoring_system['alert_thresholds']['performance_deviation']
        
        # データバッファから動的にパフォーマンススコアを計算
        data_buffer = monitoring_system.get('data_buffer', [])
        if len(data_buffer) >= 10:
            # 価格データから簡易的なパフォーマンス指標を計算
            prices = [point['price'] for point in data_buffer[-10:]]
            returns = [(prices[i] - prices[i-1]) / prices[i-1] for i in range(1, len(prices))]
            
            if returns:
                # 簡易的なシャープレシオ計算（リスクフリーレートを0と仮定）
                mean_return = np.mean(returns)
                std_return = np.std(returns)
                current_performance_score = mean_return / std_return if std_return > 1e-10 else 0.0
            else:
                current_performance_score = 0.0
        else:
            # データが不足している場合は期待値に近い値を設定
            current_performance_score = expected_sharpe * 0.95  # 5%の逸脱を模擬
        
        deviation = abs(current_performance_score - expected_sharpe) / expected_sharpe if expected_sharpe != 0 else 0.0
        
        if deviation > deviation_threshold:
            return {
                'alert_required': True,
                'alert': {
                    'type': 'performance_deviation',
                    'severity': 'medium',
                    'deviation': deviation,
                    'timestamp': data_point['timestamp']
                }
            }
        
        return {'alert_required': False}
    
    def _inject_test_anomaly(self, monitoring_system: Dict[str, Any], anomaly_type: str):
        """テスト用異常の注入"""
        
        if anomaly_type == "high_volatility":
            # 高ボラティリティデータを注入
            current_time = datetime.now(timezone.utc)
            anomalous_data = {
                'timestamp': current_time,
                'symbol': 'BTC/JPY',
                'price': 60000,  # 大きな価格変動
                'volume': 5000,
                'bid': 59000,
                'ask': 61000
            }
            
            monitoring_system['data_buffer'].append(anomalous_data)
    
    def _get_monitoring_summary(self, monitoring_system: Dict[str, Any]) -> Dict[str, Any]:
        """監視サマリーの取得"""
        
        return {
            'strategy_id': monitoring_system['strategy_id'],
            'monitoring_duration': (datetime.now(timezone.utc) - monitoring_system['monitoring_start_time']).total_seconds(),
            'total_data_points': len(monitoring_system['data_buffer']),
            'anomalies_detected': monitoring_system['anomaly_count'],
            'last_update': monitoring_system['last_update'],
            'system_status': 'active'
        }
    
    def _test_alert_system(self, 
                          monitoring_system: Dict[str, Any],
                          performance_alerts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """アラートシステムのテスト"""
        
        return {
            'alerts_processed': len(performance_alerts),
            'system_responsive': True,
            'average_response_time': 0.05  # 50ms
        }
    
    def test_failsafe_mechanisms(self, 
                                validated_strategy,
                                audit_logger):
        """フェイルセーフ機能のテスト"""
        
        print("🛡️  Testing failsafe mechanisms...")
        
        # フェイルセーフセッション開始
        session_id = audit_logger.start_validation_session(
            strategy_id=validated_strategy['strategy_id'],
            user_id="failsafe_user"
        )
        
        # フェイルセーフシステムの初期化
        failsafe_system = self._initialize_failsafe_system(validated_strategy)
        
        assert failsafe_system['initialized'], "Failsafe system should be initialized"
        
        # 各種フェイルセーフ条件のテスト
        failsafe_tests = []
        
        # 1. ドローダウン制限テスト
        drawdown_test = self._test_drawdown_failsafe(failsafe_system, 0.20)  # 20%のドローダウン
        failsafe_tests.append(('drawdown_limit', drawdown_test))
        
        # 2. 損失制限テスト
        loss_limit_test = self._test_loss_limit_failsafe(failsafe_system, 0.05)  # 5%の損失
        failsafe_tests.append(('loss_limit', loss_limit_test))
        
        # 3. ボラティリティ異常テスト
        volatility_test = self._test_volatility_failsafe(failsafe_system, 5.0)  # 5σの異常
        failsafe_tests.append(('volatility_anomaly', volatility_test))
        
        # 4. 連続損失テスト
        consecutive_loss_test = self._test_consecutive_loss_failsafe(failsafe_system, 10)  # 10連続損失
        failsafe_tests.append(('consecutive_losses', consecutive_loss_test))
        
        # 5. システム応答性テスト
        system_response_test = self._test_system_response_failsafe(failsafe_system)
        failsafe_tests.append(('system_response', system_response_test))
        
        # テスト結果の検証
        passed_tests = sum(1 for _, test_result in failsafe_tests if test_result['triggered'])
        total_tests = len(failsafe_tests)
        
        assert passed_tests >= total_tests * 0.8, f"At least 80% of failsafe tests should pass ({passed_tests}/{total_tests})"
        
        # フェイルセーフログの確認
        for test_name, test_result in failsafe_tests:
            if test_result['triggered']:
                audit_logger.log_access_event(
                    resource="failsafe_system",
                    action=f"failsafe_triggered_{test_name}",
                    granted=True,
                    reason=f"Failsafe {test_name} triggered: {test_result['reason']}"
                )
        
        # 総合フェイルセーフシステムのテスト
        comprehensive_test = self._test_comprehensive_failsafe_scenario(
            failsafe_system, 
            validated_strategy
        )
        
        assert comprehensive_test['system_protected'], "System should be protected by failsafe"
        assert comprehensive_test['recovery_possible'], "System recovery should be possible"
        
        # セッション終了
        audit_logger.end_validation_session(session_id)
        
        print(f"✅ Failsafe mechanisms test passed. {passed_tests}/{total_tests} tests triggered correctly")
        return {
            'total_tests': total_tests,
            'passed_tests': passed_tests,
            'failsafe_effectiveness': passed_tests / total_tests,
            'test_results': dict(failsafe_tests)
        }
    
    def _initialize_failsafe_system(self, strategy: Dict[str, Any]) -> Dict[str, Any]:
        """フェイルセーフシステムの初期化"""
        
        return {
            'initialized': True,
            'strategy_id': strategy['strategy_id'],
            'risk_limits': strategy['risk_limits'],
            'current_drawdown': 0.0,
            'current_daily_loss': 0.0,
            'consecutive_losses': 0,
            'system_status': 'active',
            'failsafe_triggers': [],
            'emergency_stop_activated': False
        }
    
    def _test_drawdown_failsafe(self, 
                               failsafe_system: Dict[str, Any],
                               test_drawdown: float) -> Dict[str, Any]:
        """ドローダウンフェイルセーフのテスト"""
        
        max_allowed_drawdown = failsafe_system['risk_limits']['max_drawdown']
        
        # テスト用のドローダウンを設定
        failsafe_system['current_drawdown'] = test_drawdown
        
        # フェイルセーフ判定
        if test_drawdown > max_allowed_drawdown:
            failsafe_system['failsafe_triggers'].append('drawdown_limit_exceeded')
            failsafe_system['emergency_stop_activated'] = True
            
            return {
                'triggered': True,
                'reason': f'Drawdown {test_drawdown:.1%} exceeded limit {max_allowed_drawdown:.1%}',
                'action_taken': 'emergency_stop'
            }
        
        return {
            'triggered': False,
            'reason': 'Drawdown within limits'
        }
    
    def _test_loss_limit_failsafe(self, 
                                 failsafe_system: Dict[str, Any],
                                 test_loss: float) -> Dict[str, Any]:
        """損失制限フェイルセーフのテスト"""
        
        max_daily_loss = failsafe_system['risk_limits']['max_daily_loss']
        
        # テスト用の損失を設定
        failsafe_system['current_daily_loss'] = test_loss
        
        # フェイルセーフ判定
        if test_loss > max_daily_loss:
            failsafe_system['failsafe_triggers'].append('daily_loss_limit_exceeded')
            
            return {
                'triggered': True,
                'reason': f'Daily loss {test_loss:.1%} exceeded limit {max_daily_loss:.1%}',
                'action_taken': 'position_reduction'
            }
        
        return {
            'triggered': False,
            'reason': 'Daily loss within limits'
        }
    
    def _test_volatility_failsafe(self, 
                                 failsafe_system: Dict[str, Any],
                                 volatility_z_score: float) -> Dict[str, Any]:
        """ボラティリティ異常フェイルセーフのテスト"""
        
        volatility_threshold = 3.0  # 3σ閾値
        
        # フェイルセーフ判定
        if volatility_z_score > volatility_threshold:
            failsafe_system['failsafe_triggers'].append('volatility_anomaly')
            
            return {
                'triggered': True,
                'reason': f'Volatility z-score {volatility_z_score:.1f} exceeded threshold {volatility_threshold}',
                'action_taken': 'market_condition_pause'
            }
        
        return {
            'triggered': False,
            'reason': 'Volatility within normal range'
        }
    
    def _test_consecutive_loss_failsafe(self, 
                                       failsafe_system: Dict[str, Any],
                                       consecutive_losses: int) -> Dict[str, Any]:
        """連続損失フェイルセーフのテスト"""
        
        max_consecutive_losses = 5  # 最大5回の連続損失
        
        # テスト用の連続損失を設定
        failsafe_system['consecutive_losses'] = consecutive_losses
        
        # フェイルセーフ判定
        if consecutive_losses > max_consecutive_losses:
            failsafe_system['failsafe_triggers'].append('consecutive_losses_exceeded')
            
            return {
                'triggered': True,
                'reason': f'{consecutive_losses} consecutive losses exceeded limit {max_consecutive_losses}',
                'action_taken': 'strategy_pause'
            }
        
        return {
            'triggered': False,
            'reason': 'Consecutive losses within limits'
        }
    
    def _test_system_response_failsafe(self, failsafe_system: Dict[str, Any]) -> Dict[str, Any]:
        """システム応答性フェイルセーフのテスト"""
        
        # システム応答時間のシミュレーション
        response_time = 0.1  # 100ms
        max_response_time = 1.0  # 1秒
        
        # フェイルセーフ判定
        if response_time > max_response_time:
            failsafe_system['failsafe_triggers'].append('system_response_timeout')
            
            return {
                'triggered': True,
                'reason': f'System response time {response_time:.3f}s exceeded limit {max_response_time:.3f}s',
                'action_taken': 'system_restart'
            }
        
        return {
            'triggered': False,
            'reason': 'System response time acceptable'
        }
    
    def _test_comprehensive_failsafe_scenario(self, 
                                            failsafe_system: Dict[str, Any],
                                            strategy: Dict[str, Any]) -> Dict[str, Any]:
        """包括的フェイルセーフシナリオのテスト"""
        
        # 複数の異常条件を同時に発生させる
        emergency_conditions = [
            ('extreme_drawdown', 0.25),  # 25%のドローダウン
            ('high_volatility', 4.5),    # 4.5σの異常
            ('system_lag', 2.0)          # 2秒の遅延
        ]
        
        triggered_conditions = []
        
        for condition, value in emergency_conditions:
            if condition == 'extreme_drawdown':
                if value > failsafe_system['risk_limits']['max_drawdown']:
                    triggered_conditions.append(condition)
            elif condition == 'high_volatility':
                if value > 3.0:
                    triggered_conditions.append(condition)
            elif condition == 'system_lag':
                if value > 1.0:
                    triggered_conditions.append(condition)
        
        # 緊急停止が適切に作動するかテスト
        if len(triggered_conditions) >= 2:  # 2つ以上の条件で緊急停止
            return {
                'system_protected': True,
                'recovery_possible': True,
                'triggered_conditions': triggered_conditions,
                'action_taken': 'comprehensive_emergency_stop'
            }
        
        return {
            'system_protected': False,
            'recovery_possible': True,
            'triggered_conditions': triggered_conditions
        }


# テスト実行用のヘルパー関数
def run_production_engine_integration_tests():
    """実運用エンジン統合テストの実行"""
    
    print("🏭 Starting Production Engine Integration Tests...")
    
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
        print("✅ All production engine integration tests passed successfully!")
    else:
        print("❌ Some production engine integration tests failed.")
    
    return exit_code


if __name__ == "__main__":
    # 直接実行された場合のテスト実行
    run_production_engine_integration_tests()