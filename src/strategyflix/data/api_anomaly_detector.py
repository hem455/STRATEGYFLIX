"""
API異常検知・緊急停止システム

WebSocket APIの異常を検知し、自動的にシステムを保護する機能を提供
"""

import asyncio
import time
import logging
import statistics
import threading
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from collections import deque

from ..core.exceptions import MonitoringError, TradingExecutionError
from ..core.error_handling import (
    with_error_handling,
    ErrorSeverity,
    ErrorCollector
)

logger = logging.getLogger(__name__)


class AnomalyLevel(Enum):
    """異常レベル"""
    NORMAL = "normal"
    WARNING = "warning"
    CRITICAL = "critical"
    EMERGENCY = "emergency"


class ProtectionAction(Enum):
    """保護アクション"""
    LOG_ONLY = "log_only"
    THROTTLE = "throttle"
    PAUSE_TRADING = "pause_trading"
    EMERGENCY_STOP = "emergency_stop"


@dataclass
class AnomalyMetrics:
    """異常メトリクス"""
    timestamp: datetime
    metric_type: str
    value: float
    threshold: float
    severity: AnomalyLevel
    description: str
    additional_data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class APIHealthMetrics:
    """API健全性メトリクス"""
    # レスポンス時間統計
    avg_response_time: float = 0.0
    max_response_time: float = 0.0
    response_time_95th: float = 0.0
    
    # エラー率統計
    error_rate: float = 0.0
    total_requests: int = 0
    failed_requests: int = 0
    
    # 接続統計
    connection_drops: int = 0
    reconnection_count: int = 0
    
    # メッセージ統計
    message_lag: float = 0.0
    message_loss_rate: float = 0.0
    
    # 取引統計
    order_success_rate: float = 0.0
    order_execution_time: float = 0.0
    
    # 最終更新時刻
    last_updated: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class AnomalyDetectionConfig:
    """異常検知設定"""
    # レスポンス時間閾値
    response_time_warning: float = 1.0  # 1秒
    response_time_critical: float = 3.0  # 3秒
    response_time_emergency: float = 10.0  # 10秒
    
    # エラー率閾値
    error_rate_warning: float = 0.05  # 5%
    error_rate_critical: float = 0.15  # 15%
    error_rate_emergency: float = 0.30  # 30%
    
    # 接続品質閾値
    connection_drop_threshold: int = 3  # 5分間に3回以上
    message_lag_threshold: float = 5.0  # 5秒
    
    # 取引閾値
    order_failure_rate_threshold: float = 0.20  # 20%
    order_failure_rate_critical: float = 0.50  # 50%
    order_timeout_threshold: float = 30.0  # 30秒
    
    # 監視期間
    monitoring_window_minutes: int = 5
    metrics_history_limit: int = 1000
    
    # アクション設定
    auto_emergency_stop: bool = True
    auto_pause_on_critical: bool = True
    throttle_on_warning: bool = True


class APIAnomalyDetector:
    """
    API異常検知エンジン
    
    WebSocket APIの各種メトリクスを監視し、異常を検知して
    適切な保護アクションを実行する
    """
    
    def __init__(self, config: AnomalyDetectionConfig):
        self.config = config
        self.is_monitoring = False
        
        # メトリクス履歴
        self.response_times: deque = deque(maxlen=self.config.metrics_history_limit)
        self.error_events: deque = deque(maxlen=self.config.metrics_history_limit)
        self.connection_events: deque = deque(maxlen=self.config.metrics_history_limit)
        self.order_events: deque = deque(maxlen=self.config.metrics_history_limit)
        
        # 異常履歴
        self.anomaly_history: List[AnomalyMetrics] = []
        
        # 現在の健全性メトリクス
        self.current_health = APIHealthMetrics()
        
        # アクションハンドラー
        self.action_handlers: Dict[ProtectionAction, List[Callable]] = {
            action: [] for action in ProtectionAction
        }
        
        # 状態管理
        self.current_level = AnomalyLevel.NORMAL
        self.is_trading_paused = False
        self.is_emergency_stopped = False
        
        # スレッドセーフティ
        self._lock = threading.Lock()
        
        # 監視タスク
        self.monitoring_task: Optional[asyncio.Task] = None
        
        logger.info("APIAnomalyDetector initialized")
    
    def _get_current_timestamp(self) -> datetime:
        """現在のUTCタイムスタンプを取得"""
        return datetime.now(timezone.utc)
    
    @with_error_handling(error_code="ANOMALY_DETECTOR_START_ERROR", severity=ErrorSeverity.HIGH)
    async def start_monitoring(self) -> None:
        """異常監視を開始"""
        
        if self.is_monitoring:
            logger.warning("Anomaly detector is already monitoring")
            return
        
        self.is_monitoring = True
        logger.info("Starting API anomaly monitoring")
        
        # 監視タスクを開始
        self.monitoring_task = asyncio.create_task(self._monitoring_loop())
    
    async def stop_monitoring(self) -> None:
        """異常監視を停止"""
        
        self.is_monitoring = False
        
        if self.monitoring_task and not self.monitoring_task.done():
            self.monitoring_task.cancel()
            try:
                await self.monitoring_task
            except asyncio.CancelledError:
                pass
        
        logger.info("API anomaly monitoring stopped")
    
    def record_response_time(self, response_time: float) -> None:
        """レスポンス時間を記録"""
        
        with self._lock:
            self.response_times.append({
                'timestamp': self._get_current_timestamp(),
                'value': response_time
            })
    
    def record_error(self, error_type: str, details: Dict[str, Any] = None) -> None:
        """エラーを記録"""
        
        with self._lock:
            self.error_events.append({
                'timestamp': self._get_current_timestamp(),
                'type': error_type,
                'details': details or {}
            })
    
    def record_connection_event(self, event_type: str, details: Dict[str, Any] = None) -> None:
        """接続イベントを記録"""
        
        with self._lock:
            self.connection_events.append({
                'timestamp': self._get_current_timestamp(),
                'type': event_type,
                'details': details or {}
            })
    
    def record_order_event(
        self, 
        success: bool, 
        execution_time: float, 
        details: Dict[str, Any] = None
    ) -> None:
        """注文イベントを記録"""
        
        with self._lock:
            self.order_events.append({
                'timestamp': self._get_current_timestamp(),
                'success': success,
                'execution_time': execution_time,
                'details': details or {}
            })
    
    async def _monitoring_loop(self) -> None:
        """監視メインループ"""
        
        while self.is_monitoring:
            try:
                # メトリクス更新
                await self._update_health_metrics()
                
                # 異常検知
                anomalies = await self._detect_anomalies()
                
                # 異常処理
                if anomalies:
                    await self._handle_anomalies(anomalies)
                
                # 一定間隔で監視
                await asyncio.sleep(10)  # 10秒間隔
                
            except Exception as e:
                logger.error(f"Error in monitoring loop: {e}")
                await asyncio.sleep(30)  # エラー時は30秒待機
    
    async def _update_health_metrics(self) -> None:
        """健全性メトリクスを更新"""
        
        current_time = self._get_current_timestamp()
        window_start = current_time - timedelta(minutes=self.config.monitoring_window_minutes)
        
        with self._lock:
            # レスポンス時間統計
            recent_response_times = [
                event['value'] for event in self.response_times
                if event['timestamp'] >= window_start
            ]
            
            if recent_response_times:
                self.current_health.avg_response_time = statistics.mean(recent_response_times)
                self.current_health.max_response_time = max(recent_response_times)
                
                # 95パーセンタイル計算
                sorted_times = sorted(recent_response_times)
                p95_index = int(len(sorted_times) * 0.95)
                self.current_health.response_time_95th = sorted_times[p95_index] if sorted_times else 0
            
            # エラー率統計
            recent_errors = [
                event for event in self.error_events
                if event['timestamp'] >= window_start
            ]
            
            total_requests = len(self.response_times) + len(recent_errors)
            if total_requests > 0:
                self.current_health.failed_requests = len(recent_errors)
                self.current_health.total_requests = total_requests
                self.current_health.error_rate = len(recent_errors) / total_requests
            
            # 接続統計
            recent_connections = [
                event for event in self.connection_events
                if event['timestamp'] >= window_start
            ]
            
            connection_drops = sum(
                1 for event in recent_connections
                if event['type'] == 'connection_lost'
            )
            self.current_health.connection_drops = connection_drops
            
            reconnections = sum(
                1 for event in recent_connections
                if event['type'] == 'reconnection'
            )
            self.current_health.reconnection_count = reconnections
            
            # 注文統計
            recent_orders = [
                event for event in self.order_events
                if event['timestamp'] >= window_start
            ]
            
            if recent_orders:
                successful_orders = sum(1 for event in recent_orders if event['success'])
                self.current_health.order_success_rate = successful_orders / len(recent_orders)
                
                execution_times = [event['execution_time'] for event in recent_orders]
                self.current_health.order_execution_time = statistics.mean(execution_times)
            
            self.current_health.last_updated = current_time
    
    async def _detect_anomalies(self) -> List[AnomalyMetrics]:
        """異常を検知"""
        
        anomalies = []
        
        # レスポンス時間異常
        response_anomaly = self._check_response_time_anomaly()
        if response_anomaly:
            anomalies.append(response_anomaly)
        
        # エラー率異常
        error_anomaly = self._check_error_rate_anomaly()
        if error_anomaly:
            anomalies.append(error_anomaly)
        
        # 接続品質異常
        connection_anomaly = self._check_connection_anomaly()
        if connection_anomaly:
            anomalies.append(connection_anomaly)
        
        # 注文実行異常
        order_anomaly = self._check_order_anomaly()
        if order_anomaly:
            anomalies.append(order_anomaly)
        
        return anomalies
    
    def _check_response_time_anomaly(self) -> Optional[AnomalyMetrics]:
        """レスポンス時間異常をチェック"""
        
        avg_time = self.current_health.avg_response_time
        max_time = self.current_health.max_response_time
        
        # 緊急レベル
        if max_time >= self.config.response_time_emergency:
            return AnomalyMetrics(
                timestamp=self._get_current_timestamp(),
                metric_type="response_time",
                value=max_time,
                threshold=self.config.response_time_emergency,
                severity=AnomalyLevel.EMERGENCY,
                description=f"Extremely slow API response: {max_time:.2f}s (max threshold: {self.config.response_time_emergency}s)",
                additional_data={'avg_time': avg_time}
            )
        
        # クリティカルレベル
        if avg_time >= self.config.response_time_critical:
            return AnomalyMetrics(
                timestamp=self._get_current_timestamp(),
                metric_type="response_time",
                value=avg_time,
                threshold=self.config.response_time_critical,
                severity=AnomalyLevel.CRITICAL,
                description=f"High average API response time: {avg_time:.2f}s (threshold: {self.config.response_time_critical}s)"
            )
        
        # 警告レベル
        if avg_time >= self.config.response_time_warning:
            return AnomalyMetrics(
                timestamp=self._get_current_timestamp(),
                metric_type="response_time",
                value=avg_time,
                threshold=self.config.response_time_warning,
                severity=AnomalyLevel.WARNING,
                description=f"Elevated API response time: {avg_time:.2f}s (threshold: {self.config.response_time_warning}s)"
            )
        
        return None
    
    def _check_error_rate_anomaly(self) -> Optional[AnomalyMetrics]:
        """エラー率異常をチェック"""
        
        error_rate = self.current_health.error_rate
        
        # 緊急レベル
        if error_rate >= self.config.error_rate_emergency:
            return AnomalyMetrics(
                timestamp=self._get_current_timestamp(),
                metric_type="error_rate",
                value=error_rate,
                threshold=self.config.error_rate_emergency,
                severity=AnomalyLevel.EMERGENCY,
                description=f"Critical API error rate: {error_rate:.1%} (threshold: {self.config.error_rate_emergency:.1%})",
                additional_data={
                    'failed_requests': self.current_health.failed_requests,
                    'total_requests': self.current_health.total_requests
                }
            )
        
        # クリティカルレベル
        if error_rate >= self.config.error_rate_critical:
            return AnomalyMetrics(
                timestamp=self._get_current_timestamp(),
                metric_type="error_rate",
                value=error_rate,
                threshold=self.config.error_rate_critical,
                severity=AnomalyLevel.CRITICAL,
                description=f"High API error rate: {error_rate:.1%} (threshold: {self.config.error_rate_critical:.1%})"
            )
        
        # 警告レベル
        if error_rate >= self.config.error_rate_warning:
            return AnomalyMetrics(
                timestamp=self._get_current_timestamp(),
                metric_type="error_rate",
                value=error_rate,
                threshold=self.config.error_rate_warning,
                severity=AnomalyLevel.WARNING,
                description=f"Elevated API error rate: {error_rate:.1%} (threshold: {self.config.error_rate_warning:.1%})"
            )
        
        return None
    
    def _check_connection_anomaly(self) -> Optional[AnomalyMetrics]:
        """接続異常をチェック"""
        
        connection_drops = self.current_health.connection_drops
        
        if connection_drops >= self.config.connection_drop_threshold:
            severity = AnomalyLevel.CRITICAL if connection_drops >= 5 else AnomalyLevel.WARNING
            
            return AnomalyMetrics(
                timestamp=self._get_current_timestamp(),
                metric_type="connection_stability",
                value=connection_drops,
                threshold=self.config.connection_drop_threshold,
                severity=severity,
                description=f"Frequent connection drops: {connection_drops} in {self.config.monitoring_window_minutes} minutes",
                additional_data={'reconnection_count': self.current_health.reconnection_count}
            )
        
        return None
    
    def _check_order_anomaly(self) -> Optional[AnomalyMetrics]:
        """注文実行異常をチェック"""
        
        success_rate = self.current_health.order_success_rate
        execution_time = self.current_health.order_execution_time
        
        # 注文成功率異常
        failure_rate = 1 - success_rate
        if failure_rate >= self.config.order_failure_rate_threshold:
            severity = AnomalyLevel.CRITICAL if failure_rate >= self.config.order_failure_rate_critical else AnomalyLevel.WARNING
            
            return AnomalyMetrics(
                timestamp=self._get_current_timestamp(),
                metric_type="order_failure_rate",
                value=failure_rate,
                threshold=self.config.order_failure_rate_threshold,
                severity=severity,
                description=f"High order failure rate: {failure_rate:.1%} (threshold: {self.config.order_failure_rate_threshold:.1%})"
            )
        
        # 注文実行時間異常
        if execution_time >= self.config.order_timeout_threshold:
            return AnomalyMetrics(
                timestamp=self._get_current_timestamp(),
                metric_type="order_execution_time",
                value=execution_time,
                threshold=self.config.order_timeout_threshold,
                severity=AnomalyLevel.WARNING,
                description=f"Slow order execution: {execution_time:.2f}s (threshold: {self.config.order_timeout_threshold}s)"
            )
        
        return None
    
    async def _handle_anomalies(self, anomalies: List[AnomalyMetrics]) -> None:
        """異常を処理"""
        
        # 最も深刻な異常レベルを特定
        max_severity = max(anomaly.severity for anomaly in anomalies)
        
        # 異常履歴に追加
        self.anomaly_history.extend(anomalies)
        
        # 異常レベルを更新
        self.current_level = max_severity
        
        # 各異常をログ出力
        for anomaly in anomalies:
            logger.warning(f"API Anomaly detected: {anomaly.description}")
        
        # 保護アクションを実行
        await self._execute_protection_actions(max_severity, anomalies)
    
    async def _execute_protection_actions(
        self, 
        severity: AnomalyLevel, 
        anomalies: List[AnomalyMetrics]
    ) -> None:
        """保護アクションを実行"""
        
        actions = []
        
        # 深刻度に応じたアクションを決定
        if severity == AnomalyLevel.EMERGENCY:
            if self.config.auto_emergency_stop:
                actions.append(ProtectionAction.EMERGENCY_STOP)
            else:
                actions.append(ProtectionAction.PAUSE_TRADING)
        
        elif severity == AnomalyLevel.CRITICAL:
            if self.config.auto_pause_on_critical:
                actions.append(ProtectionAction.PAUSE_TRADING)
            else:
                actions.append(ProtectionAction.THROTTLE)
        
        elif severity == AnomalyLevel.WARNING:
            if self.config.throttle_on_warning:
                actions.append(ProtectionAction.THROTTLE)
            else:
                actions.append(ProtectionAction.LOG_ONLY)
        
        # アクションを実行
        for action in actions:
            await self._execute_action(action, anomalies)
    
    async def _execute_action(
        self, 
        action: ProtectionAction, 
        anomalies: List[AnomalyMetrics]
    ) -> None:
        """個別のアクションを実行"""
        
        logger.warning(f"Executing protection action: {action.value}")
        
        if action == ProtectionAction.EMERGENCY_STOP:
            self.is_emergency_stopped = True
            logger.critical("EMERGENCY STOP ACTIVATED due to API anomalies")
        
        elif action == ProtectionAction.PAUSE_TRADING:
            self.is_trading_paused = True
            logger.error("Trading paused due to API anomalies")
        
        elif action == ProtectionAction.THROTTLE:
            logger.warning("API throttling activated due to anomalies")
        
        # 登録されたハンドラーを呼び出し
        handlers = self.action_handlers.get(action, [])
        for handler in handlers:
            try:
                if asyncio.iscoroutinefunction(handler):
                    await handler(action, anomalies)
                else:
                    handler(action, anomalies)
            except Exception as e:
                logger.error(f"Error executing action handler: {e}")
    
    def add_action_handler(
        self, 
        action: ProtectionAction, 
        handler: Callable
    ) -> None:
        """アクションハンドラーを追加"""
        
        self.action_handlers[action].append(handler)
        logger.info(f"Added action handler for {action.value}")
    
    def remove_action_handler(
        self, 
        action: ProtectionAction, 
        handler: Callable
    ) -> None:
        """アクションハンドラーを削除"""
        
        try:
            self.action_handlers[action].remove(handler)
            logger.info(f"Removed action handler for {action.value}")
        except ValueError:
            logger.warning(f"Handler not found for {action.value}")
    
    def get_current_health(self) -> APIHealthMetrics:
        """現在の健全性メトリクスを取得"""
        return self.current_health
    
    def get_anomaly_summary(self, hours: int = 24) -> Dict[str, Any]:
        """異常サマリーを取得"""
        
        cutoff_time = self._get_current_timestamp() - timedelta(hours=hours)
        recent_anomalies = [
            anomaly for anomaly in self.anomaly_history
            if anomaly.timestamp >= cutoff_time
        ]
        
        # 異常レベル別集計
        level_counts = {}
        for level in AnomalyLevel:
            level_counts[level.value] = sum(
                1 for anomaly in recent_anomalies
                if anomaly.severity == level
            )
        
        # メトリクス別集計
        metric_counts = {}
        for anomaly in recent_anomalies:
            metric_type = anomaly.metric_type
            metric_counts[metric_type] = metric_counts.get(metric_type, 0) + 1
        
        return {
            'period_hours': hours,
            'total_anomalies': len(recent_anomalies),
            'by_severity': level_counts,
            'by_metric_type': metric_counts,
            'current_level': self.current_level.value,
            'is_trading_paused': self.is_trading_paused,
            'is_emergency_stopped': self.is_emergency_stopped,
            'current_health': {
                'avg_response_time': self.current_health.avg_response_time,
                'error_rate': self.current_health.error_rate,
                'order_success_rate': self.current_health.order_success_rate,
                'connection_drops': self.current_health.connection_drops
            }
        }
    
    def reset_protection_state(self) -> None:
        """保護状態をリセット"""
        
        with self._lock:
            self.is_trading_paused = False
            self.is_emergency_stopped = False
            self.current_level = AnomalyLevel.NORMAL
        
        logger.info("Protection state reset to normal")
    
    def force_emergency_stop(self, reason: str) -> None:
        """強制的に緊急停止を実行"""
        
        self.is_emergency_stopped = True
        self.current_level = AnomalyLevel.EMERGENCY
        
        logger.critical(f"FORCED EMERGENCY STOP: {reason}")
        
        # 緊急停止ハンドラーを実行
        emergency_anomaly = AnomalyMetrics(
            timestamp=self._get_current_timestamp(),
            metric_type="manual_override",
            value=1.0,
            threshold=0.0,
            severity=AnomalyLevel.EMERGENCY,
            description=f"Manual emergency stop: {reason}"
        )
        
        # 同期・非同期ハンドラーを分離して実行
        handlers = self.action_handlers.get(ProtectionAction.EMERGENCY_STOP, [])
        sync_handlers = []
        async_handlers = []
        
        for handler in handlers:
            if asyncio.iscoroutinefunction(handler):
                async_handlers.append(handler)
            else:
                sync_handlers.append(handler)
        
        # 同期ハンドラーを直接実行
        for handler in sync_handlers:
            try:
                handler(ProtectionAction.EMERGENCY_STOP, [emergency_anomaly])
            except Exception as e:
                logger.error(f"Error executing sync emergency handler: {e}")
        
        # 非同期ハンドラーを実行
        if async_handlers:
            async def execute_async_handlers():
                for handler in async_handlers:
                    try:
                        await handler(ProtectionAction.EMERGENCY_STOP, [emergency_anomaly])
                    except Exception as e:
                        logger.error(f"Error executing async emergency handler: {e}")
            
            # イベントループが実行中かチェック
            try:
                loop = asyncio.get_running_loop()
                # ループが実行中の場合はタスクとしてスケジュール
                asyncio.create_task(execute_async_handlers())
            except RuntimeError:
                # ループが実行されていない場合は新しく作成して実行
                try:
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    loop.run_until_complete(execute_async_handlers())
                except Exception as e:
                    logger.warning(f"Could not execute async emergency handlers: {e}")
                finally:
                    try:
                        loop.close()
                    except:
                        pass