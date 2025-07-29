"""
段階的フェイルセーフ管理システム

統計的異常検知結果に基づいて段階的な保護アクションを実行し、
システムの安全性を確保する
"""

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Callable, Any, Union
from dataclasses import dataclass, field
from enum import Enum
import json

from .statistical_anomaly_detector import (
    AnomalyDetectionResult, 
    AnomalySeverity, 
    AnomalyType,
    StatisticalAnomalyDetector
)
from ..core.exceptions import (
    StatisticalAnomalyError,
    RiskLimitExceededError,
    TradingExecutionError
)
from ..core.error_handling import with_error_handling, ErrorSeverity
from ..core.models import StatisticalAlert

logger = logging.getLogger(__name__)


class ProtectionLevel(Enum):
    """保護レベル"""
    NORMAL = "normal"           # 正常状態
    WARNING = "warning"         # 警告レベル - ログ記録とアラート送信
    ATTENTION = "attention"     # 注意レベル - 一時停止と管理者通知
    DANGER = "danger"           # 危険レベル - 緊急停止と全取引停止
    CRITICAL = "critical"       # 致命的レベル - システム全体停止


class ProtectionAction(Enum):
    """保護アクション"""
    LOG_ALERT = "log_alert"
    SEND_NOTIFICATION = "send_notification"
    REDUCE_POSITION_SIZE = "reduce_position_size"
    PAUSE_NEW_ORDERS = "pause_new_orders"
    CLOSE_POSITIONS = "close_positions"
    EMERGENCY_STOP = "emergency_stop"
    SYSTEM_SHUTDOWN = "system_shutdown"


@dataclass
class ProtectionRule:
    """保護ルール"""
    anomaly_type: AnomalyType
    severity_threshold: AnomalySeverity
    protection_level: ProtectionLevel
    actions: List[ProtectionAction]
    cooldown_minutes: int = 5
    max_triggers_per_hour: int = 10


@dataclass
class FailsafeConfig:
    """フェイルセーフ設定"""
    
    # 段階的保護設定
    auto_escalation_enabled: bool = True
    escalation_timeout_minutes: int = 10
    max_escalation_level: ProtectionLevel = ProtectionLevel.DANGER
    
    # アクション設定
    enable_position_reduction: bool = True
    enable_emergency_stop: bool = True
    enable_system_shutdown: bool = False
    
    # 通知設定
    notification_enabled: bool = True
    notification_channels: List[str] = field(default_factory=lambda: ['email', 'webhook'])
    
    # 復旧設定
    auto_recovery_enabled: bool = True
    recovery_check_interval_minutes: int = 5
    recovery_confirmation_count: int = 3
    
    # ログ設定
    detailed_logging: bool = True
    action_history_retention_days: int = 30


@dataclass
class ActionExecutionResult:
    """アクション実行結果"""
    action: ProtectionAction
    success: bool
    message: str
    timestamp: datetime
    execution_time_ms: float
    error: Optional[str] = None


@dataclass
class ProtectionState:
    """保護状態"""
    current_level: ProtectionLevel
    last_escalation: Optional[datetime]
    active_actions: List[ProtectionAction]
    trigger_count_by_hour: Dict[str, int]
    last_action_results: List[ActionExecutionResult]
    recovery_confirmation_count: int = 0


class FailsafeManager:
    """
    段階的フェイルセーフ管理システム
    
    統計的異常検知に基づいて段階的な保護措置を実行
    """
    
    def __init__(
        self,
        config: FailsafeConfig,
        anomaly_detector: Optional[StatisticalAnomalyDetector] = None
    ):
        self.config = config
        self.anomaly_detector = anomaly_detector
        
        # 保護状態
        self.state = ProtectionState(
            current_level=ProtectionLevel.NORMAL,
            last_escalation=None,
            active_actions=[],
            trigger_count_by_hour={},
            last_action_results=[]
        )
        
        # 保護ルール
        self.protection_rules = self._initialize_protection_rules()
        
        # アクションハンドラー
        self.action_handlers: Dict[ProtectionAction, List[Callable]] = {
            action: [] for action in ProtectionAction
        }
        
        # 通知ハンドラー
        self.notification_handlers: List[Callable] = []
        
        # 監視タスク
        self.monitoring_task: Optional[asyncio.Task] = None
        self.recovery_task: Optional[asyncio.Task] = None
        
        # 状態管理
        self.is_active = False
        self.emergency_stopped = False
        
        # 異常検知器との統合
        if self.anomaly_detector:
            self._integrate_with_anomaly_detector()
        
        logger.info("FailsafeManager initialized")
    
    def _initialize_protection_rules(self) -> List[ProtectionRule]:
        """保護ルールを初期化"""
        
        rules = [
            # Z-score異常への対応
            ProtectionRule(
                anomaly_type=AnomalyType.Z_SCORE_OUTLIER,
                severity_threshold=AnomalySeverity.WARNING,
                protection_level=ProtectionLevel.WARNING,
                actions=[ProtectionAction.LOG_ALERT, ProtectionAction.SEND_NOTIFICATION]
            ),
            ProtectionRule(
                anomaly_type=AnomalyType.Z_SCORE_OUTLIER,
                severity_threshold=AnomalySeverity.DANGER,
                protection_level=ProtectionLevel.ATTENTION,
                actions=[ProtectionAction.REDUCE_POSITION_SIZE, ProtectionAction.PAUSE_NEW_ORDERS]
            ),
            ProtectionRule(
                anomaly_type=AnomalyType.Z_SCORE_OUTLIER,
                severity_threshold=AnomalySeverity.CRITICAL,
                protection_level=ProtectionLevel.DANGER,
                actions=[ProtectionAction.CLOSE_POSITIONS, ProtectionAction.EMERGENCY_STOP]
            ),
            
            # ボラティリティ異常への対応
            ProtectionRule(
                anomaly_type=AnomalyType.VOLATILITY_SPIKE,
                severity_threshold=AnomalySeverity.WARNING,
                protection_level=ProtectionLevel.WARNING,
                actions=[ProtectionAction.LOG_ALERT, ProtectionAction.SEND_NOTIFICATION]
            ),
            ProtectionRule(
                anomaly_type=AnomalyType.VOLATILITY_SPIKE,
                severity_threshold=AnomalySeverity.DANGER,
                protection_level=ProtectionLevel.ATTENTION,
                actions=[ProtectionAction.REDUCE_POSITION_SIZE, ProtectionAction.PAUSE_NEW_ORDERS]
            ),
            ProtectionRule(
                anomaly_type=AnomalyType.VOLATILITY_SPIKE,
                severity_threshold=AnomalySeverity.CRITICAL,
                protection_level=ProtectionLevel.DANGER,
                actions=[ProtectionAction.CLOSE_POSITIONS, ProtectionAction.EMERGENCY_STOP]
            ),
            
            # 相関破綻への対応
            ProtectionRule(
                anomaly_type=AnomalyType.CORRELATION_BREAKDOWN,
                severity_threshold=AnomalySeverity.WARNING,
                protection_level=ProtectionLevel.WARNING,
                actions=[ProtectionAction.LOG_ALERT, ProtectionAction.SEND_NOTIFICATION]
            ),
            ProtectionRule(
                anomaly_type=AnomalyType.CORRELATION_BREAKDOWN,
                severity_threshold=AnomalySeverity.CRITICAL,
                protection_level=ProtectionLevel.DANGER,
                actions=[ProtectionAction.CLOSE_POSITIONS, ProtectionAction.EMERGENCY_STOP]
            ),
            
            # ドローダウン異常への対応
            ProtectionRule(
                anomaly_type=AnomalyType.DRAWDOWN_EXCESSIVE,
                severity_threshold=AnomalySeverity.WARNING,
                protection_level=ProtectionLevel.WARNING,
                actions=[ProtectionAction.LOG_ALERT, ProtectionAction.SEND_NOTIFICATION]
            ),
            ProtectionRule(
                anomaly_type=AnomalyType.DRAWDOWN_EXCESSIVE,
                severity_threshold=AnomalySeverity.DANGER,
                protection_level=ProtectionLevel.ATTENTION,
                actions=[ProtectionAction.REDUCE_POSITION_SIZE]
            ),
            ProtectionRule(
                anomaly_type=AnomalyType.DRAWDOWN_EXCESSIVE,
                severity_threshold=AnomalySeverity.CRITICAL,
                protection_level=ProtectionLevel.DANGER,
                actions=[ProtectionAction.CLOSE_POSITIONS, ProtectionAction.EMERGENCY_STOP]
            ),
            
            # 信頼区間逸脱への対応
            ProtectionRule(
                anomaly_type=AnomalyType.CONFIDENCE_INTERVAL_BREACH,
                severity_threshold=AnomalySeverity.WARNING,
                protection_level=ProtectionLevel.WARNING,
                actions=[ProtectionAction.LOG_ALERT]
            ),
            ProtectionRule(
                anomaly_type=AnomalyType.CONFIDENCE_INTERVAL_BREACH,
                severity_threshold=AnomalySeverity.DANGER,
                protection_level=ProtectionLevel.ATTENTION,
                actions=[ProtectionAction.PAUSE_NEW_ORDERS]
            )
        ]
        
        return rules
    
    def _integrate_with_anomaly_detector(self) -> None:
        """異常検知器との統合"""
        
        # 各異常タイプにハンドラーを登録
        if hasattr(self.anomaly_detector, 'add_anomaly_handler'):
            for anomaly_type in AnomalyType:
                self.anomaly_detector.add_anomaly_handler(
                    anomaly_type, 
                    self._handle_anomaly_detection
                )
        else:
            logger.warning("anomaly_detector does not have add_anomaly_handler method")
        
        # 緊急停止ハンドラーを登録
        if hasattr(self.anomaly_detector, 'add_emergency_handler'):
            self.anomaly_detector.add_emergency_handler(
                self._handle_emergency_stop
            )
        else:
            logger.warning("anomaly_detector does not have add_emergency_handler method")
        
        logger.info("Integrated with StatisticalAnomalyDetector")
    
    @with_error_handling(error_code="FAILSAFE_START_ERROR", severity=ErrorSeverity.HIGH)
    async def start(self) -> None:
        """フェイルセーフシステムを開始"""
        
        if self.is_active:
            logger.warning("Failsafe system is already active")
            return
        
        logger.info("Starting failsafe system")
        
        try:
            # 監視タスクを開始
            self.monitoring_task = asyncio.create_task(self._monitoring_loop())
            
            # 自動復旧が有効な場合、復旧タスクを開始
            if self.config.auto_recovery_enabled:
                self.recovery_task = asyncio.create_task(self._recovery_loop())
            
            self.is_active = True
            logger.info("Failsafe system started")
            
        except Exception as e:
            logger.error(f"Failed to start failsafe system: {e}")
            raise StatisticalAnomalyError(f"Failsafe start failed: {e}")
    
    async def stop(self) -> None:
        """フェイルセーフシステムを停止"""
        
        if not self.is_active:
            logger.warning("Failsafe system is not active")
            return
        
        logger.info("Stopping failsafe system")
        
        self.is_active = False
        
        # タスクをキャンセル
        if self.monitoring_task:
            self.monitoring_task.cancel()
            try:
                await self.monitoring_task
            except asyncio.CancelledError:
                pass
        
        if self.recovery_task:
            self.recovery_task.cancel()
            try:
                await self.recovery_task
            except asyncio.CancelledError:
                pass
        
        logger.info("Failsafe system stopped")
    
    async def _monitoring_loop(self) -> None:
        """監視メインループ"""
        
        while self.is_active:
            try:
                # エスカレーション チェック
                if self.config.auto_escalation_enabled:
                    await self._check_escalation()
                
                # トリガー回数の清理（1時間ごと）
                await self._cleanup_trigger_counts()
                
                # アクション結果の清理
                await self._cleanup_action_results()
                
                await asyncio.sleep(60)  # 1分間隔で監視
                
            except Exception as e:
                logger.error(f"Error in failsafe monitoring: {e}")
                await asyncio.sleep(5)
    
    async def _recovery_loop(self) -> None:
        """復旧監視ループ"""
        
        while self.is_active:
            try:
                if self.state.current_level != ProtectionLevel.NORMAL:
                    await self._check_recovery_conditions()
                
                await asyncio.sleep(
                    self.config.recovery_check_interval_minutes * 60
                )
                
            except Exception as e:
                logger.error(f"Error in recovery monitoring: {e}")
                await asyncio.sleep(30)
    
    async def _handle_anomaly_detection(self, anomaly: AnomalyDetectionResult) -> None:
        """異常検知ハンドラー"""
        
        try:
            # 適用可能な保護ルールを検索
            applicable_rules = self._find_applicable_rules(anomaly)
            
            if not applicable_rules:
                logger.debug(f"No protection rules for anomaly: {anomaly.anomaly_type.value}")
                return
            
            # 最も適切なルールを選択
            selected_rule = self._select_best_rule(applicable_rules, anomaly)
            
            # 保護アクションを実行
            await self._execute_protection_actions(selected_rule, anomaly)
            
        except Exception as e:
            logger.error(f"Error handling anomaly: {e}")
    
    async def _handle_emergency_stop(self, anomalies: List[AnomalyDetectionResult]) -> None:
        """緊急停止ハンドラー"""
        
        logger.critical("FAILSAFE EMERGENCY STOP TRIGGERED")
        
        self.emergency_stopped = True
        self.state.current_level = ProtectionLevel.CRITICAL
        
        # 緊急停止アクションを実行
        emergency_actions = [
            ProtectionAction.CLOSE_POSITIONS,
            ProtectionAction.EMERGENCY_STOP
        ]
        
        if self.config.enable_system_shutdown:
            emergency_actions.append(ProtectionAction.SYSTEM_SHUTDOWN)
        
        for action in emergency_actions:
            await self._execute_single_action(action, None)
    
    def _find_applicable_rules(self, anomaly: AnomalyDetectionResult) -> List[ProtectionRule]:
        """適用可能な保護ルールを検索"""
        
        applicable_rules = []
        
        for rule in self.protection_rules:
            # 異常タイプが一致するかチェック
            if rule.anomaly_type != anomaly.anomaly_type:
                continue
            
            # 深刻度しきい値をチェック
            severity_order = {
                AnomalySeverity.WARNING: 1,
                AnomalySeverity.ATTENTION: 2,
                AnomalySeverity.DANGER: 3,
                AnomalySeverity.CRITICAL: 4
            }
            
            if severity_order[anomaly.severity] >= severity_order[rule.severity_threshold]:
                applicable_rules.append(rule)
        
        return applicable_rules
    
    def _select_best_rule(
        self, 
        rules: List[ProtectionRule], 
        anomaly: AnomalyDetectionResult
    ) -> ProtectionRule:
        """最適な保護ルールを選択"""
        
        if not rules:
            raise ValueError("No rules provided")
        
        # 深刻度が最も高いルールを選択
        severity_order = {
            AnomalySeverity.WARNING: 1,
            AnomalySeverity.ATTENTION: 2,
            AnomalySeverity.DANGER: 3,
            AnomalySeverity.CRITICAL: 4
        }
        
        best_rule = max(rules, key=lambda r: severity_order[r.severity_threshold])
        
        # クールダウンをチェック
        rule_key = f"{best_rule.anomaly_type.value}_{best_rule.severity_threshold.value}"
        current_hour = datetime.now().strftime("%Y-%m-%d-%H")
        hour_key = f"{rule_key}_{current_hour}"
        
        current_triggers = self.state.trigger_count_by_hour.get(hour_key, 0)
        
        if current_triggers >= best_rule.max_triggers_per_hour:
            logger.warning(f"Rule {rule_key} exceeded max triggers per hour: {current_triggers}")
            # より低いレベルのルールを選択
            fallback_rules = [r for r in rules if r != best_rule]
            if fallback_rules:
                return self._select_best_rule(fallback_rules, anomaly)
        
        return best_rule
    
    async def _execute_protection_actions(
        self, 
        rule: ProtectionRule, 
        anomaly: AnomalyDetectionResult
    ) -> None:
        """保護アクションを実行"""
        
        logger.warning(f"Executing protection actions for {anomaly.anomaly_type.value} - {anomaly.severity.value}")
        
        # 保護レベルを更新
        await self._update_protection_level(rule.protection_level)
        
        # 各アクションを実行
        for action in rule.actions:
            result = await self._execute_single_action(action, anomaly)
            self.state.last_action_results.append(result)
        
        # トリガー回数を更新
        rule_key = f"{rule.anomaly_type.value}_{rule.severity_threshold.value}"
        current_hour = datetime.now().strftime("%Y-%m-%d-%H")
        hour_key = f"{rule_key}_{current_hour}"
        
        self.state.trigger_count_by_hour[hour_key] = \
            self.state.trigger_count_by_hour.get(hour_key, 0) + 1
    
    async def _execute_single_action(
        self, 
        action: ProtectionAction, 
        anomaly: Optional[AnomalyDetectionResult]
    ) -> ActionExecutionResult:
        """単一アクションを実行"""
        
        start_time = datetime.now()
        
        try:
            logger.info(f"Executing protection action: {action.value}")
            
            # アクションハンドラーを呼び出し
            handlers = self.action_handlers.get(action, [])
            
            for handler in handlers:
                try:
                    if asyncio.iscoroutinefunction(handler):
                        await handler(anomaly)
                    else:
                        handler(anomaly)
                except Exception as e:
                    logger.error(f"Error in action handler: {e}")
            
            # デフォルトアクション処理
            await self._execute_default_action(action, anomaly)
            
            execution_time = (datetime.now() - start_time).total_seconds() * 1000
            
            result = ActionExecutionResult(
                action=action,
                success=True,
                message=f"Action {action.value} executed successfully",
                timestamp=start_time,
                execution_time_ms=execution_time
            )
            
            logger.info(f"Protection action {action.value} completed in {execution_time:.1f}ms")
            
        except Exception as e:
            execution_time = (datetime.now() - start_time).total_seconds() * 1000
            
            result = ActionExecutionResult(
                action=action,
                success=False,
                message=f"Action {action.value} failed",
                timestamp=start_time,
                execution_time_ms=execution_time,
                error=str(e)
            )
            
            logger.error(f"Protection action {action.value} failed: {e}")
        
        return result
    
    async def _execute_default_action(
        self, 
        action: ProtectionAction, 
        anomaly: Optional[AnomalyDetectionResult]
    ) -> None:
        """デフォルトアクション処理"""
        
        if action == ProtectionAction.LOG_ALERT:
            if anomaly:
                logger.warning(f"ANOMALY ALERT: {anomaly.description}")
        
        elif action == ProtectionAction.SEND_NOTIFICATION:
            await self._send_notification(action, anomaly)
        
        elif action == ProtectionAction.REDUCE_POSITION_SIZE:
            logger.warning("POSITION SIZE REDUCTION TRIGGERED")
            # 実際の実装は具体的なトレーディングエンジンに依存
            
        elif action == ProtectionAction.PAUSE_NEW_ORDERS:
            logger.warning("NEW ORDERS PAUSED")
            # 実際の実装は具体的なトレーディングエンジンに依存
            
        elif action == ProtectionAction.CLOSE_POSITIONS:
            logger.critical("POSITIONS CLOSE TRIGGERED")
            # 実際の実装は具体的なトレーディングエンジンに依存
            
        elif action == ProtectionAction.EMERGENCY_STOP:
            logger.critical("EMERGENCY STOP TRIGGERED")
            self.emergency_stopped = True
            
        elif action == ProtectionAction.SYSTEM_SHUTDOWN:
            logger.critical("SYSTEM SHUTDOWN TRIGGERED")
            # システムシャットダウンの実装
    
    async def _send_notification(
        self, 
        action: ProtectionAction, 
        anomaly: Optional[AnomalyDetectionResult]
    ) -> None:
        """通知を送信"""
        
        if not self.config.notification_enabled:
            return
        
        try:
            notification_data = {
                'action': action.value,
                'timestamp': datetime.now().isoformat(),
                'protection_level': self.state.current_level.value,
                'anomaly': anomaly.__dict__ if anomaly else None
            }
            
            # 通知ハンドラーを呼び出し
            for handler in self.notification_handlers:
                try:
                    if asyncio.iscoroutinefunction(handler):
                        await handler(notification_data)
                    else:
                        handler(notification_data)
                except Exception as e:
                    logger.error(f"Error in notification handler: {e}")
            
            logger.info("Notification sent successfully")
            
        except Exception as e:
            logger.error(f"Failed to send notification: {e}")
    
    async def _update_protection_level(self, new_level: ProtectionLevel) -> None:
        """保護レベルを更新"""
        
        if new_level != self.state.current_level:
            old_level = self.state.current_level
            self.state.current_level = new_level
            self.state.last_escalation = datetime.now()
            
            logger.warning(f"Protection level escalated: {old_level.value} -> {new_level.value}")
    
    async def _check_escalation(self) -> None:
        """エスカレーション チェック"""
        
        if not self.state.last_escalation:
            return
        
        # エスカレーションタイムアウトをチェック
        time_since_escalation = datetime.now() - self.state.last_escalation
        timeout_minutes = self.config.escalation_timeout_minutes
        
        if time_since_escalation > timedelta(minutes=timeout_minutes):
            # 更なるエスカレーションが必要かチェック
            if (self.state.current_level != ProtectionLevel.CRITICAL and 
                self.state.current_level != self.config.max_escalation_level):
                
                await self._escalate_protection_level()
    
    async def _escalate_protection_level(self) -> None:
        """保護レベルをエスカレート"""
        
        level_progression = {
            ProtectionLevel.NORMAL: ProtectionLevel.WARNING,
            ProtectionLevel.WARNING: ProtectionLevel.ATTENTION,
            ProtectionLevel.ATTENTION: ProtectionLevel.DANGER,
            ProtectionLevel.DANGER: ProtectionLevel.CRITICAL
        }
        
        next_level = level_progression.get(self.state.current_level)
        
        if next_level and next_level <= self.config.max_escalation_level:
            await self._update_protection_level(next_level)
            
            # エスカレーションに応じたアクションを実行
            await self._execute_escalation_actions(next_level)
    
    async def _execute_escalation_actions(self, level: ProtectionLevel) -> None:
        """エスカレーションアクションを実行"""
        
        escalation_actions = {
            ProtectionLevel.WARNING: [ProtectionAction.LOG_ALERT],
            ProtectionLevel.ATTENTION: [ProtectionAction.PAUSE_NEW_ORDERS],
            ProtectionLevel.DANGER: [ProtectionAction.CLOSE_POSITIONS],
            ProtectionLevel.CRITICAL: [ProtectionAction.EMERGENCY_STOP]
        }
        
        actions = escalation_actions.get(level, [])
        
        for action in actions:
            await self._execute_single_action(action, None)
    
    async def _check_recovery_conditions(self) -> None:
        """復旧条件をチェック"""
        
        # 異常検知器から現在の状態を取得
        if not self.anomaly_detector:
            return
        
        status = self.anomaly_detector.get_status()
        
        # 最近の異常がないかチェック
        recent_anomalies = status.get('metrics', {}).get('total_anomalies', 0)
        
        if recent_anomalies == 0:
            self.state.recovery_confirmation_count += 1
        else:
            self.state.recovery_confirmation_count = 0
        
        # 復旧確認回数が閾値に達したら復旧
        if self.state.recovery_confirmation_count >= self.config.recovery_confirmation_count:
            await self._initiate_recovery()
    
    async def _initiate_recovery(self) -> None:
        """復旧を開始"""
        
        logger.info("Initiating system recovery")
        
        old_level = self.state.current_level
        
        # 保護レベルを正常に戻す
        self.state.current_level = ProtectionLevel.NORMAL
        self.state.recovery_confirmation_count = 0
        self.emergency_stopped = False
        
        # アクティブアクションをクリア
        self.state.active_actions.clear()
        
        logger.info(f"System recovered from {old_level.value} to NORMAL")
    
    async def _cleanup_trigger_counts(self) -> None:
        """トリガー回数の清理"""
        
        current_hour = datetime.now().strftime("%Y-%m-%d-%H")
        
        # 古いエントリを削除
        keys_to_remove = []
        for key in self.state.trigger_count_by_hour.keys():
            if not key.endswith(current_hour):
                keys_to_remove.append(key)
        
        for key in keys_to_remove:
            del self.state.trigger_count_by_hour[key]
    
    async def _cleanup_action_results(self) -> None:
        """アクション結果の清理"""
        
        # 過去24時間のもののみ保持
        cutoff_time = datetime.now() - timedelta(hours=24)
        
        self.state.last_action_results = [
            result for result in self.state.last_action_results
            if result.timestamp > cutoff_time
        ]
    
    # パブリック API
    
    def add_action_handler(self, action: ProtectionAction, handler: Callable) -> None:
        """アクションハンドラーを追加"""
        self.action_handlers[action].append(handler)
        logger.info(f"Added handler for {action.value}")
    
    def add_notification_handler(self, handler: Callable) -> None:
        """通知ハンドラーを追加"""
        self.notification_handlers.append(handler)
        logger.info("Added notification handler")
    
    def get_current_state(self) -> ProtectionState:
        """現在の保護状態を取得"""
        return self.state
    
    def get_status(self) -> Dict[str, Any]:
        """システム状態を取得"""
        return {
            'is_active': self.is_active,
            'emergency_stopped': self.emergency_stopped,
            'current_level': self.state.current_level.value,
            'last_escalation': self.state.last_escalation.isoformat() if self.state.last_escalation else None,
            'active_actions': [action.value for action in self.state.active_actions],
            'trigger_counts': self.state.trigger_count_by_hour,
            'recovery_confirmation_count': self.state.recovery_confirmation_count,
            'recent_actions': [
                {
                    'action': result.action.value,
                    'success': result.success,
                    'timestamp': result.timestamp.isoformat(),
                    'execution_time_ms': result.execution_time_ms
                }
                for result in self.state.last_action_results[-10:]
            ]
        }
    
    async def manual_escalate(self, level: ProtectionLevel, reason: str) -> None:
        """手動エスカレーション"""
        logger.warning(f"Manual escalation to {level.value}: {reason}")
        await self._update_protection_level(level)
        await self._execute_escalation_actions(level)
    
    async def manual_recovery(self, reason: str) -> None:
        """手動復旧"""
        logger.info(f"Manual recovery initiated: {reason}")
        await self._initiate_recovery()
    
    async def force_emergency_stop(self, reason: str) -> None:
        """強制緊急停止"""
        logger.critical(f"FORCED EMERGENCY STOP: {reason}")
        await self._handle_emergency_stop([])