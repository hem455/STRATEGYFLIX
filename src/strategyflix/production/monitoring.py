from typing import Dict, List, Optional, Any, Callable, Tuple
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import logging
import threading
import time
from collections import deque
from scipy import stats
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import re

from ..core.models import Metrics, Trade
from ..core.config import StatisticalConfig
from ..core.exceptions import MonitoringError, AlertError
from ..validation.statistical_validator import StatisticalValidator

logger = logging.getLogger(__name__)


@dataclass
class PerformanceDrift:
    """パフォーマンスドリフト検出結果"""
    drift_detected: bool
    drift_magnitude: float
    drift_significance: float
    baseline_metric: float
    current_metric: float
    metric_name: str
    detection_time: datetime
    confidence_level: float


@dataclass
class StatisticalAlert:
    """統計的アラート"""
    alert_id: str
    alert_type: str  # 'drift', 'drawdown', 'volatility', 'correlation'
    severity: str    # 'low', 'medium', 'high', 'critical'
    strategy_id: str
    session_id: str
    message: str
    detection_time: datetime
    metric_values: Dict[str, float]
    threshold_breached: str
    auto_action_taken: Optional[str] = None


@dataclass
class MonitoringReport:
    """監視レポート"""
    report_id: str
    strategy_id: str
    session_id: str
    report_period: Tuple[datetime, datetime]
    performance_summary: Dict[str, Any]
    drift_analysis: List[PerformanceDrift]
    alerts_summary: Dict[str, int]
    risk_assessment: Dict[str, Any]
    recommendations: List[str]
    generated_at: datetime


class PerformanceDriftDetector:
    """
    Performance Drift検出エンジン
    
    リアルタイムでの統計的逸脱検知と
    ベースライン性能からの劣化を監視
    """
    
    def __init__(self, config: StatisticalConfig):
        self.config = config
        self.validator = StatisticalValidator(config)
        
        # ドリフト検出設定
        self.drift_threshold = 0.15        # 15%の変化でドリフト判定
        self.min_samples_for_test = 30     # 最小サンプル数
        self.rolling_window = 100          # ローリングウィンドウサイズ
        self.significance_level = 0.05     # 有意水準
        
        # 履歴データ管理
        self.baseline_metrics: Dict[str, Metrics] = {}
        self.performance_history: Dict[str, deque] = {}
        self.drift_history: Dict[str, List[PerformanceDrift]] = {}
        
    def set_baseline(self, strategy_id: str, baseline_metrics: Metrics) -> None:
        """
        ベースライン性能を設定
        
        Args:
            strategy_id: 戦略ID
            baseline_metrics: ベースラインメトリクス
        """
        self.baseline_metrics[strategy_id] = baseline_metrics
        self.performance_history[strategy_id] = deque(maxlen=self.rolling_window)
        self.drift_history[strategy_id] = []
        
        logger.info(f"Baseline set for strategy {strategy_id}: Sharpe {baseline_metrics.sharpe_ratio:.3f}")
    
    def update_performance(
        self, 
        strategy_id: str, 
        current_returns: pd.Series
    ) -> List[PerformanceDrift]:
        """
        パフォーマンスを更新してドリフトを検出
        
        Args:
            strategy_id: 戦略ID
            current_returns: 現在のリターンシリーズ
            
        Returns:
            List[PerformanceDrift]: 検出されたドリフトのリスト
        """
        if strategy_id not in self.baseline_metrics:
            raise MonitoringError(f"No baseline set for strategy {strategy_id}")
        
        # 現在のメトリクス計算
        current_metrics = self.validator.calculate_metrics(current_returns)
        
        # 履歴に追加
        self.performance_history[strategy_id].append({
            'timestamp': datetime.now(),
            'metrics': current_metrics,
            'returns': current_returns
        })
        
        # ドリフト検出
        detected_drifts = self._detect_drifts(strategy_id, current_metrics)
        
        # 履歴に記録
        if detected_drifts:
            self.drift_history[strategy_id].extend(detected_drifts)
        
        return detected_drifts
    
    def _detect_drifts(
        self, 
        strategy_id: str, 
        current_metrics: Metrics
    ) -> List[PerformanceDrift]:
        """ドリフトを検出"""
        
        baseline = self.baseline_metrics[strategy_id]
        detected_drifts = []
        
        # 主要メトリクスのドリフト検出
        metrics_to_check = [
            ('sharpe_ratio', baseline.sharpe_ratio, current_metrics.sharpe_ratio),
            ('total_return', baseline.total_return, current_metrics.total_return),
            ('max_drawdown', baseline.max_drawdown, current_metrics.max_drawdown),
            ('win_rate', baseline.win_rate, current_metrics.win_rate),
            ('profit_factor', baseline.profit_factor, current_metrics.profit_factor)
        ]
        
        for metric_name, baseline_value, current_value in metrics_to_check:
            drift = self._test_metric_drift(
                strategy_id, metric_name, baseline_value, current_value
            )
            
            if drift and drift.drift_detected:
                detected_drifts.append(drift)
        
        return detected_drifts
    
    def _test_metric_drift(
        self,
        strategy_id: str,
        metric_name: str,
        baseline_value: float,
        current_value: float
    ) -> Optional[PerformanceDrift]:
        """単一メトリクスのドリフトテスト"""
        
        # ゼロベースラインの場合の特別処理
        if baseline_value == 0:
            if current_value == 0:
                return None
            # ゼロベースラインで非ゼロ値の場合は、固定の大きな変化として扱う
            percent_change = 1.0 if current_value > 0 else -1.0
        else:
            percent_change = (current_value - baseline_value) / abs(baseline_value)
        
        # ドリフト判定
        drift_magnitude = abs(percent_change)
        drift_detected = drift_magnitude > self.drift_threshold
        
        # 統計的有意性テスト（履歴データがある場合）
        significance = self._calculate_drift_significance(strategy_id, metric_name, current_value)
        
        # 信頼区間の計算
        confidence_level = 1 - significance if significance is not None else 0.5
        
        return PerformanceDrift(
            drift_detected=drift_detected,
            drift_magnitude=drift_magnitude,
            drift_significance=significance or 1.0,
            baseline_metric=baseline_value,
            current_metric=current_value,
            metric_name=metric_name,
            detection_time=datetime.now(),
            confidence_level=confidence_level
        )
    
    def _calculate_drift_significance(
        self,
        strategy_id: str,
        metric_name: str,
        current_value: float
    ) -> Optional[float]:
        """ドリフトの統計的有意性を計算"""
        
        history = self.performance_history[strategy_id]
        
        if len(history) < self.min_samples_for_test:
            return None
        
        # 履歴メトリクス値を抽出
        historical_values = []
        for record in history:
            metrics = record['metrics']
            value = getattr(metrics, metric_name, None)
            if value is not None:
                historical_values.append(value)
        
        if len(historical_values) < self.min_samples_for_test:
            return None
        
        try:
            # ベースライン値を安全に取得
            baseline_metrics = self.baseline_metrics[strategy_id]
            baseline_value = getattr(baseline_metrics, metric_name, None)
            
            if baseline_value is None:
                return None
            
            # 一様本t検定（履歴データのみでベースラインと比較）
            t_stat, p_value = stats.ttest_1samp(historical_values, baseline_value)
            
            return p_value
            
        except Exception as e:
            logger.warning(f"Failed to calculate drift significance: {e}")
            return None
    
    def get_drift_summary(self, strategy_id: str) -> Dict[str, Any]:
        """ドリフト検出サマリーを取得"""
        
        if strategy_id not in self.drift_history:
            return {'error': 'No drift history for strategy'}
        
        drifts = self.drift_history[strategy_id]
        
        if not drifts:
            return {
                'total_drifts': 0,
                'recent_drifts': [],
                'most_affected_metrics': []
            }
        
        # 最近24時間のドリフト
        recent_drifts = [
            d for d in drifts 
            if (datetime.now() - d.detection_time).total_seconds() < 86400
        ]
        
        # メトリクス別の集計
        metric_drift_counts = {}
        for drift in drifts:
            metric_drift_counts[drift.metric_name] = metric_drift_counts.get(drift.metric_name, 0) + 1
        
        return {
            'total_drifts': len(drifts),
            'recent_drifts': len(recent_drifts),
            'most_affected_metrics': sorted(
                metric_drift_counts.items(), 
                key=lambda x: x[1], 
                reverse=True
            ),
            'last_drift_time': max(d.detection_time for d in drifts).isoformat() if drifts else None,
            'drift_details': [
                {
                    'metric': d.metric_name,
                    'magnitude': d.drift_magnitude,
                    'time': d.detection_time.isoformat(),
                    'significance': d.drift_significance
                }
                for d in recent_drifts
            ]
        }


class AlertManager:
    """
    アラート管理システム
    
    統計的逸脱の検知、段階的警告、
    自動緊急停止機能を提供
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
        # アラート設定
        self.alert_thresholds = {
            'drawdown_warning': 0.10,    # 10%ドローダウンで警告
            'drawdown_critical': 0.20,   # 20%ドローダウンで緊急
            'volatility_spike': 3.0,     # 通常の3倍のボラティリティ
            'correlation_break': 0.50,   # 相関の50%低下
            'trade_frequency_anomaly': 2.0  # 通常の2倍の取引頻度
        }
        
        # アラート履歴
        self.alert_history: List[StatisticalAlert] = []
        self.active_alerts: Dict[str, StatisticalAlert] = {}
        self._alert_lock = threading.Lock()
        
        # 通知設定
        self.notification_config = config.get('notifications', {})
        self.auto_stop_enabled = config.get('auto_stop_enabled', True)
        
    def check_drawdown_alerts(
        self,
        strategy_id: str,
        session_id: str,
        current_drawdown: float,
        max_historical_drawdown: float
    ) -> Optional[StatisticalAlert]:
        """ドローダウンアラートをチェック"""
        
        severity = None
        message = ""
        
        if current_drawdown >= self.alert_thresholds['drawdown_critical']:
            severity = 'critical'
            message = f"CRITICAL: Drawdown {current_drawdown:.1%} exceeds critical threshold"
            
        elif current_drawdown >= self.alert_thresholds['drawdown_warning']:
            severity = 'high'
            message = f"WARNING: Drawdown {current_drawdown:.1%} exceeds warning threshold"
            
        elif current_drawdown > max_historical_drawdown * 1.5:
            severity = 'medium'
            message = f"Drawdown {current_drawdown:.1%} exceeds historical maximum by 50%"
        
        if severity:
            alert = StatisticalAlert(
                alert_id=f"dd_{strategy_id}_{int(time.time())}",
                alert_type='drawdown',
                severity=severity,
                strategy_id=strategy_id,
                session_id=session_id,
                message=message,
                detection_time=datetime.now(),
                metric_values={'current_drawdown': current_drawdown, 'max_historical': max_historical_drawdown},
                threshold_breached=f"drawdown_{severity}"
            )
            
            return self._process_alert(alert)
        
        return None
    
    def check_volatility_alerts(
        self,
        strategy_id: str,
        session_id: str,
        current_volatility: float,
        baseline_volatility: float
    ) -> Optional[StatisticalAlert]:
        """ボラティリティアラートをチェック"""
        
        if baseline_volatility == 0:
            return None
        
        volatility_ratio = current_volatility / baseline_volatility
        
        if volatility_ratio >= self.alert_thresholds['volatility_spike']:
            severity = 'high' if volatility_ratio >= 5.0 else 'medium'
            message = f"Volatility spike detected: {volatility_ratio:.1f}x baseline"
            
            alert = StatisticalAlert(
                alert_id=f"vol_{strategy_id}_{int(time.time())}",
                alert_type='volatility',
                severity=severity,
                strategy_id=strategy_id,
                session_id=session_id,
                message=message,
                detection_time=datetime.now(),
                metric_values={'current_volatility': current_volatility, 'baseline_volatility': baseline_volatility},
                threshold_breached='volatility_spike'
            )
            
            return self._process_alert(alert)
        
        return None
    
    def check_performance_drift_alerts(
        self,
        strategy_id: str,
        session_id: str,
        drifts: List[PerformanceDrift]
    ) -> List[StatisticalAlert]:
        """パフォーマンスドリフトアラートをチェック"""
        
        alerts = []
        
        for drift in drifts:
            if not drift.drift_detected:
                continue
            
            # 重要度判定
            if drift.drift_magnitude >= 0.50:  # 50%以上の変化
                severity = 'critical'
            elif drift.drift_magnitude >= 0.30:  # 30%以上の変化
                severity = 'high'
            elif drift.drift_magnitude >= 0.15:  # 15%以上の変化
                severity = 'medium'
            else:
                severity = 'low'
            
            message = (f"Performance drift in {drift.metric_name}: "
                      f"{drift.drift_magnitude:.1%} change from baseline")
            
            alert = StatisticalAlert(
                alert_id=f"drift_{strategy_id}_{drift.metric_name}_{int(time.time())}",
                alert_type='drift',
                severity=severity,
                strategy_id=strategy_id,
                session_id=session_id,
                message=message,
                detection_time=drift.detection_time,
                metric_values={
                    'baseline_value': drift.baseline_metric,
                    'current_value': drift.current_metric,
                    'drift_magnitude': drift.drift_magnitude
                },
                threshold_breached='performance_drift'
            )
            
            processed_alert = self._process_alert(alert)
            if processed_alert:
                alerts.append(processed_alert)
        
        return alerts
    
    def _process_alert(self, alert: StatisticalAlert) -> StatisticalAlert:
        """アラートを処理"""
        
        with self._alert_lock:
            # アラート履歴に追加
            self.alert_history.append(alert)
            
            # アクティブアラートに追加（重複排除）
            alert_key = f"{alert.strategy_id}_{alert.alert_type}"
            
            # 既存の同種アラートがある場合は更新
            if alert_key in self.active_alerts:
                existing = self.active_alerts[alert_key]
                if alert.severity == 'critical' or existing.severity != 'critical':
                    self.active_alerts[alert_key] = alert
            else:
                self.active_alerts[alert_key] = alert
            
            # 自動アクション
            auto_action = self._determine_auto_action(alert)
            if auto_action:
                alert.auto_action_taken = auto_action
                logger.warning(f"Auto action taken for {alert.alert_id}: {auto_action}")
            
            # 通知送信
            self._send_notification(alert)
            
            logger.info(f"Alert processed: {alert.alert_id} ({alert.severity})")
            
        return alert
    
    def _determine_auto_action(self, alert: StatisticalAlert) -> Optional[str]:
        """自動アクションを決定"""
        
        if not self.auto_stop_enabled:
            return None
        
        # クリティカルアラートの場合は自動停止
        if alert.severity == 'critical':
            if alert.alert_type == 'drawdown':
                return 'emergency_stop'
            elif alert.alert_type == 'drift' and alert.metric_values.get('drift_magnitude', 0) > 0.8:
                return 'emergency_stop'
        
        # 高重要度の連続アラート
        recent_alerts = [
            a for a in self.alert_history 
            if (a.strategy_id == alert.strategy_id and 
                a.severity in ['high', 'critical'] and
                (datetime.now() - a.detection_time).total_seconds() < 3600)  # 1時間以内
        ]
        
        if len(recent_alerts) >= 3:
            return 'emergency_stop'
        
        return None
    
    def _send_notification(self, alert: StatisticalAlert) -> None:
        """通知を送信"""
        
        try:
            # メール通知
            if self.notification_config.get('email_enabled'):
                self._send_email_notification(alert)
            
            # Slack通知（設定があれば）
            if self.notification_config.get('slack_enabled'):
                self._send_slack_notification(alert)
                
        except Exception as e:
            logger.error(f"Failed to send notification for alert {alert.alert_id}: {e}")
    
    def _validate_email_config(self, email_config: Dict[str, Any]) -> bool:
        """メール設定の検証"""
        
        # 必須フィールドの存在チェック
        required_fields = ['smtp_server', 'smtp_port', 'username', 'password', 'recipients']
        if not all(k in email_config for k in required_fields):
            logger.error("Missing required email configuration fields")
            return False
        
        # データ型とフォーマットの検証
        try:
            # SMTPサーバーが文字列かチェック
            if not isinstance(email_config['smtp_server'], str):
                logger.error("SMTP server must be a string")
                return False
            
            # SMTPポートが整数かチェック
            if not isinstance(email_config['smtp_port'], int) or not (1 <= email_config['smtp_port'] <= 65535):
                logger.error("SMTP port must be an integer between 1 and 65535")
                return False
            
            # ユーザー名とパスワードが文字列かチェック
            if not isinstance(email_config['username'], str) or not isinstance(email_config['password'], str):
                logger.error("Username and password must be strings")
                return False
            
            # 受信者がリストかチェック
            if not isinstance(email_config['recipients'], list):
                logger.error("Recipients must be a list")
                return False
            
            # 各受信者のメールアドレス形式を検証
            email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
            for recipient in email_config['recipients']:
                if not isinstance(recipient, str):
                    logger.error("Each recipient must be a string")
                    return False
                if not re.match(email_pattern, recipient):
                    logger.error(f"Invalid email format: {recipient}")
                    return False
            
            return True
            
        except Exception as e:
            logger.error(f"Email configuration validation failed: {e}")
            return False
    
    def _send_email_notification(self, alert: StatisticalAlert) -> None:
        """メール通知を送信"""
        
        email_config = self.notification_config.get('email', {})
        
        # メール設定の検証
        if not self._validate_email_config(email_config):
            logger.error("Invalid email configuration, skipping email notification")
            return
        
        try:
            msg = MIMEMultipart()
            msg['From'] = email_config['username']
            msg['To'] = ', '.join(email_config['recipients'])
            msg['Subject'] = f"STRATEGYFLIX Alert: {alert.severity.upper()} - {alert.alert_type}"
            
            body = f"""
            Alert Details:
            - Alert ID: {alert.alert_id}
            - Strategy: {alert.strategy_id}
            - Session: {alert.session_id}
            - Type: {alert.alert_type}
            - Severity: {alert.severity}
            - Message: {alert.message}
            - Detection Time: {alert.detection_time}
            - Auto Action: {alert.auto_action_taken or 'None'}
            
            Metric Values:
            {chr(10).join(f'- {k}: {v}' for k, v in alert.metric_values.items())}
            """
            
            msg.attach(MIMEText(body, 'plain'))
            
            server = smtplib.SMTP(email_config['smtp_server'], email_config['smtp_port'])
            server.starttls()
            server.login(email_config['username'], email_config['password'])
            server.send_message(msg)
            server.quit()
            
            logger.info(f"Email notification sent for alert {alert.alert_id}")
            
        except Exception as e:
            logger.error(f"Failed to send email notification: {e}")
    
    def _send_slack_notification(self, alert: StatisticalAlert) -> None:
        """Slack通知を送信（実装例）"""
        # Slack通知の実装はslack_sdkを使用
        logger.info(f"Slack notification placeholder for alert {alert.alert_id}")
    
    def get_active_alerts(self, strategy_id: Optional[str] = None) -> List[StatisticalAlert]:
        """アクティブアラートを取得"""
        
        with self._alert_lock:
            alerts = list(self.active_alerts.values())
            
            if strategy_id:
                alerts = [a for a in alerts if a.strategy_id == strategy_id]
            
            return sorted(alerts, key=lambda x: x.detection_time, reverse=True)
    
    def clear_alert(self, alert_id: str) -> bool:
        """アラートをクリア"""
        
        with self._alert_lock:
            for key, alert in list(self.active_alerts.items()):
                if alert.alert_id == alert_id:
                    del self.active_alerts[key]
                    logger.info(f"Alert cleared: {alert_id}")
                    return True
        
        return False
    
    def get_alert_summary(self, hours: int = 24) -> Dict[str, Any]:
        """アラートサマリーを取得"""
        
        cutoff_time = datetime.now() - timedelta(hours=hours)
        recent_alerts = [
            a for a in self.alert_history 
            if a.detection_time >= cutoff_time
        ]
        
        # 重要度別集計
        severity_counts = {}
        type_counts = {}
        
        for alert in recent_alerts:
            severity_counts[alert.severity] = severity_counts.get(alert.severity, 0) + 1
            type_counts[alert.alert_type] = type_counts.get(alert.alert_type, 0) + 1
        
        return {
            'period_hours': hours,
            'total_alerts': len(recent_alerts),
            'active_alerts': len(self.active_alerts),
            'severity_breakdown': severity_counts,
            'type_breakdown': type_counts,
            'auto_actions_taken': len([a for a in recent_alerts if a.auto_action_taken]),
            'most_recent_alert': max(a.detection_time for a in recent_alerts).isoformat() if recent_alerts else None
        }


class StatisticalMonitor:
    """
    統計的監視システム
    
    Performance Drift検出、リアルタイム統計的逸脱検知、
    自動警告・再検証トリガー機能を統合
    """
    
    def __init__(self, config: StatisticalConfig, monitoring_config: Dict[str, Any]):
        self.config = config
        self.monitoring_config = monitoring_config
        
        # コンポーネント初期化
        self.drift_detector = PerformanceDriftDetector(config)
        self.alert_manager = AlertManager(monitoring_config)
        
        # 監視状態
        self.monitoring_active = False
        self.monitoring_thread: Optional[threading.Thread] = None
        self.monitored_sessions: Dict[str, Dict[str, Any]] = {}
        self._monitoring_lock = threading.Lock()
        
        # 設定から取引日数を取得（デフォルト252日）
        self.trading_days = getattr(config, 'trading_days_per_year', 252)
        
        # データ古さの閾値設定
        self.stale_data_threshold_multiplier = monitoring_config.get('stale_data_threshold_multiplier', 5)
        
        logger.info("StatisticalMonitor initialized")
    
    def start_monitoring(
        self,
        strategy_id: str,
        session_id: str,
        baseline_metrics: Metrics,
        monitoring_interval: int = 60
    ) -> None:
        """
        戦略の監視を開始
        
        Args:
            strategy_id: 戦略ID
            session_id: セッションID
            baseline_metrics: ベースラインメトリクス
            monitoring_interval: 監視間隔（秒）
        """
        with self._monitoring_lock:
            # ドリフト検出器にベースライン設定
            self.drift_detector.set_baseline(strategy_id, baseline_metrics)
            
            # 監視セッション登録
            self.monitored_sessions[session_id] = {
                'strategy_id': strategy_id,
                'baseline_metrics': baseline_metrics,
                'monitoring_interval': monitoring_interval,
                'last_check': datetime.now(),
                'performance_data': deque(maxlen=1000)
            }
            
            # 監視スレッド開始（まだ開始していない場合）
            if not self.monitoring_active:
                self.monitoring_active = True
                self.monitoring_thread = threading.Thread(
                    target=self._monitoring_loop,
                    daemon=True
                )
                self.monitoring_thread.start()
            
            logger.info(f"Started monitoring for strategy {strategy_id}, session {session_id}")
    
    def stop_monitoring(self, session_id: str) -> None:
        """監視を停止"""
        
        with self._monitoring_lock:
            if session_id in self.monitored_sessions:
                del self.monitored_sessions[session_id]
                logger.info(f"Stopped monitoring for session {session_id}")
                
                # 全ての監視が停止した場合はスレッドも停止
                if not self.monitored_sessions:
                    self.monitoring_active = False
    
    def update_performance_data(
        self,
        session_id: str,
        current_returns: pd.Series,
        current_trades: List[Trade]
    ) -> List[StatisticalAlert]:
        """
        パフォーマンスデータを更新してアラートをチェック
        
        Args:
            session_id: セッションID
            current_returns: 現在のリターンシリーズ
            current_trades: 現在の取引リスト
            
        Returns:
            List[StatisticalAlert]: 発生したアラートのリスト
        """
        if session_id not in self.monitored_sessions:
            raise MonitoringError(f"Session {session_id} is not being monitored")
        
        session_info = self.monitored_sessions[session_id]
        strategy_id = session_info['strategy_id']
        
        all_alerts = []
        
        try:
            # パフォーマンスデータ更新
            session_info['performance_data'].append({
                'timestamp': datetime.now(),
                'returns': current_returns,
                'trades': current_trades
            })
            
            # ドリフト検出
            detected_drifts = self.drift_detector.update_performance(strategy_id, current_returns)
            
            # ドリフトアラート
            if detected_drifts:
                drift_alerts = self.alert_manager.check_performance_drift_alerts(
                    strategy_id, session_id, detected_drifts
                )
                all_alerts.extend(drift_alerts)
            
            # その他のアラートチェック
            current_metrics = self.drift_detector.validator.calculate_metrics(current_returns)
            baseline_metrics = session_info['baseline_metrics']
            
            # ドローダウンアラート
            drawdown_alert = self.alert_manager.check_drawdown_alerts(
                strategy_id, session_id, 
                current_metrics.max_drawdown, baseline_metrics.max_drawdown
            )
            if drawdown_alert:
                all_alerts.append(drawdown_alert)
            
            # ボラティリティアラート
            current_volatility = current_returns.std() * np.sqrt(self.trading_days)
            baseline_volatility = getattr(baseline_metrics, 'volatility', current_volatility)
            
            volatility_alert = self.alert_manager.check_volatility_alerts(
                strategy_id, session_id, current_volatility, baseline_volatility
            )
            if volatility_alert:
                all_alerts.append(volatility_alert)
            
            session_info['last_check'] = datetime.now()
            
        except Exception as e:
            logger.error(f"Error updating performance data for session {session_id}: {e}")
            
            # エラーアラート
            error_alert = StatisticalAlert(
                alert_id=f"error_{session_id}_{int(time.time())}",
                alert_type='system_error',
                severity='high',
                strategy_id=strategy_id,
                session_id=session_id,
                message=f"Monitoring error: {str(e)}",
                detection_time=datetime.now(),
                metric_values={},
                threshold_breached='system_error'
            )
            all_alerts.append(error_alert)
        
        return all_alerts
    
    def generate_monitoring_report(
        self,
        session_id: str,
        report_period_hours: int = 24
    ) -> MonitoringReport:
        """
        監視レポートを生成
        
        Args:
            session_id: セッションID
            report_period_hours: レポート期間（時間）
            
        Returns:
            MonitoringReport: 監視レポート
        """
        if session_id not in self.monitored_sessions:
            raise MonitoringError(f"Session {session_id} is not being monitored")
        
        session_info = self.monitored_sessions[session_id]
        strategy_id = session_info['strategy_id']
        
        # レポート期間
        end_time = datetime.now()
        start_time = end_time - timedelta(hours=report_period_hours)
        
        # パフォーマンスサマリー
        performance_summary = self._generate_performance_summary(session_id, start_time, end_time)
        
        # ドリフト分析
        drift_analysis = self.drift_detector.drift_history.get(strategy_id, [])
        period_drifts = [
            d for d in drift_analysis 
            if start_time <= d.detection_time <= end_time
        ]
        
        # アラートサマリー
        alerts_summary = self.alert_manager.get_alert_summary(report_period_hours)
        
        # リスク評価
        risk_assessment = self._assess_current_risk(session_id)
        
        # 推奨事項
        recommendations = self._generate_recommendations(session_id, period_drifts, risk_assessment)
        
        return MonitoringReport(
            report_id=f"report_{session_id}_{int(time.time())}",
            strategy_id=strategy_id,
            session_id=session_id,
            report_period=(start_time, end_time),
            performance_summary=performance_summary,
            drift_analysis=period_drifts,
            alerts_summary=alerts_summary,
            risk_assessment=risk_assessment,
            recommendations=recommendations,
            generated_at=datetime.now()
        )
    
    def _monitoring_loop(self) -> None:
        """監視ループ（バックグラウンドスレッド）"""
        
        logger.info("Monitoring loop started")
        
        while self.monitoring_active:
            try:
                with self._monitoring_lock:
                    sessions_to_check = list(self.monitored_sessions.items())
                
                for session_id, session_info in sessions_to_check:
                    current_time = datetime.now()
                    last_check = session_info['last_check']
                    interval = session_info['monitoring_interval']
                    
                    # チェック間隔確認
                    if (current_time - last_check).total_seconds() >= interval:
                        # 実際の監視処理は外部から update_performance_data で呼び出される
                        # ここでは健全性チェックのみ
                        self._health_check(session_id)
                
                # 監視間隔
                time.sleep(30)  # 30秒ごとにチェック
                
            except Exception as e:
                logger.error(f"Error in monitoring loop: {e}")
                time.sleep(60)  # エラー時は1分待機
        
        logger.info("Monitoring loop stopped")
    
    def _health_check(self, session_id: str) -> None:
        """健全性チェック"""
        
        session_info = self.monitored_sessions[session_id]
        current_time = datetime.now()
        last_check = session_info['last_check']
        
        # 動的なデータ古さ閾値計算
        monitoring_interval = session_info['monitoring_interval']
        stale_threshold = monitoring_interval * self.stale_data_threshold_multiplier
        
        # 長時間更新されていない場合はアラート
        if (current_time - last_check).total_seconds() > stale_threshold:
            strategy_id = session_info['strategy_id']
            
            stale_alert = StatisticalAlert(
                alert_id=f"stale_{session_id}_{int(time.time())}",
                alert_type='stale_data',
                severity='medium',
                strategy_id=strategy_id,
                session_id=session_id,
                message=f"Performance data not updated for over {stale_threshold/60:.1f} minutes",
                detection_time=current_time,
                metric_values={'minutes_since_update': (current_time - last_check).total_seconds() / 60},
                threshold_breached='data_staleness'
            )
            
            self.alert_manager._process_alert(stale_alert)
    
    def _generate_performance_summary(
        self,
        session_id: str,
        start_time: datetime,
        end_time: datetime
    ) -> Dict[str, Any]:
        """パフォーマンスサマリーを生成"""
        
        session_info = self.monitored_sessions[session_id]
        performance_data = session_info['performance_data']
        
        # 期間内のデータを抽出
        period_data = [
            d for d in performance_data 
            if start_time <= d['timestamp'] <= end_time
        ]
        
        if not period_data:
            return {'error': 'No performance data in specified period'}
        
        # 統計計算
        all_returns = pd.concat([d['returns'] for d in period_data])
        period_metrics = self.drift_detector.validator.calculate_metrics(all_returns)
        
        return {
            'period_start': start_time.isoformat(),
            'period_end': end_time.isoformat(),
            'data_points': len(period_data),
            'total_return': period_metrics.total_return,
            'sharpe_ratio': period_metrics.sharpe_ratio,
            'max_drawdown': period_metrics.max_drawdown,
            'win_rate': period_metrics.win_rate,
            'total_trades': sum(len(d['trades']) for d in period_data),
            'avg_daily_return': all_returns.mean(),
            'volatility': all_returns.std() * np.sqrt(self.trading_days)
        }
    
    def _assess_current_risk(self, session_id: str) -> Dict[str, Any]:
        """現在のリスクを評価"""
        
        session_info = self.monitored_sessions[session_id]
        strategy_id = session_info['strategy_id']
        
        # アクティブアラート
        active_alerts = self.alert_manager.get_active_alerts(strategy_id)
        
        # リスクレベル判定
        critical_alerts = [a for a in active_alerts if a.severity == 'critical']
        high_alerts = [a for a in active_alerts if a.severity == 'high']
        
        if critical_alerts:
            risk_level = 'CRITICAL'
        elif len(high_alerts) >= 2:
            risk_level = 'HIGH'
        elif high_alerts:
            risk_level = 'MEDIUM'
        else:
            risk_level = 'LOW'
        
        # ドリフト状況
        drift_summary = self.drift_detector.get_drift_summary(strategy_id)
        
        return {
            'risk_level': risk_level,
            'active_alerts_count': len(active_alerts),
            'critical_alerts': len(critical_alerts),
            'high_alerts': len(high_alerts),
            'recent_drifts': drift_summary.get('recent_drifts', 0),
            'most_affected_metric': drift_summary.get('most_affected_metrics', [{}])[0].get('metric', 'None') if drift_summary.get('most_affected_metrics') else 'None',
            'assessment_time': datetime.now().isoformat()
        }
    
    def _generate_recommendations(
        self,
        session_id: str,
        drift_analysis: List[PerformanceDrift],
        risk_assessment: Dict[str, Any]
    ) -> List[str]:
        """推奨事項を生成"""
        
        recommendations = []
        
        # リスクレベルベースの推奨
        risk_level = risk_assessment['risk_level']
        
        if risk_level == 'CRITICAL':
            recommendations.append("IMMEDIATE ACTION: Consider emergency stop")
            recommendations.append("Review all active positions")
            recommendations.append("Investigate root cause of critical alerts")
        
        elif risk_level == 'HIGH':
            recommendations.append("Reduce position sizes")
            recommendations.append("Increase monitoring frequency")
            recommendations.append("Consider partial position closure")
        
        elif risk_level == 'MEDIUM':
            recommendations.append("Monitor performance closely")
            recommendations.append("Review recent strategy changes")
        
        # ドリフトベースの推奨
        if drift_analysis:
            affected_metrics = list(set(d.metric_name for d in drift_analysis))
            recommendations.append(f"Performance drift detected in: {', '.join(affected_metrics)}")
            
            if 'sharpe_ratio' in affected_metrics:
                recommendations.append("Consider re-optimization of risk-return parameters")
            
            if 'max_drawdown' in affected_metrics:
                recommendations.append("Review drawdown management strategy")
        
        # アラートベースの推奨
        if risk_assessment['recent_drifts'] > 3:
            recommendations.append("Multiple recent drifts suggest systematic changes")
            recommendations.append("Consider Walk-Forward re-analysis")
        
        return recommendations[:10]  # 最大10個の推奨事項