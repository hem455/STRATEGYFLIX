"""
監査ログシステム

統計検証プロセスの完全な記録とp-hacking防止機能を提供
全ての試行、パラメータ変更、結果を記録して透明性を保証
"""

import asyncio
import logging
import json
import hashlib
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, field, asdict
from enum import Enum
import uuid
from pathlib import Path
import sqlite3
from contextlib import contextmanager

from ..core.models import (
    Strategy, 
    BacktestResult, 
    ValidationResult,
    Metrics,
    DataSplit
)
from ..core.exceptions import AuditError, DataIntegrityError
from ..core.error_handling import with_error_handling, ErrorSeverity

logger = logging.getLogger(__name__)


class AuditEventType(Enum):
    """監査イベントタイプ"""
    DATA_SPLIT_CREATED = "data_split_created"
    PARAMETER_OPTIMIZATION = "parameter_optimization"
    BACKTEST_EXECUTED = "backtest_executed"
    VALIDATION_PERFORMED = "validation_performed"
    STRATEGY_DEPLOYED = "strategy_deployed"
    PERFORMANCE_MONITORED = "performance_monitored"
    ANOMALY_DETECTED = "anomaly_detected"
    ACCESS_GRANTED = "access_granted"
    ACCESS_DENIED = "access_denied"
    CONFIGURATION_CHANGED = "configuration_changed"
    DATA_ACCESSED = "data_accessed"


class AuditSeverity(Enum):
    """監査重要度"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class AuditEvent:
    """監査イベント"""
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    event_type: AuditEventType = AuditEventType.DATA_ACCESSED
    severity: AuditSeverity = AuditSeverity.MEDIUM
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    strategy_id: Optional[str] = None
    component: str = "unknown"
    action: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
    parameters: Dict[str, Any] = field(default_factory=dict)
    results: Dict[str, Any] = field(default_factory=dict)
    data_hash: Optional[str] = None
    integrity_check: Optional[str] = None
    
    def __post_init__(self):
        """整合性チェック生成"""
        if not self.integrity_check:
            self.integrity_check = self._generate_integrity_hash()
    
    def _generate_integrity_hash(self) -> str:
        """イベントの整合性ハッシュを生成"""
        content = {
            'event_id': self.event_id,
            'timestamp': self.timestamp.isoformat(),
            'event_type': self.event_type.value,
            'component': self.component,
            'action': self.action,
            'parameters': self.parameters,
            'results': self.results
        }
        content_str = json.dumps(content, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(content_str.encode('utf-8')).hexdigest()
    
    def verify_integrity(self) -> bool:
        """整合性を検証"""
        expected_hash = self._generate_integrity_hash()
        return self.integrity_check == expected_hash


@dataclass
class ValidationSession:
    """検証セッション"""
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    ended_at: Optional[datetime] = None
    strategy_id: str = ""
    user_id: Optional[str] = None
    events: List[AuditEvent] = field(default_factory=list)
    total_trials: int = 0
    successful_trials: int = 0
    failed_trials: int = 0
    p_hacking_score: float = 0.0
    session_hash: Optional[str] = None
    
    def end_session(self):
        """セッション終了"""
        self.ended_at = datetime.now(timezone.utc)
        self.session_hash = self._generate_session_hash()
    
    def _generate_session_hash(self) -> str:
        """セッション全体のハッシュを生成"""
        session_data = {
            'session_id': self.session_id,
            'started_at': self.started_at.isoformat(),
            'ended_at': self.ended_at.isoformat() if self.ended_at else None,
            'strategy_id': self.strategy_id,
            'total_trials': self.total_trials,
            'event_hashes': [event.integrity_check for event in self.events]
        }
        session_str = json.dumps(session_data, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(session_str.encode('utf-8')).hexdigest()


class AuditLogger:
    """
    監査ログシステム
    
    統計検証プロセスの完全記録とp-hacking防止機能を提供
    """
    
    def __init__(self, 
                 audit_db_path: Optional[str] = None,
                 max_retention_days: int = 365,
                 enable_real_time_monitoring: bool = True):
        """
        Args:
            audit_db_path: 監査データベースのパス
            max_retention_days: ログ保持期間（日）
            enable_real_time_monitoring: リアルタイム監視の有効化
        """
        self.audit_db_path = audit_db_path or "audit_logs.db"
        self.max_retention_days = max_retention_days
        self.enable_real_time_monitoring = enable_real_time_monitoring
        
        # セッション管理
        self.active_sessions: Dict[str, ValidationSession] = {}
        self.current_session_id: Optional[str] = None
        
        # 統計追跡
        self.trial_counter = 0
        self.p_hacking_indicators = []
        
        # データベース初期化
        self._init_database()
        
        logger.info(f"AuditLogger initialized with database: {self.audit_db_path}")
    
    def _init_database(self):
        """監査データベースを初期化"""
        try:
            with self._get_db_connection() as conn:
                cursor = conn.cursor()
                
                # 監査イベントテーブル
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS audit_events (
                        event_id TEXT PRIMARY KEY,
                        timestamp TEXT NOT NULL,
                        event_type TEXT NOT NULL,
                        severity TEXT NOT NULL,
                        user_id TEXT,
                        session_id TEXT,
                        strategy_id TEXT,
                        component TEXT NOT NULL,
                        action TEXT NOT NULL,
                        details TEXT,
                        parameters TEXT,
                        results TEXT,
                        data_hash TEXT,
                        integrity_check TEXT NOT NULL,
                        created_at TEXT DEFAULT CURRENT_TIMESTAMP
                    )
                """)
                
                # セッションテーブル
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS validation_sessions (
                        session_id TEXT PRIMARY KEY,
                        started_at TEXT NOT NULL,
                        ended_at TEXT,
                        strategy_id TEXT NOT NULL,
                        user_id TEXT,
                        total_trials INTEGER DEFAULT 0,
                        successful_trials INTEGER DEFAULT 0,
                        failed_trials INTEGER DEFAULT 0,
                        p_hacking_score REAL DEFAULT 0.0,
                        session_hash TEXT,
                        created_at TEXT DEFAULT CURRENT_TIMESTAMP
                    )
                """)
                
                # インデックス作成
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_events_timestamp ON audit_events(timestamp)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_events_session ON audit_events(session_id)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_events_strategy ON audit_events(strategy_id)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_sessions_strategy ON validation_sessions(strategy_id)")
                
                conn.commit()
                logger.debug("Audit database initialized successfully")
                
        except Exception as e:
            logger.error(f"Failed to initialize audit database: {e}")
            raise AuditError(f"Database initialization failed: {e}")
    
    @contextmanager
    def _get_db_connection(self):
        """データベース接続を取得"""
        conn = None
        try:
            conn = sqlite3.connect(self.audit_db_path)
            conn.row_factory = sqlite3.Row
            yield conn
        except Exception as e:
            if conn:
                conn.rollback()
            raise AuditError(f"Database connection error: {e}")
        finally:
            if conn:
                conn.close()
    
    @with_error_handling(ErrorSeverity.HIGH)
    def start_validation_session(self, 
                                strategy_id: str, 
                                user_id: Optional[str] = None) -> str:
        """検証セッションを開始"""
        
        session = ValidationSession(
            strategy_id=strategy_id,
            user_id=user_id
        )
        
        self.active_sessions[session.session_id] = session
        self.current_session_id = session.session_id
        
        # 開始イベントを記録
        start_event = AuditEvent(
            event_type=AuditEventType.VALIDATION_PERFORMED,
            severity=AuditSeverity.MEDIUM,
            user_id=user_id,
            session_id=session.session_id,
            strategy_id=strategy_id,
            component="AuditLogger",
            action="session_started",
            details={
                'session_started': True,
                'strategy_id': strategy_id
            }
        )
        
        self._log_event(start_event)
        
        # データベースに保存
        self._save_session_to_db(session)
        
        logger.info(f"Validation session started: {session.session_id} for strategy: {strategy_id}")
        return session.session_id
    
    @with_error_handling(ErrorSeverity.MEDIUM)
    def end_validation_session(self, session_id: Optional[str] = None) -> ValidationSession:
        """検証セッションを終了"""
        
        session_id = session_id or self.current_session_id
        if not session_id or session_id not in self.active_sessions:
            raise AuditError(f"No active session found: {session_id}")
        
        session = self.active_sessions[session_id]
        session.end_session()
        
        # p-hackingスコアを計算
        session.p_hacking_score = self._calculate_p_hacking_score(session)
        
        # 終了イベントを記録
        end_event = AuditEvent(
            event_type=AuditEventType.VALIDATION_PERFORMED,
            severity=AuditSeverity.MEDIUM,
            user_id=session.user_id,
            session_id=session_id,
            strategy_id=session.strategy_id,
            component="AuditLogger",
            action="session_ended",
            details={
                'session_ended': True,
                'total_trials': session.total_trials,
                'p_hacking_score': session.p_hacking_score
            }
        )
        
        self._log_event(end_event)
        
        # データベース更新
        self._update_session_in_db(session)
        
        # アクティブセッションから削除
        completed_session = self.active_sessions.pop(session_id)
        if self.current_session_id == session_id:
            self.current_session_id = None
        
        logger.info(f"Validation session ended: {session_id}, p-hacking score: {session.p_hacking_score:.3f}")
        return completed_session
    
    @with_error_handling(ErrorSeverity.LOW)
    def log_data_split(self, 
                      data_split: DataSplit, 
                      strategy_id: str,
                      user_id: Optional[str] = None):
        """データ分割を記録"""
        
        event = AuditEvent(
            event_type=AuditEventType.DATA_SPLIT_CREATED,
            severity=AuditSeverity.HIGH,
            user_id=user_id,
            session_id=self.current_session_id,
            strategy_id=strategy_id,
            component="DataSplitManager",
            action="data_split_created",
            details={
                'split_type': data_split.split_type.value if hasattr(data_split, 'split_type') else 'unknown',
                'train_start': data_split.train_start.isoformat(),
                'train_end': data_split.train_end.isoformat(),
                'test_start': data_split.test_start.isoformat(),
                'test_end': data_split.test_end.isoformat(),
                'is_locked': data_split.is_locked
            },
            data_hash=self._calculate_data_hash(data_split)
        )
        
        self._log_event(event)
        logger.debug(f"Data split logged for strategy: {strategy_id}")
    
    @with_error_handling(ErrorSeverity.MEDIUM)
    def log_optimization_trial(self, 
                             parameters: Dict[str, Any],
                             result: BacktestResult,
                             strategy_id: str,
                             trial_number: int,
                             user_id: Optional[str] = None):
        """最適化試行を記録"""
        
        self.trial_counter += 1
        
        # 現在のセッションに試行回数を追加
        if self.current_session_id and self.current_session_id in self.active_sessions:
            session = self.active_sessions[self.current_session_id]
            session.total_trials += 1
            if result.metrics.sharpe_ratio > 0:
                session.successful_trials += 1
            else:
                session.failed_trials += 1
        
        event = AuditEvent(
            event_type=AuditEventType.PARAMETER_OPTIMIZATION,
            severity=AuditSeverity.MEDIUM,
            user_id=user_id,
            session_id=self.current_session_id,
            strategy_id=strategy_id,
            component="OptunaOptimizer",
            action="optimization_trial",
            parameters=parameters,
            results={
                'trial_number': trial_number,
                'sharpe_ratio': result.metrics.sharpe_ratio,
                'total_return': result.metrics.total_return,
                'max_drawdown': result.metrics.max_drawdown,
                'trade_count': result.metrics.trade_count
            },
            details={
                'execution_time': result.execution_time,
                'data_period_start': result.data_period.start.isoformat(),
                'data_period_end': result.data_period.end.isoformat()
            }
        )
        
        self._log_event(event)
        
        # p-hacking指標を更新
        self._update_p_hacking_indicators(parameters, result)
    
    @with_error_handling(ErrorSeverity.MEDIUM)
    def log_validation_result(self, 
                            validation_result: ValidationResult,
                            user_id: Optional[str] = None):
        """検証結果を記録"""
        
        event = AuditEvent(
            event_type=AuditEventType.VALIDATION_PERFORMED,
            severity=AuditSeverity.HIGH,
            user_id=user_id,
            session_id=self.current_session_id,
            strategy_id=validation_result.strategy_id,
            component="StatisticalValidator",
            action="validation_completed",
            results={
                'performance_decay': validation_result.performance_decay,
                'p_value': validation_result.p_value,
                'confidence_level': validation_result.confidence_level,
                'is_statistically_significant': validation_result.is_statistically_significant,
                'certification_level': validation_result.certification_level.value,
                'in_sample_sharpe': validation_result.in_sample_metrics.sharpe_ratio,
                'out_of_sample_sharpe': validation_result.out_of_sample_metrics.sharpe_ratio
            },
            details={
                'validation_timestamp': datetime.now(timezone.utc).isoformat()
            }
        )
        
        self._log_event(event)
        logger.info(f"Validation result logged for strategy: {validation_result.strategy_id}")
    
    @with_error_handling(ErrorSeverity.LOW)
    def log_access_event(self, 
                        resource: str, 
                        action: str, 
                        granted: bool,
                        user_id: Optional[str] = None,
                        reason: Optional[str] = None):
        """アクセスイベントを記録"""
        
        event = AuditEvent(
            event_type=AuditEventType.ACCESS_GRANTED if granted else AuditEventType.ACCESS_DENIED,
            severity=AuditSeverity.MEDIUM if granted else AuditSeverity.HIGH,
            user_id=user_id,
            session_id=self.current_session_id,
            component="AccessControl",
            action=action,
            details={
                'resource': resource,
                'granted': granted,
                'reason': reason or 'N/A'
            }
        )
        
        self._log_event(event)
    
    def _log_event(self, event: AuditEvent):
        """イベントをログに記録"""
        
        # 現在のセッションにイベント追加
        if self.current_session_id and self.current_session_id in self.active_sessions:
            self.active_sessions[self.current_session_id].events.append(event)
        
        # データベースに保存
        self._save_event_to_db(event)
        
        # リアルタイム監視
        if self.enable_real_time_monitoring:
            self._check_real_time_anomalies(event)
    
    def _save_event_to_db(self, event: AuditEvent):
        """イベントをデータベースに保存"""
        try:
            with self._get_db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO audit_events 
                    (event_id, timestamp, event_type, severity, user_id, session_id, 
                     strategy_id, component, action, details, parameters, results, 
                     data_hash, integrity_check)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    event.event_id,
                    event.timestamp.isoformat(),
                    event.event_type.value,
                    event.severity.value,
                    event.user_id,
                    event.session_id,
                    event.strategy_id,
                    event.component,
                    event.action,
                    json.dumps(event.details),
                    json.dumps(event.parameters),
                    json.dumps(event.results),
                    event.data_hash,
                    event.integrity_check
                ))
                conn.commit()
                
        except Exception as e:
            logger.error(f"Failed to save audit event to database: {e}")
            raise AuditError(f"Event logging failed: {e}")
    
    def _save_session_to_db(self, session: ValidationSession):
        """セッションをデータベースに保存"""
        try:
            with self._get_db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO validation_sessions 
                    (session_id, started_at, ended_at, strategy_id, user_id, 
                     total_trials, successful_trials, failed_trials, p_hacking_score, session_hash)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    session.session_id,
                    session.started_at.isoformat(),
                    session.ended_at.isoformat() if session.ended_at else None,
                    session.strategy_id,
                    session.user_id,
                    session.total_trials,
                    session.successful_trials,
                    session.failed_trials,
                    session.p_hacking_score,
                    session.session_hash
                ))
                conn.commit()
                
        except Exception as e:
            logger.error(f"Failed to save session to database: {e}")
            raise AuditError(f"Session logging failed: {e}")
    
    def _update_session_in_db(self, session: ValidationSession):
        """セッションをデータベースで更新"""
        try:
            with self._get_db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    UPDATE validation_sessions 
                    SET ended_at = ?, total_trials = ?, successful_trials = ?, 
                        failed_trials = ?, p_hacking_score = ?, session_hash = ?
                    WHERE session_id = ?
                """, (
                    session.ended_at.isoformat() if session.ended_at else None,
                    session.total_trials,
                    session.successful_trials,
                    session.failed_trials,
                    session.p_hacking_score,
                    session.session_hash,
                    session.session_id
                ))
                conn.commit()
                
        except Exception as e:
            logger.error(f"Failed to update session in database: {e}")
            raise AuditError(f"Session update failed: {e}")
    
    def _calculate_data_hash(self, data: Any) -> str:
        """データのハッシュを計算"""
        if hasattr(data, '__dict__'):
            data_dict = asdict(data)
        else:
            data_dict = str(data)
        
        data_str = json.dumps(data_dict, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(data_str.encode('utf-8')).hexdigest()
    
    def _calculate_p_hacking_score(self, session: ValidationSession) -> float:
        """p-hackingスコアを計算"""
        if session.total_trials == 0:
            return 0.0
        
        # 複数の指標を組み合わせてp-hackingリスクを評価
        trial_ratio = session.total_trials / max(session.successful_trials, 1)
        
        # 試行回数が多いほど、成功率が低いほどスコアが高い
        base_score = min(trial_ratio / 10.0, 1.0)
        
        # 異常に多い試行回数の場合は追加ペナルティ
        if session.total_trials > 100:
            base_score += 0.3
        if session.total_trials > 500:
            base_score += 0.5
        
        return min(base_score, 1.0)
    
    def _update_p_hacking_indicators(self, parameters: Dict[str, Any], result: BacktestResult):
        """p-hacking指標を更新"""
        indicator = {
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'parameters': parameters,
            'sharpe_ratio': result.metrics.sharpe_ratio,
            'total_return': result.metrics.total_return
        }
        
        self.p_hacking_indicators.append(indicator)
        
        # 最新100件のみ保持
        if len(self.p_hacking_indicators) > 100:
            self.p_hacking_indicators = self.p_hacking_indicators[-100:]
    
    def _check_real_time_anomalies(self, event: AuditEvent):
        """リアルタイム異常監視"""
        
        # 高頻度アクセスの検出
        if event.event_type == AuditEventType.DATA_ACCESSED:
            # 実装: 短時間での異常アクセス検出
            pass
        
        # 大量試行の検出
        if event.event_type == AuditEventType.PARAMETER_OPTIMIZATION:
            if self.trial_counter > 1000:  # 閾値は設定可能
                logger.warning(f"High number of optimization trials detected: {self.trial_counter}")
    
    def get_audit_summary(self, 
                         strategy_id: Optional[str] = None,
                         start_date: Optional[datetime] = None,
                         end_date: Optional[datetime] = None) -> Dict[str, Any]:
        """監査サマリーを取得"""
        
        try:
            with self._get_db_connection() as conn:
                cursor = conn.cursor()
                
                # 基本クエリ
                where_conditions = []
                params = []
                
                if strategy_id:
                    where_conditions.append("strategy_id = ?")
                    params.append(strategy_id)
                
                if start_date:
                    where_conditions.append("timestamp >= ?")
                    params.append(start_date.isoformat())
                
                if end_date:
                    where_conditions.append("timestamp <= ?")
                    params.append(end_date.isoformat())
                
                where_clause = "WHERE " + " AND ".join(where_conditions) if where_conditions else ""
                
                # イベント統計
                cursor.execute(f"""
                    SELECT event_type, COUNT(*) as count
                    FROM audit_events {where_clause}
                    GROUP BY event_type
                """, params)
                
                event_stats = {row['event_type']: row['count'] for row in cursor.fetchall()}
                
                # セッション統計
                cursor.execute(f"""
                    SELECT 
                        COUNT(*) as total_sessions,
                        AVG(total_trials) as avg_trials,
                        AVG(p_hacking_score) as avg_p_hacking_score,
                        MAX(p_hacking_score) as max_p_hacking_score
                    FROM validation_sessions 
                    {where_clause.replace('timestamp', 'started_at') if where_clause else ''}
                """, params)
                
                session_stats = dict(cursor.fetchone())
                
                return {
                    'event_statistics': event_stats,
                    'session_statistics': session_stats,
                    'query_period': {
                        'start_date': start_date.isoformat() if start_date else None,
                        'end_date': end_date.isoformat() if end_date else None,
                        'strategy_id': strategy_id
                    }
                }
                
        except Exception as e:
            logger.error(f"Failed to generate audit summary: {e}")
            raise AuditError(f"Audit summary generation failed: {e}")
    
    def cleanup_old_logs(self) -> int:
        """古いログをクリーンアップ"""
        cutoff_date = datetime.now(timezone.utc) - timedelta(days=self.max_retention_days)
        
        try:
            with self._get_db_connection() as conn:
                cursor = conn.cursor()
                
                # 古いイベントを削除
                cursor.execute("DELETE FROM audit_events WHERE timestamp < ?", (cutoff_date.isoformat(),))
                deleted_events = cursor.rowcount
                
                # 古いセッションを削除
                cursor.execute("DELETE FROM validation_sessions WHERE started_at < ?", (cutoff_date.isoformat(),))
                deleted_sessions = cursor.rowcount
                
                conn.commit()
                
                total_deleted = deleted_events + deleted_sessions
                logger.info(f"Cleaned up {total_deleted} old audit records (events: {deleted_events}, sessions: {deleted_sessions})")
                
                return total_deleted
                
        except Exception as e:
            logger.error(f"Failed to cleanup old logs: {e}")
            raise AuditError(f"Log cleanup failed: {e}")
    
    def detect_suspicious_access_patterns(self, audit_session_id: Optional[str]) -> bool:
        """
        監査ログから不正なデータアクセスパターンを検出
        
        Args:
            audit_session_id: 監査セッションID
            
        Returns:
            bool: 不正なパターンが検出された場合はFalse、そうでなければTrue
        """
        if not audit_session_id:
            return False
        
        try:
            with self._get_db_connection() as conn:
                cursor = conn.cursor()
                
                # セッション内のデータアクセスイベントを取得
                cursor.execute("""
                    SELECT event_type, action, details, timestamp
                    FROM audit_events 
                    WHERE session_id = ? 
                    AND event_type IN (?, ?, ?)
                    ORDER BY timestamp
                """, (
                    audit_session_id,
                    AuditEventType.DATA_ACCESSED.value,
                    AuditEventType.ACCESS_GRANTED.value,
                    AuditEventType.ACCESS_DENIED.value
                ))
                
                access_events = cursor.fetchall()
                
                if not access_events:
                    return True  # データアクセスなしは問題なし
                
                # 不正パターンの検出
                suspicious_patterns = []
                
                # 1. 頻繁なデータアクセス（短時間での多数アクセス）
                access_times = [datetime.fromisoformat(event[3]) for event in access_events]
                if len(access_times) > 1:
                    time_diffs = [(access_times[i] - access_times[i-1]).total_seconds() 
                                for i in range(1, len(access_times))]
                    
                    # 5分以内に10回以上のアクセスは不正
                    rapid_access = sum(1 for diff in time_diffs if diff < 300)
                    if rapid_access >= 10:
                        suspicious_patterns.append("Rapid data access detected")
                
                # 2. 同じデータへの繰り返しアクセス
                access_details = [json.loads(event[2]) if event[2] else {} for event in access_events]
                resource_access_count = {}
                
                for details in access_details:
                    resource = details.get('resource', 'unknown')
                    resource_access_count[resource] = resource_access_count.get(resource, 0) + 1
                
                # 同じリソースへの過度なアクセス
                for resource, count in resource_access_count.items():
                    if count > 20:  # 20回以上のアクセスは不正
                        suspicious_patterns.append(f"Excessive access to {resource}")
                
                # 3. 不正なアクセス時間（深夜のアクセスなど）
                for event in access_events:
                    access_time = datetime.fromisoformat(event[3])
                    hour = access_time.hour
                    if hour < 6 or hour > 23:  # 深夜のアクセス
                        suspicious_patterns.append("Suspicious access time detected")
                        break
                
                # 4. アクセス拒否の後にアクセス許可
                denied_events = [event for event in access_events if event[1] == 'denied']
                granted_events = [event for event in access_events if event[1] == 'granted']
                
                if denied_events and granted_events:
                    last_denied = max(datetime.fromisoformat(event[3]) for event in denied_events)
                    first_granted_after = min(datetime.fromisoformat(event[3]) for event in granted_events 
                                           if datetime.fromisoformat(event[3]) > last_denied)
                    
                    if (first_granted_after - last_denied).total_seconds() < 60:  # 1分以内
                        suspicious_patterns.append("Access granted shortly after denial")
                
                # 5. 統計的異常検出（アクセスパターンの統計分析）
                if len(access_events) > 10:
                    # アクセス間隔の統計
                    intervals = []
                    for i in range(1, len(access_times)):
                        interval = (access_times[i] - access_times[i-1]).total_seconds()
                        intervals.append(interval)
                    
                    if intervals:
                        import numpy as np
                        mean_interval = np.mean(intervals)
                        std_interval = np.std(intervals)
                        
                        # 異常に短い間隔のアクセス
                        short_intervals = sum(1 for interval in intervals if interval < (mean_interval - 2 * std_interval))
                        if short_intervals > len(intervals) * 0.3:  # 30%以上が異常
                            suspicious_patterns.append("Statistical anomaly in access patterns")
                
                # 不正パターンが検出された場合はFalseを返す
                if suspicious_patterns:
                    logger.warning(f"Suspicious access patterns detected in session {audit_session_id}: {suspicious_patterns}")
                    return False
                
                return True
                
        except Exception as e:
            logger.error(f"Error detecting suspicious access patterns: {e}")
            return False  # エラーの場合は安全側に倒してFalse