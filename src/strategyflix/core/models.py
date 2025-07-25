from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
import pandas as pd


class SplitType(Enum):
    HOLD_OUT = "hold_out"
    WALK_FORWARD = "walk_forward"
    TIME_SERIES_SPLIT = "time_series_split"


class ValidationStatus(Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


class CertificationLevel(Enum):
    GOLD = "gold"      # 全検定クリア、本番稼働推奨
    SILVER = "silver"  # 基本検定クリア、要注意監視
    BRONZE = "bronze"  # 一部検定のみ、研究継続推奨
    RED = "red"        # 統計的に無意味、稼働禁止


class WarningLevel(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class AlertType(Enum):
    PERFORMANCE_DRIFT = "performance_drift"
    STATISTICAL_ANOMALY = "statistical_anomaly"
    RISK_LIMIT_EXCEEDED = "risk_limit_exceeded"
    DATA_SNOOPING_DETECTED = "data_snooping_detected"


class Severity(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class DateRange:
    start: datetime
    end: datetime


@dataclass
class DataSplit:
    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime
    split_type: SplitType
    is_locked: bool = False


@dataclass
class Metrics:
    total_return: float
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    profit_factor: float
    trade_count: int
    statistical_significance: float


@dataclass
class PerformanceDecay:
    decay_percentage: float
    is_acceptable: bool
    warning_level: WarningLevel


@dataclass
class ValidationResult:
    strategy_id: str
    in_sample_metrics: Metrics
    out_of_sample_metrics: Metrics
    performance_decay: float
    p_value: float
    confidence_level: float
    is_statistically_significant: bool
    certification_level: CertificationLevel


@dataclass
class Strategy:
    id: str
    name: str
    parameters: Dict[str, Any]
    validation_status: ValidationStatus
    certification_level: CertificationLevel
    created_at: datetime
    last_validated_at: Optional[datetime] = None


@dataclass
class Trade:
    id: str
    strategy_id: str
    symbol: str
    side: str  # "buy" or "sell"
    quantity: float
    price: float
    timestamp: datetime
    pnl: Optional[float] = None


@dataclass
class BacktestResult:
    strategy_id: str
    returns: pd.Series
    trades: List[Trade]
    metrics: Metrics
    execution_time: float
    data_period: DateRange


@dataclass
class StatisticalAlert:
    alert_type: AlertType
    severity: Severity
    message: str
    strategy_id: str
    triggered_at: datetime
    metrics: Dict[str, float]


@dataclass
class PerformanceDrift:
    strategy_id: str
    expected_return: float
    actual_return: float
    drift_magnitude: float
    is_significant: bool
    detected_at: datetime


@dataclass
class AccessRequest:
    user_id: str
    requested_data: str
    split_id: str
    timestamp: datetime
    purpose: str