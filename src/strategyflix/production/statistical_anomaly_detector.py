"""
統計的異常検知エンジン

Z-score監視、ボラティリティ監視、相関破綻検知による
統計的異常の検出とフェイルセーフ機能を提供
"""

import asyncio
import logging
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Callable, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum
import scipy.stats as stats
from arch import arch_model
import warnings
# 特定の警告カテゴリのみを抑制
warnings.filterwarnings('ignore', category=UserWarning, module='arch')
warnings.filterwarnings('ignore', category=RuntimeWarning, module='numpy')
warnings.filterwarnings('ignore', category=FutureWarning, module='pandas')

from ..core.exceptions import (
    StatisticalAnomalyError,
    RiskLimitExceededError,
    TradingExecutionError
)
from ..core.error_handling import with_error_handling, ErrorSeverity
from ..core.models import Metrics, StatisticalAlert, PerformanceDrift

logger = logging.getLogger(__name__)


class AnomalyType(Enum):
    """異常タイプ"""
    Z_SCORE_OUTLIER = "z_score_outlier"
    VOLATILITY_SPIKE = "volatility_spike"
    CORRELATION_BREAKDOWN = "correlation_breakdown"
    DRAWDOWN_EXCESSIVE = "drawdown_excessive"
    CONFIDENCE_INTERVAL_BREACH = "confidence_interval_breach"
    PERFORMANCE_DRIFT = "performance_drift"


class AnomalySeverity(Enum):
    """異常深刻度"""
    WARNING = "warning"
    ATTENTION = "attention"
    DANGER = "danger"
    CRITICAL = "critical"


@dataclass
class StatisticalAnomalyConfig:
    """統計的異常検知設定"""
    
    # Z-score監視設定
    z_score_warning_threshold: float = 2.0
    z_score_danger_threshold: float = 2.5
    z_score_critical_threshold: float = 3.0
    z_score_window_size: int = 100
    
    # ボラティリティ監視設定
    volatility_warning_multiplier: float = 1.5
    volatility_danger_multiplier: float = 2.0
    volatility_critical_multiplier: float = 3.0
    garch_model_order: Tuple[int, int] = (1, 1)
    volatility_lookback_days: int = 30
    
    # 相関監視設定
    correlation_warning_threshold: float = 0.3
    correlation_danger_threshold: float = 0.5
    correlation_critical_threshold: float = 0.7
    correlation_lookback_days: int = 60
    
    # ドローダウン監視設定
    max_drawdown_warning: float = 0.05  # 5%
    max_drawdown_danger: float = 0.10   # 10%
    max_drawdown_critical: float = 0.15 # 15%
    
    # 信頼区間監視設定
    confidence_level: float = 0.95
    confidence_interval_breach_threshold: int = 3  # 連続回数
    
    # Performance Drift監視設定
    drift_warning_threshold: float = 0.15  # 15%
    drift_danger_threshold: float = 0.25   # 25%
    drift_critical_threshold: float = 0.40 # 40%
    
    # 監視頻度設定
    monitoring_interval_seconds: float = 10.0
    data_update_interval_seconds: float = 1.0
    
    # アクション設定
    auto_emergency_stop: bool = True
    auto_position_close: bool = True
    notification_enabled: bool = True


@dataclass
class AnomalyDetectionResult:
    """異常検知結果"""
    anomaly_type: AnomalyType
    severity: AnomalySeverity
    value: float
    threshold: float
    description: str
    timestamp: datetime
    strategy_id: Optional[str] = None
    symbol: Optional[str] = None
    additional_data: Dict[str, Any] = field(default_factory=dict)


@dataclass 
class MonitoringMetrics:
    """監視メトリクス"""
    last_update: datetime
    total_anomalies_detected: int = 0
    z_score_anomalies: int = 0
    volatility_anomalies: int = 0
    correlation_anomalies: int = 0
    emergency_stops_triggered: int = 0
    position_closes_triggered: int = 0
    
    # 現在の統計値
    current_z_score: Optional[float] = None
    current_volatility: Optional[float] = None
    current_correlation: Optional[float] = None
    current_drawdown: Optional[float] = None


class StatisticalAnomalyDetector:
    """
    統計的異常検知エンジン
    
    複数の統計手法を組み合わせた包括的な異常検知システム
    """
    
    def __init__(self, config: StatisticalAnomalyConfig):
        self.config = config
        self.is_monitoring = False
        self.metrics = MonitoringMetrics(last_update=datetime.now())
        
        # データストレージ
        self.returns_data: List[float] = []
        self.price_data: List[float] = []
        self.benchmark_returns: List[float] = []
        self.historical_correlations: List[float] = []
        
        # 統計モデル
        self.garch_model: Optional[Any] = None
        self.baseline_stats: Optional[Dict[str, float]] = None
        
        # イベントハンドラー
        self.anomaly_handlers: Dict[AnomalyType, List[Callable]] = {
            anomaly_type: [] for anomaly_type in AnomalyType
        }
        self.emergency_handlers: List[Callable] = []
        
        # 監視タスク
        self.monitoring_task: Optional[asyncio.Task] = None
        
        # 状態管理
        self.emergency_stopped = False
        self.positions_closed = False
        self.consecutive_breaches = 0
        
        logger.info("StatisticalAnomalyDetector initialized")
    
    @with_error_handling(error_code="ANOMALY_START_ERROR", severity=ErrorSeverity.HIGH)
    async def start_monitoring(self) -> None:
        """統計的異常監視を開始"""
        
        if self.is_monitoring:
            logger.warning("Anomaly monitoring is already running")
            return
        
        logger.info("Starting statistical anomaly monitoring")
        
        try:
            # ベースライン統計を計算
            await self._initialize_baseline_stats()
            
            # 監視タスクを開始
            self.monitoring_task = asyncio.create_task(self._monitoring_loop())
            
            self.is_monitoring = True
            logger.info("Statistical anomaly monitoring started")
            
        except Exception as e:
            logger.error(f"Failed to start anomaly monitoring: {e}")
            raise StatisticalAnomalyError(f"Monitoring start failed: {e}")
    
    async def stop_monitoring(self) -> None:
        """統計的異常監視を停止"""
        
        if not self.is_monitoring:
            logger.warning("Anomaly monitoring is not running")
            return
        
        logger.info("Stopping statistical anomaly monitoring")
        
        self.is_monitoring = False
        
        if self.monitoring_task:
            self.monitoring_task.cancel()
            try:
                await self.monitoring_task
            except asyncio.CancelledError:
                pass
        
        logger.info("Statistical anomaly monitoring stopped")
    
    async def _initialize_baseline_stats(self) -> None:
        """ベースライン統計を初期化"""
        
        if len(self.returns_data) < 30:
            logger.warning("Insufficient data for baseline statistics")
            # デフォルト値を設定
            self.baseline_stats = {
                'mean_return': 0.0,
                'std_return': 0.01,
                'mean_volatility': 0.02,
                'baseline_correlation': 0.0
            }
            return
        
        returns_array = np.array(self.returns_data[-100:])
        
        # ベンチマークデータの長さを確認し、適切にアライメント
        benchmark_length = len(self.benchmark_returns)
        returns_length = len(returns_array)
        
        # 相関計算用のデータを準備
        if benchmark_length >= returns_length:
            # ベンチマークデータが十分にある場合
            benchmark_array = np.array(self.benchmark_returns[-returns_length:])
            # 両配列の長さを同じにする
            min_length = min(len(returns_array), len(benchmark_array))
            aligned_returns = returns_array[-min_length:]
            aligned_benchmark = benchmark_array[-min_length:]
            
            # 相関を計算
            if min_length > 1:
                correlation_matrix = np.corrcoef(aligned_returns, aligned_benchmark)
                baseline_correlation = correlation_matrix[0, 1] if not np.isnan(correlation_matrix[0, 1]) else 0.0
            else:
                baseline_correlation = 0.0
        else:
            # ベンチマークデータが不足している場合
            baseline_correlation = 0.0
        
        self.baseline_stats = {
            'mean_return': np.mean(returns_array),
            'std_return': np.std(returns_array),
            'mean_volatility': np.std(returns_array),
            'baseline_correlation': baseline_correlation
        }
        
        logger.info(f"Baseline statistics initialized: {self.baseline_stats}")
    
    async def _monitoring_loop(self) -> None:
        """監視メインループ"""
        
        while self.is_monitoring:
            try:
                # 異常検知を実行
                anomalies = await self._detect_all_anomalies()
                
                # 異常が検出された場合の処理
                if anomalies:
                    await self._handle_detected_anomalies(anomalies)
                
                # メトリクス更新
                self.metrics.last_update = datetime.now()
                
                # 次の監視まで待機
                await asyncio.sleep(self.config.monitoring_interval_seconds)
                
            except Exception as e:
                logger.error(f"Error in monitoring loop: {e}")
                await asyncio.sleep(1.0)  # エラー時は短い間隔で再試行
    
    async def _detect_all_anomalies(self) -> List[AnomalyDetectionResult]:
        """全ての異常検知を実行"""
        
        anomalies = []
        
        # データが不十分な場合はスキップ
        if len(self.returns_data) < 10:
            return anomalies
        
        try:
            # Z-score異常検知
            z_score_anomalies = await self._detect_z_score_anomalies()
            anomalies.extend(z_score_anomalies)
            
            # ボラティリティ異常検知
            volatility_anomalies = await self._detect_volatility_anomalies()
            anomalies.extend(volatility_anomalies)
            
            # 相関破綻検知
            correlation_anomalies = await self._detect_correlation_anomalies()
            anomalies.extend(correlation_anomalies)
            
            # ドローダウン監視
            drawdown_anomalies = await self._detect_drawdown_anomalies()
            anomalies.extend(drawdown_anomalies)
            
            # 信頼区間逸脱検知
            confidence_anomalies = await self._detect_confidence_interval_breaches()
            anomalies.extend(confidence_anomalies)
            
        except Exception as e:
            logger.error(f"Error in anomaly detection: {e}")
        
        return anomalies
    
    async def _detect_z_score_anomalies(self) -> List[AnomalyDetectionResult]:
        """Z-score異常検知"""
        
        anomalies = []
        
        if len(self.returns_data) < self.config.z_score_window_size:
            return anomalies
        
        try:
            # 最新の収益率データを取得
            recent_returns = np.array(self.returns_data[-self.config.z_score_window_size:])
            
            # Z-scoreを計算
            mean_return = np.mean(recent_returns[:-1])  # 最新値を除いた平均
            std_return = np.std(recent_returns[:-1])    # 最新値を除いた標準偏差
            
            if std_return == 0:
                return anomalies
            
            latest_return = recent_returns[-1]
            z_score = abs((latest_return - mean_return) / std_return)
            
            # 現在のZ-scoreを記録
            self.metrics.current_z_score = z_score
            
            # 異常判定
            severity = None
            threshold = None
            
            if z_score >= self.config.z_score_critical_threshold:
                severity = AnomalySeverity.CRITICAL
                threshold = self.config.z_score_critical_threshold
            elif z_score >= self.config.z_score_danger_threshold:
                severity = AnomalySeverity.DANGER
                threshold = self.config.z_score_danger_threshold  
            elif z_score >= self.config.z_score_warning_threshold:
                severity = AnomalySeverity.WARNING
                threshold = self.config.z_score_warning_threshold
            
            if severity:
                anomaly = AnomalyDetectionResult(
                    anomaly_type=AnomalyType.Z_SCORE_OUTLIER,
                    severity=severity,
                    value=z_score,
                    threshold=threshold,
                    description=f"Z-score outlier detected: {z_score:.3f} (threshold: {threshold})",
                    timestamp=datetime.now(),
                    additional_data={
                        'latest_return': latest_return,
                        'mean_return': mean_return,
                        'std_return': std_return
                    }
                )
                anomalies.append(anomaly)
                self.metrics.z_score_anomalies += 1
                
                logger.warning(f"Z-score anomaly: {z_score:.3f} > {threshold}")
        
        except Exception as e:
            logger.error(f"Error in Z-score detection: {e}")
        
        return anomalies
    
    async def _detect_volatility_anomalies(self) -> List[AnomalyDetectionResult]:
        """ボラティリティ異常検知（GARCH予測）"""
        
        anomalies = []
        
        lookback_size = self.config.volatility_lookback_days
        if len(self.returns_data) < lookback_size:
            return anomalies
        
        try:
            # 最新のリターンデータを取得
            recent_returns = np.array(self.returns_data[-lookback_size:]) * 100  # パーセント変換
            
            # GARCHモデルによるボラティリティ予測
            try:
                garch_model = arch_model(
                    recent_returns[:-1], 
                    vol='Garch', 
                    p=self.config.garch_model_order[0], 
                    q=self.config.garch_model_order[1]
                )
                
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    garch_fitted = garch_model.fit(disp='off')
                
                # 次期ボラティリティ予測
                forecast = garch_fitted.forecast(horizon=1)
                predicted_volatility = np.sqrt(forecast.variance.iloc[-1, 0]) / 100
                
            except Exception as garch_error:
                logger.warning(f"GARCH model failed, using rolling volatility: {garch_error}")
                # フォールバック: ローリングボラティリティ
                predicted_volatility = np.std(recent_returns[-30:]) / 100 if len(recent_returns) >= 30 else 0.02
            
            # 実際のボラティリティ（最新10期間）
            actual_volatility = np.std(recent_returns[-10:]) / 100 if len(recent_returns) >= 10 else 0.0
            
            # 現在のボラティリティを記録
            self.metrics.current_volatility = actual_volatility
            
            # ボラティリティ比率
            if predicted_volatility > 0:
                volatility_ratio = actual_volatility / predicted_volatility
            else:
                return anomalies
            
            # 異常判定
            severity = None
            threshold = None
            
            if volatility_ratio >= self.config.volatility_critical_multiplier:
                severity = AnomalySeverity.CRITICAL
                threshold = self.config.volatility_critical_multiplier
            elif volatility_ratio >= self.config.volatility_danger_multiplier:
                severity = AnomalySeverity.DANGER
                threshold = self.config.volatility_danger_multiplier
            elif volatility_ratio >= self.config.volatility_warning_multiplier:
                severity = AnomalySeverity.WARNING
                threshold = self.config.volatility_warning_multiplier
            
            if severity:
                anomaly = AnomalyDetectionResult(
                    anomaly_type=AnomalyType.VOLATILITY_SPIKE,
                    severity=severity,
                    value=volatility_ratio,
                    threshold=threshold,
                    description=f"Volatility spike detected: {volatility_ratio:.2f}x expected (threshold: {threshold}x)",
                    timestamp=datetime.now(),
                    additional_data={
                        'actual_volatility': actual_volatility,
                        'predicted_volatility': predicted_volatility,
                        'volatility_ratio': volatility_ratio
                    }
                )
                anomalies.append(anomaly)
                self.metrics.volatility_anomalies += 1
                
                logger.warning(f"Volatility anomaly: {volatility_ratio:.2f}x > {threshold}x")
        
        except Exception as e:
            logger.error(f"Error in volatility detection: {e}")
        
        return anomalies
    
    async def _detect_correlation_anomalies(self) -> List[AnomalyDetectionResult]:
        """相関破綻検知"""
        
        anomalies = []
        
        lookback_size = self.config.correlation_lookback_days
        if (len(self.returns_data) < lookback_size or 
            len(self.benchmark_returns) < lookback_size):
            return anomalies
        
        try:
            # 最新のリターンデータを取得
            strategy_returns = np.array(self.returns_data[-lookback_size:])
            benchmark_returns = np.array(self.benchmark_returns[-lookback_size:])
            
            # ベースライン相関（過去データ）
            baseline_correlation = self.baseline_stats.get('baseline_correlation', 0.0)
            
            # 現在の相関（最新30期間）
            recent_strategy = strategy_returns[-30:]
            recent_benchmark = benchmark_returns[-30:]
            
            if len(recent_strategy) >= 10 and len(recent_benchmark) >= 10:
                current_correlation = np.corrcoef(recent_strategy, recent_benchmark)[0, 1]
                
                # NaNの場合は0とする
                if np.isnan(current_correlation):
                    current_correlation = 0.0
                
                # 現在の相関を記録
                self.metrics.current_correlation = current_correlation
                
                # 相関変化を計算
                correlation_change = abs(current_correlation - baseline_correlation)
                
                # 異常判定
                severity = None
                threshold = None
                
                if correlation_change >= self.config.correlation_critical_threshold:
                    severity = AnomalySeverity.CRITICAL
                    threshold = self.config.correlation_critical_threshold
                elif correlation_change >= self.config.correlation_danger_threshold:
                    severity = AnomalySeverity.DANGER
                    threshold = self.config.correlation_danger_threshold
                elif correlation_change >= self.config.correlation_warning_threshold:
                    severity = AnomalySeverity.WARNING
                    threshold = self.config.correlation_warning_threshold
                
                if severity:
                    anomaly = AnomalyDetectionResult(
                        anomaly_type=AnomalyType.CORRELATION_BREAKDOWN,
                        severity=severity,
                        value=correlation_change,
                        threshold=threshold,
                        description=f"Correlation breakdown detected: change of {correlation_change:.3f} (threshold: {threshold})",
                        timestamp=datetime.now(),
                        additional_data={
                            'current_correlation': current_correlation,
                            'baseline_correlation': baseline_correlation,
                            'correlation_change': correlation_change
                        }
                    )
                    anomalies.append(anomaly)
                    self.metrics.correlation_anomalies += 1
                    
                    logger.warning(f"Correlation anomaly: change {correlation_change:.3f} > {threshold}")
        
        except Exception as e:
            logger.error(f"Error in correlation detection: {e}")
        
        return anomalies
    
    async def _detect_drawdown_anomalies(self) -> List[AnomalyDetectionResult]:
        """ドローダウン異常検知"""
        
        anomalies = []
        
        if len(self.price_data) < 10:
            return anomalies
        
        try:
            # 累積リターンを計算
            prices = np.array(self.price_data)
            cumulative_returns = prices / prices[0] - 1
            
            # 最大ドローダウンを計算
            running_max = np.maximum.accumulate(cumulative_returns)
            drawdown = (cumulative_returns - running_max)
            max_drawdown = abs(np.min(drawdown))
            
            # 現在のドローダウンを記録
            self.metrics.current_drawdown = max_drawdown
            
            # 異常判定
            severity = None
            threshold = None
            
            if max_drawdown >= self.config.max_drawdown_critical:
                severity = AnomalySeverity.CRITICAL
                threshold = self.config.max_drawdown_critical
            elif max_drawdown >= self.config.max_drawdown_danger:
                severity = AnomalySeverity.DANGER
                threshold = self.config.max_drawdown_danger
            elif max_drawdown >= self.config.max_drawdown_warning:
                severity = AnomalySeverity.WARNING
                threshold = self.config.max_drawdown_warning
            
            if severity:
                anomaly = AnomalyDetectionResult(
                    anomaly_type=AnomalyType.DRAWDOWN_EXCESSIVE,
                    severity=severity,
                    value=max_drawdown,
                    threshold=threshold,
                    description=f"Excessive drawdown detected: {max_drawdown:.1%} (threshold: {threshold:.1%})",
                    timestamp=datetime.now(),
                    additional_data={
                        'max_drawdown': max_drawdown,
                        'current_return': cumulative_returns[-1]
                    }
                )
                anomalies.append(anomaly)
                
                logger.warning(f"Drawdown anomaly: {max_drawdown:.1%} > {threshold:.1%}")
        
        except Exception as e:
            logger.error(f"Error in drawdown detection: {e}")
        
        return anomalies
    
    async def _detect_confidence_interval_breaches(self) -> List[AnomalyDetectionResult]:
        """信頼区間逸脱検知"""
        
        anomalies = []
        
        if len(self.returns_data) < 30:
            return anomalies
        
        try:
            recent_returns = np.array(self.returns_data[-30:])
            latest_return = recent_returns[-1]
            
            # 信頼区間を計算
            mean_return = np.mean(recent_returns[:-1])
            std_return = np.std(recent_returns[:-1])
            
            # t分布による信頼区間
            t_stat = stats.t.ppf((1 + self.config.confidence_level) / 2, len(recent_returns) - 2)
            margin_of_error = t_stat * std_return
            
            lower_bound = mean_return - margin_of_error
            upper_bound = mean_return + margin_of_error
            
            # 信頼区間逸脱チェック
            if latest_return < lower_bound or latest_return > upper_bound:
                self.consecutive_breaches += 1
            else:
                self.consecutive_breaches = 0
            
            # 連続逸脱の判定
            if self.consecutive_breaches >= self.config.confidence_interval_breach_threshold:
                
                severity = AnomalySeverity.DANGER if self.consecutive_breaches >= 5 else AnomalySeverity.WARNING
                
                anomaly = AnomalyDetectionResult(
                    anomaly_type=AnomalyType.CONFIDENCE_INTERVAL_BREACH,
                    severity=severity,
                    value=self.consecutive_breaches,
                    threshold=self.config.confidence_interval_breach_threshold,
                    description=f"Confidence interval breach: {self.consecutive_breaches} consecutive violations",
                    timestamp=datetime.now(),
                    additional_data={
                        'latest_return': latest_return,
                        'lower_bound': lower_bound,
                        'upper_bound': upper_bound,
                        'consecutive_breaches': self.consecutive_breaches
                    }
                )
                anomalies.append(anomaly)
                
                logger.warning(f"Confidence interval breach: {self.consecutive_breaches} consecutive")
        
        except Exception as e:
            logger.error(f"Error in confidence interval detection: {e}")
        
        return anomalies
    
    async def _handle_detected_anomalies(self, anomalies: List[AnomalyDetectionResult]) -> None:
        """検出された異常の処理"""
        
        try:
            # 深刻度別の処理
            critical_anomalies = [a for a in anomalies if a.severity == AnomalySeverity.CRITICAL]
            danger_anomalies = [a for a in anomalies if a.severity == AnomalySeverity.DANGER]
            
            # 緊急停止判定
            if critical_anomalies and self.config.auto_emergency_stop and not self.emergency_stopped:
                await self._trigger_emergency_stop(critical_anomalies)
            
            # ポジションクローズ判定
            elif danger_anomalies and self.config.auto_position_close and not self.positions_closed:
                await self._trigger_position_close(danger_anomalies)
            
            # 個別の異常ハンドラーを呼び出し
            for anomaly in anomalies:
                await self._call_anomaly_handlers(anomaly)
            
            # メトリクス更新
            self.metrics.total_anomalies_detected += len(anomalies)
            
        except Exception as e:
            logger.error(f"Error handling anomalies: {e}")
    
    async def _trigger_emergency_stop(self, anomalies: List[AnomalyDetectionResult]) -> None:
        """緊急停止をトリガー"""
        
        if self.emergency_stopped:
            return
        
        logger.critical("EMERGENCY STOP TRIGGERED by statistical anomalies")
        
        self.emergency_stopped = True
        self.metrics.emergency_stops_triggered += 1
        
        # 緊急停止ハンドラーを呼び出し
        for handler in self.emergency_handlers:
            try:
                if asyncio.iscoroutinefunction(handler):
                    await handler(anomalies)
                else:
                    handler(anomalies)
            except Exception as e:
                logger.error(f"Error in emergency handler: {e}")
        
        # 異常レポートを生成
        anomaly_descriptions = [a.description for a in anomalies]
        logger.critical(f"Emergency stop reasons: {'; '.join(anomaly_descriptions)}")
    
    async def _trigger_position_close(self, anomalies: List[AnomalyDetectionResult]) -> None:
        """ポジションクローズをトリガー"""
        
        if self.positions_closed:
            return
        
        logger.warning("POSITION CLOSE TRIGGERED by statistical anomalies")
        
        self.positions_closed = True
        self.metrics.position_closes_triggered += 1
        
        # ポジションクローズの実装は具体的なトレーディングエンジンに依存
        # ここではログ記録のみ
        anomaly_descriptions = [a.description for a in anomalies]
        logger.warning(f"Position close reasons: {'; '.join(anomaly_descriptions)}")
    
    async def _call_anomaly_handlers(self, anomaly: AnomalyDetectionResult) -> None:
        """個別異常ハンドラーを呼び出し"""
        
        handlers = self.anomaly_handlers.get(anomaly.anomaly_type, [])
        
        for handler in handlers:
            try:
                if asyncio.iscoroutinefunction(handler):
                    await handler(anomaly)
                else:
                    handler(anomaly)
            except Exception as e:
                logger.error(f"Error in anomaly handler: {e}")
    
    # パブリック API
    
    def add_return_data(self, return_value: float) -> None:
        """リターンデータを追加"""
        self.returns_data.append(return_value)
        
        # ロールングウィンドウ: 常に最新500項目を維持
        if len(self.returns_data) > 500:
            self.returns_data = self.returns_data[-500:]
    
    def add_price_data(self, price: float) -> None:
        """価格データを追加"""
        self.price_data.append(price)
        
        # ロールングウィンドウ: 常に最新500項目を維持
        if len(self.price_data) > 500:
            self.price_data = self.price_data[-500:]
    
    def add_benchmark_return(self, benchmark_return: float) -> None:
        """ベンチマークリターンを追加"""
        self.benchmark_returns.append(benchmark_return)
        
        # ロールングウィンドウ: 常に最新500項目を維持
        if len(self.benchmark_returns) > 500:
            self.benchmark_returns = self.benchmark_returns[-500:]
    
    def add_anomaly_handler(self, anomaly_type: AnomalyType, handler: Callable) -> None:
        """異常ハンドラーを追加"""
        self.anomaly_handlers[anomaly_type].append(handler)
        logger.info(f"Added handler for {anomaly_type.value}")
    
    def add_emergency_handler(self, handler: Callable) -> None:
        """緊急停止ハンドラーを追加"""
        self.emergency_handlers.append(handler)
        logger.info("Added emergency stop handler")
    
    def get_current_metrics(self) -> MonitoringMetrics:
        """現在の監視メトリクスを取得"""
        return self.metrics
    
    def get_status(self) -> Dict[str, Any]:
        """システム状態を取得"""
        return {
            'is_monitoring': self.is_monitoring,
            'emergency_stopped': self.emergency_stopped,
            'positions_closed': self.positions_closed,
            'consecutive_breaches': self.consecutive_breaches,
            'data_points': {
                'returns': len(self.returns_data),
                'prices': len(self.price_data),
                'benchmark_returns': len(self.benchmark_returns)
            },
            'metrics': {
                'total_anomalies': self.metrics.total_anomalies_detected,
                'z_score_anomalies': self.metrics.z_score_anomalies,
                'volatility_anomalies': self.metrics.volatility_anomalies,
                'correlation_anomalies': self.metrics.correlation_anomalies,
                'emergency_stops': self.metrics.emergency_stops_triggered,
                'position_closes': self.metrics.position_closes_triggered,
                'current_z_score': self.metrics.current_z_score,
                'current_volatility': self.metrics.current_volatility,
                'current_correlation': self.metrics.current_correlation,
                'current_drawdown': self.metrics.current_drawdown
            },
            'baseline_stats': self.baseline_stats
        }
    
    def reset_emergency_state(self) -> None:
        """緊急状態をリセット"""
        self.emergency_stopped = False
        self.positions_closed = False
        self.consecutive_breaches = 0
        logger.info("Emergency state reset")
    
    async def force_emergency_stop(self, reason: str) -> None:
        """強制緊急停止"""
        logger.critical(f"FORCED EMERGENCY STOP: {reason}")
        
        dummy_anomaly = AnomalyDetectionResult(
            anomaly_type=AnomalyType.PERFORMANCE_DRIFT,
            severity=AnomalySeverity.CRITICAL,
            value=999.0,
            threshold=1.0,
            description=f"Forced emergency stop: {reason}",
            timestamp=datetime.now()
        )
        
        await self._trigger_emergency_stop([dummy_anomaly])