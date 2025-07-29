class StrategyFlixError(Exception):
    """Base exception for all StrategyFlix errors"""
    pass


# ============================================================================
# 検証関連エラー
# ============================================================================

class ValidationError(StrategyFlixError):
    """検証処理でのエラー"""
    pass


class QualityAssuranceError(ValidationError):
    """品質保証処理でのエラー"""
    pass


class StatisticalValidationError(ValidationError):
    """統計検証プロセスでのエラー"""
    pass


class DataSnoopingError(StatisticalValidationError):
    """データスヌーピング検出時のエラー"""
    pass


class InsufficientSampleSizeError(StatisticalValidationError):
    """統計的に不十分なサンプルサイズエラー"""
    pass


class PerformanceDecayError(StatisticalValidationError):
    """許容範囲を超えるパフォーマンス劣化エラー"""
    pass


# ============================================================================
# データ関連エラー
# ============================================================================

class DataError(StrategyFlixError):
    """データ処理でのエラー（読み込み、変換、処理など）"""
    pass


class DataIntegrityError(DataError):
    """データ整合性エラー（破損、不整合、検証失敗など）"""
    pass


class DataFormatError(DataError):
    """データ形式エラー（フォーマット不正、エンコーディング問題など）"""
    pass


class DataAvailabilityError(DataError):
    """データ可用性エラー（データ不足、アクセス不可など）"""
    pass


class DatabaseError(DataError):
    """データベースエラー"""
    pass


# ============================================================================
# 計算・処理関連エラー
# ============================================================================

class ProcessingError(StrategyFlixError):
    """一般的な処理エラー"""
    pass


class CalculationError(ProcessingError):
    """数値計算処理でのエラー（オーバーフロー、ゼロ除算、収束失敗など）"""
    pass


class AlgorithmError(ProcessingError):
    """アルゴリズム実行時のエラー（パラメータ不正、実行失敗など）"""
    pass


# ============================================================================
# サービス関連エラー
# ============================================================================

class ServiceError(StrategyFlixError):
    """サービス処理でのエラー"""
    pass


class StrategyMigrationError(ServiceError):
    """戦略移行処理でのエラー"""
    pass


class AuditError(StrategyFlixError):
    """監査処理でのエラー"""
    pass


# ============================================================================
# 運用関連エラー
# ============================================================================

class MonitoringError(StrategyFlixError):
    """監視処理でのエラー"""
    pass


class AlertError(MonitoringError):
    """アラート処理でのエラー"""
    pass


class DeploymentError(StrategyFlixError):
    """デプロイメント処理でのエラー"""
    pass


class ConfigurationError(StrategyFlixError):
    """設定エラー"""
    pass


class ConnectionError(StrategyFlixError):
    """接続エラー"""
    pass


# ============================================================================
# 取引関連エラー
# ============================================================================

class TradingExecutionError(StrategyFlixError):
    """取引実行時のエラー"""
    pass


class StatisticalAnomalyError(TradingExecutionError):
    """統計的異常検知時のエラー"""
    pass


class RiskLimitExceededError(TradingExecutionError):
    """リスク限度超過エラー"""
    pass


class OrderExecutionError(TradingExecutionError):
    """注文実行エラー（注文失敗、部分約定、拒否など）"""
    pass


class MarketDataError(TradingExecutionError):
    """市場データエラー（データ遅延、不正確、欠損など）"""
    pass