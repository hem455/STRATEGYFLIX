class StrategyFlixError(Exception):
    """Base exception for all StrategyFlix errors"""
    pass


class StatisticalValidationError(StrategyFlixError):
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


class TradingExecutionError(StrategyFlixError):
    """取引実行時のエラー"""
    pass


class StatisticalAnomalyError(TradingExecutionError):
    """統計的異常検知時のエラー"""
    pass


class RiskLimitExceededError(TradingExecutionError):
    """リスク限度超過エラー"""
    pass


class DataIntegrityError(StrategyFlixError):
    """データ整合性エラー"""
    pass


class ConfigurationError(StrategyFlixError):
    """設定エラー"""
    pass