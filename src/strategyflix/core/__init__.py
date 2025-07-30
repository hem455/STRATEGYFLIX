"""
Core package for StrategyFlix

This package contains core modules for configuration, exceptions, models, and interfaces.
"""

from .config import StatisticalConfig
from .exceptions import (
    DataSnoopingError,
    InsufficientSampleSizeError,
    DataIntegrityError,
    ValidationError,
    StrategyError
)
from .models import (
    DataSplit,
    SplitType,
    AccessRequest,
    Metrics,
    DateRange,
    ValidationStatus
)
from .interfaces import (
    IDataProvider,
    IDataSplitter,
    IValidator
)
from .error_handling import (
    ErrorSeverity,
    CoreValidationResult,
    with_error_handling
)
from .validation import ValidationResult
from .metrics import MetricsCalculator

__all__ = [
    'StatisticalConfig',
    'DataSnoopingError',
    'InsufficientSampleSizeError', 
    'DataIntegrityError',
    'ValidationError',
    'StrategyError',
    'DataSplit',
    'SplitType',
    'AccessRequest',
    'Metrics',
    'DateRange',
    'ValidationStatus',
    'IDataProvider',
    'IDataSplitter',
    'IValidator',
    'ErrorSeverity',
    'CoreValidationResult',
    'with_error_handling',
    'ValidationResult',
    'MetricsCalculator'
]
