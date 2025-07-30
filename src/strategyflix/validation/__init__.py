"""
Validation package for StrategyFlix

This package contains modules for statistical validation, audit logging, and quality management.
"""

from .audit_logger import AuditLogger
from .statistical_validator import StatisticalValidator
from .quality_manager import QualityManager
from .benchmark_comparator import BenchmarkComparator
from .quality_report_generator import QualityReportGenerator
from .superiority_analyzer import SuperiorityAnalyzer

__all__ = [
    'AuditLogger',
    'StatisticalValidator',
    'QualityManager',
    'BenchmarkComparator',
    'QualityReportGenerator',
    'SuperiorityAnalyzer'
]
