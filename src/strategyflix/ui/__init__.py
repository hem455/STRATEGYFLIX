"""
STRATEGYFLIX UI Package

Netflix風の統計結果表示UIを提供するパッケージ
"""

from .statistical_dashboard import StatisticalDashboard, NETFLIX_COLORS, CERTIFICATION_COLORS
from .dashboard_components import DashboardComponents, PerformanceDecayVisualizer
from .app import StrategyflixApp, create_app

__all__ = [
    'StatisticalDashboard',
    'DashboardComponents', 
    'PerformanceDecayVisualizer',
    'StrategyflixApp',
    'create_app',
    'NETFLIX_COLORS',
    'CERTIFICATION_COLORS'
]