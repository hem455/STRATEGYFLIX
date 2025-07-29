"""
Centralized metrics calculation service

This module provides unified metrics calculation to eliminate code duplication
across StatisticalValidator, VectorbtEngine, and other components.
"""

from typing import Dict, Optional, Any
import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
import logging
from dataclasses import dataclass
import threading

from .models import Metrics
from .exceptions import CalculationError

logger = logging.getLogger(__name__)

# Constants for handling infinite values
MAX_FINITE_RATIO = 1e6  # Large finite number to represent extreme ratios


@dataclass
class MetricsConfig:
    """Configuration for metrics calculation"""
    risk_free_rate: float = 0.0
    trading_days_per_year: int = 252
    confidence_level: float = 0.95
    min_trades_for_stats: int = 10
    
    
class MetricsCalculator(ABC):
    """Abstract base class for metrics calculators"""
    
    @abstractmethod
    def calculate(self, returns: pd.Series, **kwargs) -> Metrics:
        """Calculate metrics from returns series"""
        pass


class StandardMetricsCalculator(MetricsCalculator):
    """Standard implementation of metrics calculation"""
    
    def __init__(self, config: MetricsConfig = None):
        self.config = config or MetricsConfig()
        
    def calculate(self, returns: pd.Series, trades: Optional[list] = None, **kwargs) -> Metrics:
        """
        Calculate comprehensive performance metrics
        
        Args:
            returns: Returns series (daily returns)
            trades: Optional list of Trade objects
            **kwargs: Additional parameters
            
        Returns:
            Metrics: Calculated performance metrics
            
        Raises:
            CalculationError: If calculation fails
        """
        try:
            if returns.empty:
                return self._create_empty_metrics()
            
            # Remove any infinite or NaN values
            clean_returns = self._clean_returns(returns)
            
            if clean_returns.empty:
                return self._create_empty_metrics()
            
            # Calculate core metrics
            total_return = self._calculate_total_return(clean_returns)
            sharpe_ratio = self._calculate_sharpe_ratio(clean_returns)
            max_drawdown = self._calculate_max_drawdown(clean_returns)
            win_rate = self._calculate_win_rate(clean_returns)
            profit_factor = self._calculate_profit_factor(clean_returns)
            
            # Trade-based metrics
            trade_count = len(trades) if trades is not None else self._estimate_trade_count(clean_returns)
            
            # Statistical significance (placeholder - should be set by validator)
            statistical_significance = kwargs.get('statistical_significance', 0.0)
            
            return Metrics(
                total_return=total_return,
                sharpe_ratio=sharpe_ratio,
                max_drawdown=max_drawdown,
                win_rate=win_rate,
                profit_factor=profit_factor,
                trade_count=trade_count,
                statistical_significance=statistical_significance
            )
            
        except (ValueError, TypeError, ZeroDivisionError) as e:
            logger.error(f"Error calculating metrics: {e}")
            raise CalculationError(f"Failed to calculate metrics: {e}")
        except Exception as e:
            logger.error(f"Unexpected error calculating metrics: {e}")
            raise CalculationError(f"Unexpected error in metrics calculation: {e}")
    
    def calculate_extended_metrics(self, returns: pd.Series, **kwargs) -> Dict[str, float]:
        """
        Calculate extended metrics for detailed analysis
        
        Args:
            returns: Returns series
            **kwargs: Additional parameters
            
        Returns:
            Dict[str, float]: Extended metrics dictionary
        """
        try:
            clean_returns = self._clean_returns(returns)
            
            if clean_returns.empty:
                return {}
            
            extended = {
                'annual_return': self._calculate_annual_return(clean_returns),
                'annual_volatility': self._calculate_annual_volatility(clean_returns),
                'calmar_ratio': self._calculate_calmar_ratio(clean_returns),
                'sortino_ratio': self._calculate_sortino_ratio(clean_returns),
                'skewness': clean_returns.skew(),
                'kurtosis': clean_returns.kurtosis(),
                'value_at_risk_95': self._calculate_var(clean_returns, 0.05),
                'expected_shortfall_95': self._calculate_expected_shortfall(clean_returns, 0.05),
                'max_consecutive_losses': self._calculate_max_consecutive_losses(clean_returns),
                'average_win': self._calculate_average_win(clean_returns),
                'average_loss': self._calculate_average_loss(clean_returns),
                'largest_win': clean_returns.max(),
                'largest_loss': clean_returns.min(),
                'volatility': clean_returns.std(),
                'downside_deviation': self._calculate_downside_deviation(clean_returns)
            }
            
            return extended
            
        except (ValueError, TypeError, ZeroDivisionError) as e:
            logger.error(f"Error calculating extended metrics: {e}")
            return {}
        except Exception as e:
            logger.error(f"Unexpected error calculating extended metrics: {e}")
            raise CalculationError(f"Unexpected error in extended metrics calculation: {e}")
    
    def _clean_returns(self, returns: pd.Series, threshold: float = 1.0) -> pd.Series:
        """
        Clean returns series by removing invalid values
        
        Args:
            returns: Returns series to clean
            threshold: Maximum absolute return value to allow (default: 1.0 for 100%)
            
        Returns:
            pd.Series: Cleaned returns series
        """
        # Remove infinite values
        clean = returns.replace([np.inf, -np.inf], np.nan)
        
        # Remove NaN values
        clean = clean.dropna()
        
        # Remove extremely large values (likely errors)
        # Filter returns exceeding the threshold
        clean = clean[(clean > -threshold) & (clean < threshold)]
        
        return clean
    
    def _create_empty_metrics(self) -> Metrics:
        """Create metrics object with zero values"""
        return Metrics(
            total_return=0.0,
            sharpe_ratio=0.0,
            max_drawdown=0.0,
            win_rate=0.0,
            profit_factor=1.0,
            trade_count=0,
            statistical_significance=0.0
        )
    
    def _calculate_total_return(self, returns: pd.Series) -> float:
        """Calculate total return"""
        return (1 + returns).prod() - 1
    
    def _calculate_annual_return(self, returns: pd.Series) -> float:
        """Calculate annualized return"""
        total_return = self._calculate_total_return(returns)
        years = len(returns) / self.config.trading_days_per_year
        
        if years <= 0:
            return 0.0
        
        return (1 + total_return) ** (1 / years) - 1
    
    def _calculate_annual_volatility(self, returns: pd.Series) -> float:
        """Calculate annualized volatility"""
        return returns.std() * np.sqrt(self.config.trading_days_per_year)
    
    def _calculate_sharpe_ratio(self, returns: pd.Series) -> float:
        """Calculate Sharpe ratio"""
        excess_returns = returns - self.config.risk_free_rate / self.config.trading_days_per_year
        
        if excess_returns.std() == 0:
            return 0.0
        
        return excess_returns.mean() / excess_returns.std() * np.sqrt(self.config.trading_days_per_year)
    
    def _calculate_sortino_ratio(self, returns: pd.Series) -> float:
        """Calculate Sortino ratio"""
        excess_returns = returns - self.config.risk_free_rate / self.config.trading_days_per_year
        downside_std = self._calculate_downside_deviation(returns)
        
        if downside_std == 0:
            return 0.0
        
        return excess_returns.mean() / downside_std * np.sqrt(self.config.trading_days_per_year)
    
    def _calculate_max_drawdown(self, returns: pd.Series) -> float:
        """Calculate maximum drawdown"""
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        return abs(drawdown.min())
    
    def _calculate_calmar_ratio(self, returns: pd.Series) -> float:
        """Calculate Calmar ratio"""
        annual_return = self._calculate_annual_return(returns)
        max_drawdown = self._calculate_max_drawdown(returns)
        
        if max_drawdown == 0:
            return MAX_FINITE_RATIO if annual_return > 0 else 0.0
        
        return annual_return / max_drawdown
    
    def _calculate_win_rate(self, returns: pd.Series) -> float:
        """Calculate win rate (percentage of positive returns)"""
        if len(returns) == 0:
            return 0.0
        
        return (returns > 0).sum() / len(returns)
    
    def _calculate_profit_factor(self, returns: pd.Series) -> float:
        """Calculate profit factor"""
        gains = returns[returns > 0].sum()
        losses = abs(returns[returns < 0].sum())
        
        if losses == 0:
            return MAX_FINITE_RATIO if gains > 0 else 1.0
        
        return gains / losses
    
    def _calculate_var(self, returns: pd.Series, confidence_level: float) -> float:
        """Calculate Value at Risk"""
        return returns.quantile(confidence_level)
    
    def _calculate_expected_shortfall(self, returns: pd.Series, confidence_level: float) -> float:
        """Calculate Expected Shortfall (Conditional VaR)"""
        var = self._calculate_var(returns, confidence_level)
        return returns[returns <= var].mean()
    
    def _calculate_downside_deviation(self, returns: pd.Series) -> float:
        """Calculate downside deviation"""
        downside_returns = returns[returns < 0]
        return downside_returns.std()
    
    def _calculate_max_consecutive_losses(self, returns: pd.Series) -> int:
        """Calculate maximum consecutive losses"""
        losses = (returns < 0).astype(int)
        max_consecutive = 0
        current_consecutive = 0
        
        for loss in losses:
            if loss:
                current_consecutive += 1
                max_consecutive = max(max_consecutive, current_consecutive)
            else:
                current_consecutive = 0
        
        return max_consecutive
    
    def _calculate_average_win(self, returns: pd.Series) -> float:
        """Calculate average winning return"""
        wins = returns[returns > 0]
        return wins.mean() if len(wins) > 0 else 0.0
    
    def _calculate_average_loss(self, returns: pd.Series) -> float:
        """Calculate average losing return"""
        losses = returns[returns < 0]
        return losses.mean() if len(losses) > 0 else 0.0
    
    def _estimate_trade_count(self, returns: pd.Series) -> int:
        """Estimate trade count from returns (when trade data not available)"""
        # Simple heuristic: count non-zero returns as trades
        return (returns != 0).sum()


class MetricsService:
    """
    High-level service for metrics calculation with caching and validation
    """
    
    def __init__(self, calculator: MetricsCalculator = None, config: MetricsConfig = None):
        self.calculator = calculator or StandardMetricsCalculator(config)
        self.config = config or MetricsConfig()
        self._cache: Dict[str, Any] = {}
        
    def calculate_metrics(
        self, 
        returns: pd.Series, 
        trades: Optional[list] = None,
        cache_key: Optional[str] = None,
        **kwargs
    ) -> Metrics:
        """
        Calculate metrics with optional caching
        
        Args:
            returns: Returns series
            trades: Optional trade list
            cache_key: Optional cache key for caching results
            **kwargs: Additional parameters
            
        Returns:
            Metrics: Calculated metrics
        """
        # Check cache first
        if cache_key and cache_key in self._cache:
            logger.debug(f"Returning cached metrics for key: {cache_key}")
            return self._cache[cache_key]
        
        # Validate inputs
        self._validate_returns(returns)
        
        # Calculate metrics
        metrics = self.calculator.calculate(returns, trades, **kwargs)
        
        # Cache if requested
        if cache_key:
            self._cache[cache_key] = metrics
            logger.debug(f"Cached metrics for key: {cache_key}")
        
        return metrics
    
    def calculate_extended_metrics(
        self, 
        returns: pd.Series,
        cache_key: Optional[str] = None,
        **kwargs
    ) -> Dict[str, float]:
        """Calculate extended metrics with optional caching"""
        
        # Check cache first
        extended_cache_key = f"{cache_key}_extended" if cache_key else None
        if extended_cache_key and extended_cache_key in self._cache:
            return self._cache[extended_cache_key]
        
        # Validate inputs
        self._validate_returns(returns)
        
        # Calculate extended metrics
        if hasattr(self.calculator, 'calculate_extended_metrics'):
            extended = self.calculator.calculate_extended_metrics(returns, **kwargs)
        else:
            extended = {}
        
        # Cache if requested
        if extended_cache_key:
            self._cache[extended_cache_key] = extended
        
        return extended
    
    def compare_metrics(self, metrics1: Metrics, metrics2: Metrics) -> Dict[str, float]:
        """
        Compare two metrics objects
        
        Args:
            metrics1: First metrics object
            metrics2: Second metrics object
            
        Returns:
            Dict[str, float]: Comparison results
        """
        return {
            'return_ratio': metrics1.total_return / max(abs(metrics2.total_return), 0.001),
            'sharpe_ratio_diff': metrics1.sharpe_ratio - metrics2.sharpe_ratio,
            'drawdown_ratio': metrics1.max_drawdown / max(metrics2.max_drawdown, 0.001),
            'win_rate_diff': metrics1.win_rate - metrics2.win_rate,
            'profit_factor_ratio': metrics1.profit_factor / max(metrics2.profit_factor, 0.001)
        }
    
    def _validate_returns(self, returns: pd.Series) -> None:
        """Validate returns series"""
        if not isinstance(returns, pd.Series):
            raise CalculationError("Returns must be a pandas Series")
        
        if len(returns) == 0:
            logger.warning("Empty returns series provided")
            return
        
        # Check for all NaN or infinite values
        if returns.isna().all():
            raise CalculationError("Returns series contains only NaN values")
        
        if np.isinf(returns).all():
            raise CalculationError("Returns series contains only infinite values")
        
        # Warn about potential issues
        nan_count = returns.isna().sum()
        if nan_count > 0:
            logger.warning(f"Returns series contains {nan_count} NaN values")
        
        inf_count = np.isinf(returns).sum()
        if inf_count > 0:
            logger.warning(f"Returns series contains {inf_count} infinite values")
    
    def clear_cache(self) -> None:
        """Clear metrics cache"""
        self._cache.clear()
        logger.info("Metrics cache cleared")
    
    def get_cache_info(self) -> Dict[str, Any]:
        """Get cache information"""
        return {
            'cache_size': len(self._cache),
            'cache_keys': list(self._cache.keys())
        }


# Global metrics service instance
_metrics_service: Optional[MetricsService] = None
_metrics_service_lock = threading.Lock()


def get_metrics_service(config: MetricsConfig = None) -> MetricsService:
    """Get or create global metrics service instance"""
    global _metrics_service
    
    if _metrics_service is None:
        with _metrics_service_lock:
            if _metrics_service is None:
                _metrics_service = MetricsService(config=config)
    
    return _metrics_service


def calculate_metrics(
    returns: pd.Series, 
    trades: Optional[list] = None, 
    config: MetricsConfig = None,
    **kwargs
) -> Metrics:
    """
    Convenience function for calculating metrics
    
    Args:
        returns: Returns series
        trades: Optional trade list
        config: Optional configuration
        **kwargs: Additional parameters
        
    Returns:
        Metrics: Calculated metrics
    """
    service = get_metrics_service(config)
    return service.calculate_metrics(returns, trades, **kwargs)