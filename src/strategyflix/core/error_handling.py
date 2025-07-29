"""
Centralized error handling utilities

This module provides unified error handling patterns, decorators,
and utilities to ensure consistent error management across the system.
"""

import functools
import logging
import signal
import threading
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Type, Union
from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from .exceptions import (
    StrategyFlixError,
    ValidationError,
    CalculationError,
    DataError,
    MonitoringError,
    DeploymentError
)

logger = logging.getLogger(__name__)


class CircuitBreakerOpenError(StrategyFlixError):
    """Exception raised when circuit breaker is in OPEN state"""
    pass


class ErrorSeverity(Enum):
    """Error severity levels"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class ErrorContext:
    """Context information for errors"""
    function_name: str
    module_name: str
    timestamp: datetime
    severity: ErrorSeverity
    user_data: Dict[str, Any]
    stack_trace: Optional[str] = None


@dataclass
class ErrorResponse:
    """Standardized error response"""
    success: bool
    error_code: str
    error_message: str
    details: Optional[Dict[str, Any]] = None
    context: Optional[ErrorContext] = None
    retry_possible: bool = False
    
    @classmethod
    def success_response(cls, data: Any = None) -> 'ErrorResponse':
        """Create success response"""
        return cls(
            success=True,
            error_code="",
            error_message="",
            details={"data": data} if data is not None else None
        )
    
    @classmethod
    def error_response(
        cls,
        error_code: str,
        error_message: str,
        details: Optional[Dict[str, Any]] = None,
        context: Optional[ErrorContext] = None,
        retry_possible: bool = False
    ) -> 'ErrorResponse':
        """Create error response"""
        return cls(
            success=False,
            error_code=error_code,
            error_message=error_message,
            details=details,
            context=context,
            retry_possible=retry_possible
        )


class CircuitBreaker:
    """
    Circuit breaker pattern implementation for external service calls
    """
    
    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: int = 60,
        expected_exception: Type[Exception] = Exception
    ):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.expected_exception = expected_exception
        
        self.failure_count = 0
        self.last_failure_time: Optional[float] = None
        self.state = "CLOSED"  # CLOSED, OPEN, HALF_OPEN
        self._lock = threading.Lock()
    
    def __call__(self, func: Callable) -> Callable:
        """Decorator to apply circuit breaker"""
        
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            with self._lock:
                if self.state == "OPEN":
                    if self._should_attempt_reset():
                        self.state = "HALF_OPEN"
                        logger.info(f"Circuit breaker HALF_OPEN for {func.__name__}")
                    else:
                        raise CircuitBreakerOpenError(f"Circuit breaker OPEN for {func.__name__}")
            
            try:
                result = func(*args, **kwargs)
                self._on_success()
                return result
                
            except self.expected_exception as e:
                self._on_failure()
                raise e
        
        return wrapper
    
    def _should_attempt_reset(self) -> bool:
        """Check if should attempt to reset circuit breaker"""
        return (
            self.last_failure_time is not None and
            time.time() - self.last_failure_time >= self.recovery_timeout
        )
    
    def _on_success(self) -> None:
        """Handle successful call"""
        with self._lock:
            self.failure_count = 0
            self.state = "CLOSED"
    
    def _on_failure(self) -> None:
        """Handle failed call"""
        with self._lock:
            self.failure_count += 1
            self.last_failure_time = time.time()
            
            if self.failure_count >= self.failure_threshold:
                self.state = "OPEN"
                logger.warning(f"Circuit breaker OPEN - failure threshold reached")


def with_error_handling(
    error_code: str = "UNKNOWN_ERROR",
    severity: ErrorSeverity = ErrorSeverity.MEDIUM,
    default_return: Any = None,
    log_errors: bool = True,
    reraise: bool = True,
    capture_context: bool = True
) -> Callable:
    """
    Decorator for standardized error handling
    
    Args:
        error_code: Error code for categorization
        severity: Error severity level
        default_return: Default return value on error
        log_errors: Whether to log errors
        reraise: Whether to reraise exceptions
        capture_context: Whether to capture error context
        
    Returns:
        Callable: Decorated function
    """
    
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.time()
            
            try:
                result = func(*args, **kwargs)
                
                # Log successful execution time
                execution_time = time.time() - start_time
                if execution_time > 1.0:  # Log slow operations
                    logger.info(f"{func.__name__} completed in {execution_time:.2f}s")
                
                return result
                
            except Exception as e:
                execution_time = time.time() - start_time
                
                # Create error context
                context = None
                if capture_context:
                    context = ErrorContext(
                        function_name=func.__name__,
                        module_name=func.__module__,
                        timestamp=datetime.now(),
                        severity=severity,
                        user_data={
                            'args': str(args)[:200],  # Truncate long args
                            'kwargs': str(kwargs)[:200],
                            'execution_time': execution_time
                        },
                        stack_trace=traceback.format_exc() if severity in [ErrorSeverity.HIGH, ErrorSeverity.CRITICAL] else None
                    )
                
                # Log error
                if log_errors:
                    log_level = {
                        ErrorSeverity.LOW: logging.INFO,
                        ErrorSeverity.MEDIUM: logging.WARNING,
                        ErrorSeverity.HIGH: logging.ERROR,
                        ErrorSeverity.CRITICAL: logging.CRITICAL
                    }[severity]
                    
                    logger.log(
                        log_level,
                        f"Error in {func.__name__}: {str(e)} (Code: {error_code})"
                    )
                    
                    if context and context.stack_trace:
                        logger.log(log_level, f"Stack trace:\n{context.stack_trace}")
                
                # Handle based on reraise setting
                if reraise:
                    # Wrap in appropriate exception type
                    if isinstance(e, StrategyFlixError):
                        raise e
                    else:
                        # Map to appropriate exception type based on error code
                        exception_mapping = {
                            "VALIDATION_ERROR": ValidationError,
                            "CALCULATION_ERROR": CalculationError,
                            "DATA_ERROR": DataError,
                            "MONITORING_ERROR": MonitoringError,
                            "DEPLOYMENT_ERROR": DeploymentError
                        }
                        
                        exception_class = exception_mapping.get(error_code, StrategyFlixError)
                        raise exception_class(f"{error_code}: {str(e)}") from e
                else:
                    return default_return
        
        return wrapper
    
    return decorator


def with_retry(
    max_attempts: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: tuple = (Exception,),
    error_code: str = "RETRY_ERROR"
) -> Callable:
    """
    Decorator for retry logic with exponential backoff
    
    Args:
        max_attempts: Maximum number of attempts
        delay: Initial delay between attempts
        backoff: Backoff multiplier
        exceptions: Exceptions to retry on
        error_code: Error code for final failure
        
    Returns:
        Callable: Decorated function
    """
    
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            current_delay = delay
            
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                    
                except exceptions as e:
                    last_exception = e
                    
                    if attempt == max_attempts - 1:
                        # Final attempt failed
                        logger.error(
                            f"Function {func.__name__} failed after {max_attempts} attempts. "
                            f"Last error: {str(e)}"
                        )
                        raise StrategyFlixError(f"{error_code}: {str(e)}") from e
                    
                    # Log retry attempt
                    logger.warning(
                        f"Attempt {attempt + 1}/{max_attempts} failed for {func.__name__}: {str(e)}. "
                        f"Retrying in {current_delay:.1f}s"
                    )
                    
                    time.sleep(current_delay)
                    current_delay *= backoff
                
                except Exception as e:
                    # Non-retryable exception
                    logger.error(f"Non-retryable exception in {func.__name__}: {str(e)}")
                    raise
        
        return wrapper
    
    return decorator


def with_timeout(timeout_seconds: float, error_code: str = "TIMEOUT_ERROR") -> Callable:
    """
    Decorator for operation timeout
    
    Args:
        timeout_seconds: Timeout in seconds
        error_code: Error code for timeout
        
    Returns:
        Callable: Decorated function
    """
    
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            
            def timeout_handler(signum, frame):
                raise TimeoutError(f"Function {func.__name__} timed out after {timeout_seconds}s")
            
            # Set timeout - round up to nearest second to avoid zero values
            timeout_seconds_int = max(1, int(timeout_seconds + 0.5))
            signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(timeout_seconds_int)
            
            try:
                result = func(*args, **kwargs)
                signal.alarm(0)  # Clear alarm
                return result
            
            except TimeoutError as e:
                logger.error(f"Timeout error: {str(e)}")
                raise StrategyFlixError(f"{error_code}: {str(e)}") from e
            
            finally:
                signal.alarm(0)  # Ensure alarm is cleared
        
        return wrapper
    
    return decorator


class ErrorCollector:
    """
    Utility for collecting multiple errors before raising
    """
    
    def __init__(self, raise_on_first: bool = False):
        self.errors: List[Exception] = []
        self.raise_on_first = raise_on_first
    
    def add_error(self, error: Exception) -> None:
        """Add an error to the collection"""
        self.errors.append(error)
        
        if self.raise_on_first:
            raise error
    
    def add_error_message(self, message: str, error_type: Type[Exception] = StrategyFlixError) -> None:
        """Add an error message to the collection"""
        self.add_error(error_type(message))
    
    def has_errors(self) -> bool:
        """Check if there are any errors"""
        return bool(self.errors)
    
    def get_error_count(self) -> int:
        """Get number of errors"""
        return len(self.errors)
    
    def get_error_messages(self) -> List[str]:
        """Get all error messages"""
        return [str(error) for error in self.errors]
    
    def raise_if_errors(self, error_message: str = "Multiple errors occurred") -> None:
        """Raise exception if there are any errors"""
        if self.has_errors():
            if len(self.errors) == 1:
                raise self.errors[0]
            else:
                error_details = "; ".join(self.get_error_messages())
                raise StrategyFlixError(f"{error_message}: {error_details}")
    
    def clear(self) -> None:
        """Clear all errors"""
        self.errors.clear()


class PerformanceTracker:
    """
    Track performance metrics for functions
    """
    
    def __init__(self):
        self.metrics: Dict[str, List[float]] = {}
    
    def __call__(self, func: Callable) -> Callable:
        """Decorator to track function performance"""
        
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.time()
            
            try:
                result = func(*args, **kwargs)
                execution_time = time.time() - start_time
                
                # Store performance metric
                func_name = f"{func.__module__}.{func.__name__}"
                if func_name not in self.metrics:
                    self.metrics[func_name] = []
                
                self.metrics[func_name].append(execution_time)
                
                # Keep only last 100 measurements
                if len(self.metrics[func_name]) > 100:
                    self.metrics[func_name] = self.metrics[func_name][-100:]
                
                return result
                
            except Exception as e:
                execution_time = time.time() - start_time
                logger.warning(f"Function {func.__name__} failed after {execution_time:.3f}s: {str(e)}")
                raise
        
        return wrapper
    
    def get_stats(self, func_name: str) -> Optional[Dict[str, float]]:
        """Get performance statistics for a function"""
        if func_name not in self.metrics:
            return None
        
        times = self.metrics[func_name]
        
        return {
            'count': len(times),
            'avg_time': sum(times) / len(times),
            'min_time': min(times),
            'max_time': max(times),
            'total_time': sum(times)
        }
    
    def get_all_stats(self) -> Dict[str, Dict[str, float]]:
        """Get performance statistics for all functions"""
        stats = {}
        for func_name in self.metrics.keys():
            stat = self.get_stats(func_name)
            if stat is not None:
                stats[func_name] = stat
        return stats


# Global instances
performance_tracker = PerformanceTracker()


def safe_execute(
    func: Callable,
    *args,
    error_code: str = "SAFE_EXECUTE_ERROR",
    default_return: Any = None,
    log_errors: bool = True,
    **kwargs
) -> ErrorResponse:
    """
    Safely execute a function and return standardized response
    
    Args:
        func: Function to execute
        *args: Function arguments
        error_code: Error code for failures
        default_return: Default return value on error
        log_errors: Whether to log errors
        **kwargs: Function keyword arguments
        
    Returns:
        ErrorResponse: Standardized response
    """
    try:
        result = func(*args, **kwargs)
        return ErrorResponse.success_response(result)
        
    except Exception as e:
        if log_errors:
            logger.error(f"Safe execution failed: {str(e)}")
        
        return ErrorResponse.error_response(
            error_code=error_code,
            error_message=str(e),
            details={'default_return': default_return}
        )


def handle_async_errors(
    error_handler: Optional[Callable[[Exception], None]] = None
) -> Callable:
    """
    Decorator for handling errors in async operations
    
    Args:
        error_handler: Optional custom error handler
        
    Returns:
        Callable: Decorated function
    """
    
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            try:
                return await func(*args, **kwargs)
            except Exception as e:
                logger.error(f"Async error in {func.__name__}: {str(e)}")
                
                if error_handler:
                    error_handler(e)
                else:
                    # Default handling - log and reraise
                    raise
        
        return wrapper
    
    return decorator


# Common error handling decorators with predefined settings
validation_error_handler = functools.partial(
    with_error_handling,
    error_code="VALIDATION_ERROR",
    severity=ErrorSeverity.HIGH
)

calculation_error_handler = functools.partial(
    with_error_handling,
    error_code="CALCULATION_ERROR",
    severity=ErrorSeverity.HIGH
)

data_error_handler = functools.partial(
    with_error_handling,
    error_code="DATA_ERROR",
    severity=ErrorSeverity.MEDIUM
)

monitoring_error_handler = functools.partial(
    with_error_handling,
    error_code="MONITORING_ERROR",
    severity=ErrorSeverity.HIGH
)

# Common retry decorators
database_retry = functools.partial(
    with_retry,
    max_attempts=3,
    delay=1.0,
    exceptions=(ConnectionError, TimeoutError),
    error_code="DATABASE_RETRY_ERROR"
)

api_retry = functools.partial(
    with_retry,
    max_attempts=5,
    delay=0.5,
    backoff=1.5,
    exceptions=(ConnectionError, TimeoutError),
    error_code="API_RETRY_ERROR"
)