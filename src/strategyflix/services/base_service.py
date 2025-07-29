"""
Base service classes for implementing the service layer pattern

This module provides base classes and common functionality for services
to promote consistency and reduce code duplication.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Type, Union
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone

from ..core.exceptions import ServiceError, ValidationError
from ..core.error_handling import (
    with_error_handling,
    ErrorSeverity,
    ErrorResponse,
    ErrorCollector
)
from ..core.validation import ValidationService, ValidationResult

logger = logging.getLogger(__name__)


@dataclass
class ServiceResult:
    """Standard service result wrapper"""
    success: bool
    data: Any = None
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @classmethod
    def success_result(cls, data: Any = None, metadata: Dict[str, Any] = None) -> 'ServiceResult':
        """Create success result"""
        return cls(
            success=True,
            data=data,
            metadata=metadata or {}
        )
    
    @classmethod
    def error_result(
        cls, 
        errors: Union[str, List[str]], 
        warnings: List[str] = None,
        metadata: Dict[str, Any] = None
    ) -> 'ServiceResult':
        """Create error result"""
        if isinstance(errors, str):
            errors = [errors]
            
        return cls(
            success=False,
            errors=errors or [],
            warnings=warnings or [],
            metadata=metadata or {}
        )
    
    def add_warning(self, warning: str) -> None:
        """Add a warning message"""
        self.warnings.append(warning)
    
    def has_warnings(self) -> bool:
        """Check if result has warnings"""
        return bool(self.warnings)


class BaseService(ABC):
    """
    Base class for all services
    
    Provides common functionality like validation, error handling,
    and logging for service layer implementations.
    """
    
    def __init__(self, validation_service: Optional[ValidationService] = None):
        self.validation_service = validation_service or ValidationService()
        self.error_collector = ErrorCollector()
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def _validate_inputs(self, **kwargs) -> ValidationResult:
        """
        Validate service inputs
        
        Override in subclasses to implement specific validation logic
        
        Args:
            **kwargs: Input parameters to validate
            
        Returns:
            ValidationResult: Validation result
        """
        # Default implementation - always valid
        return ValidationResult(is_valid=True, errors=[], warnings=[], info=[])
    
    def _pre_execute(self, **kwargs) -> bool:
        """
        Pre-execution hook
        
        Override in subclasses for setup logic
        
        Args:
            **kwargs: Input parameters
            
        Returns:
            bool: True if execution should continue
        """
        # Validate inputs
        validation_result = self._validate_inputs(**kwargs)
        
        if not validation_result.is_valid:
            for error in validation_result.errors:
                self.error_collector.add_error_message(error)
            return False
        
        # Log warnings
        for warning in validation_result.warnings:
            self.logger.warning(warning)
        
        return True
    
    def _post_execute(self, result: Any, **kwargs) -> Any:
        """
        Post-execution hook
        
        Override in subclasses for cleanup logic
        
        Args:
            result: Execution result
            **kwargs: Input parameters
            
        Returns:
            Any: Processed result
        """
        return result
    
    def _handle_execution_error(self, error: Exception, **kwargs) -> ServiceResult:
        """
        Handle execution errors
        
        Args:
            error: Exception that occurred
            **kwargs: Input parameters
            
        Returns:
            ServiceResult: Error result
        """
        error_message = f"Service execution failed: {str(error)}"
        self.logger.error(error_message)
        
        return ServiceResult.error_result(
            errors=[error_message],
            metadata={'exception_type': type(error).__name__}
        )
    
    @with_error_handling(error_code="SERVICE_EXECUTION_ERROR", severity=ErrorSeverity.HIGH)
    def execute(self, **kwargs) -> ServiceResult:
        """
        Main execution method with error handling
        
        Args:
            **kwargs: Service parameters
            
        Returns:
            ServiceResult: Service execution result
        """
        try:
            # Pre-execution validation and setup
            if not self._pre_execute(**kwargs):
                # Validation failed
                return ServiceResult.error_result(
                    errors=self.error_collector.get_error_messages()
                )
            
            # Execute main logic
            result = self._execute(**kwargs)
            
            # Post-execution processing
            processed_result = self._post_execute(result, **kwargs)
            
            return ServiceResult.success_result(
                data=processed_result,
                metadata=self._get_execution_metadata(**kwargs)
            )
            
        except Exception as e:
            return self._handle_execution_error(e, **kwargs)
        
        finally:
            # Cleanup
            self.error_collector.clear()
    
    @abstractmethod
    def _execute(self, **kwargs) -> Any:
        """
        Main execution logic (implemented by subclasses)
        
        Args:
            **kwargs: Service parameters
            
        Returns:
            Any: Execution result
        """
        pass
    
    def _get_execution_metadata(self, **kwargs) -> Dict[str, Any]:
        """
        Get metadata for execution result
        
        Args:
            **kwargs: Input parameters
            
        Returns:
            Dict[str, Any]: Metadata dictionary
        """
        return {
            'service_name': self.__class__.__name__,
            'execution_time': datetime.now(timezone.utc).isoformat()
        }


class StrategyServiceBase(BaseService):
    """
    Base class for strategy-related services
    
    Provides common functionality for strategy development,
    validation, and management services.
    """
    
    def __init__(self, component_manager, validation_service: Optional[ValidationService] = None):
        super().__init__(validation_service)
        self.component_manager = component_manager
    
    def _validate_strategy_definition(self, strategy_definition: Dict[str, Any]) -> ValidationResult:
        """
        Validate strategy definition
        
        Args:
            strategy_definition: Strategy definition to validate
            
        Returns:
            ValidationResult: Validation result
        """
        result = ValidationResult(is_valid=True, errors=[], warnings=[], info=[])
        
        # Required fields
        required_fields = ['name', 'parameters']
        for field in required_fields:
            if field not in strategy_definition:
                result.add_error(f"Missing required field: {field}")
        
        # Validate name
        if 'name' in strategy_definition:
            name = strategy_definition['name']
            if not isinstance(name, str) or not name.strip():
                result.add_error("Strategy name must be a non-empty string")
        
        # Validate parameters
        if 'parameters' in strategy_definition:
            params = strategy_definition['parameters']
            if not isinstance(params, dict):
                result.add_error("Strategy parameters must be a dictionary")
        
        return result
    
    def _validate_data(self, data) -> ValidationResult:
        """
        Validate market data
        
        Args:
            data: Market data to validate
            
        Returns:
            ValidationResult: Validation result
        """
        return self.validation_service.validate_data(data)
    
    def _get_strategy_execution_metadata(self, strategy_definition: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """
        Get metadata for strategy execution
        
        Args:
            strategy_definition: Strategy definition
            **kwargs: Additional parameters
            
        Returns:
            Dict[str, Any]: Metadata dictionary
        """
        base_metadata = self._get_execution_metadata(**kwargs)
        
        strategy_metadata = {
            'strategy_name': strategy_definition.get('name', 'Unknown'),
            'strategy_parameters': strategy_definition.get('parameters', {}),
            'data_rows': kwargs.get('data_rows', 0),
            'optimization_enabled': kwargs.get('enable_optimization', False)
        }
        
        return {**base_metadata, **strategy_metadata}


class ValidationServiceMixin:
    """
    Mixin for services that need extensive validation capabilities
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._validation_cache: Dict[str, ValidationResult] = {}
        # Ensure logger exists for this mixin
        if not hasattr(self, 'logger'):
            self.logger = logging.getLogger(self.__class__.__name__)
    
    def _cached_validation(
        self, 
        cache_key: str, 
        validation_func: callable, 
        *args, 
        **kwargs
    ) -> ValidationResult:
        """
        Perform validation with caching
        
        Args:
            cache_key: Cache key for validation result
            validation_func: Validation function to call
            *args: Validation function arguments
            **kwargs: Validation function keyword arguments
            
        Returns:
            ValidationResult: Validation result
        """
        if cache_key in self._validation_cache:
            self.logger.debug(f"Using cached validation result for key: {cache_key}")
            return self._validation_cache[cache_key]
        
        result = validation_func(*args, **kwargs)
        self._validation_cache[cache_key] = result
        
        return result
    
    def _clear_validation_cache(self) -> None:
        """Clear validation cache"""
        self._validation_cache.clear()


class ConfigurableService(BaseService):
    """
    Base class for services that require configuration
    """
    
    def __init__(self, config, validation_service: Optional[ValidationService] = None):
        super().__init__(validation_service)
        self.config = config
        self._validate_config()
    
    def _validate_config(self) -> None:
        """Validate service configuration"""
        validation_result = self.validation_service.validate_config(self.config)
        
        if not validation_result.is_valid:
            error_messages = "; ".join(validation_result.errors)
            raise ValidationError(f"Invalid configuration: {error_messages}")
        
        # Log warnings
        for warning in validation_result.warnings:
            self.logger.warning(f"Configuration warning: {warning}")
    
    def _get_config_metadata(self) -> Dict[str, Any]:
        """Get configuration metadata"""
        return {
            'config_type': type(self.config).__name__,
            'config_validated': True
        }


class AsyncServiceBase(BaseService):
    """
    Base class for asynchronous services
    """
    
    def execute(self, **kwargs) -> ServiceResult:
        """
        Override synchronous execute method to prevent accidental usage
        
        Args:
            **kwargs: Service parameters
            
        Returns:
            ServiceResult: Error result indicating async-only usage
        """
        return ServiceResult.error_result(
            errors=["This service only supports asynchronous execution. Use execute_async() instead."],
            metadata={'service_type': 'async_only'}
        )
    
    async def execute_async(self, **kwargs) -> ServiceResult:
        """
        Asynchronous execution method
        
        Args:
            **kwargs: Service parameters
            
        Returns:
            ServiceResult: Service execution result
        """
        try:
            # Pre-execution validation and setup
            if not self._pre_execute(**kwargs):
                return ServiceResult.error_result(
                    errors=self.error_collector.get_error_messages()
                )
            
            # Execute main logic asynchronously
            result = await self._execute_async(**kwargs)
            
            # Post-execution processing
            processed_result = self._post_execute(result, **kwargs)
            
            return ServiceResult.success_result(
                data=processed_result,
                metadata=self._get_execution_metadata(**kwargs)
            )
            
        except Exception as e:
            return self._handle_execution_error(e, **kwargs)
        
        finally:
            self.error_collector.clear()
    
    @abstractmethod
    async def _execute_async(self, **kwargs) -> Any:
        """
        Asynchronous execution logic (implemented by subclasses)
        
        Args:
            **kwargs: Service parameters
            
        Returns:
            Any: Execution result
        """
        pass


class BatchProcessingService(BaseService):
    """
    Base class for services that process items in batches
    """
    
    def __init__(self, batch_size: int = 100, validation_service: Optional[ValidationService] = None):
        super().__init__(validation_service)
        
        # Validate batch_size parameter
        if not isinstance(batch_size, int):
            raise ValueError("batch_size must be an integer")
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        
        self.batch_size = batch_size
    
    def process_batch(self, items: List[Any], **kwargs) -> List[ServiceResult]:
        """
        Process items in batches
        
        Args:
            items: Items to process
            **kwargs: Processing parameters
            
        Returns:
            List[ServiceResult]: Results for each item
        """
        results = []
        
        for i in range(0, len(items), self.batch_size):
            batch = items[i:i + self.batch_size]
            
            self.logger.info(f"Processing batch {i//self.batch_size + 1}/{(len(items) - 1)//self.batch_size + 1}")
            
            try:
                batch_results = self._process_batch(batch, **kwargs)
                results.extend(batch_results)
                
            except Exception as e:
                self.logger.error(f"Batch processing failed: {e}")
                
                # Create error results for all items in failed batch
                error_result = ServiceResult.error_result(f"Batch processing failed: {e}")
                results.extend([error_result] * len(batch))
        
        return results
    
    @abstractmethod
    def _process_batch(self, batch: List[Any], **kwargs) -> List[ServiceResult]:
        """
        Process a single batch of items
        
        Args:
            batch: Batch of items to process
            **kwargs: Processing parameters
            
        Returns:
            List[ServiceResult]: Results for each item in batch
        """
        pass