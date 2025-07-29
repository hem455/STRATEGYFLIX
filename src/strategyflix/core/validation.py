"""
Centralized validation utilities

This module provides unified validation logic to eliminate duplication
across configuration, data, and parameter validation.
"""

from typing import Any, Dict, List, Optional, Callable, Union, Type, get_origin, get_args
import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
import logging
from dataclasses import dataclass
from datetime import datetime
import re
import hashlib
import json

from .exceptions import ValidationError, ConfigurationError

logger = logging.getLogger(__name__)


@dataclass
class ValidationRule:
    """A single validation rule"""
    name: str
    validator: Callable[[Any], bool]
    error_message: str
    severity: str = 'error'  # 'error', 'warning', 'info'


@dataclass
class ValidationResult:
    """Result of validation"""
    is_valid: bool
    errors: List[str]
    warnings: List[str]
    info: List[str]
    
    def add_error(self, message: str) -> None:
        """Add error message"""
        self.errors.append(message)
        self.is_valid = False
    
    def add_warning(self, message: str) -> None:
        """Add warning message"""
        self.warnings.append(message)
    
    def add_info(self, message: str) -> None:
        """Add info message"""
        self.info.append(message)
    
    def has_issues(self) -> bool:
        """Check if there are any issues"""
        return bool(self.errors or self.warnings)
    
    def summary(self) -> str:
        """Get validation summary"""
        parts = []
        if self.errors:
            parts.append(f"Errors: {len(self.errors)}")
        if self.warnings:
            parts.append(f"Warnings: {len(self.warnings)}")
        if self.info:
            parts.append(f"Info: {len(self.info)}")
        
        return f"Validation {'PASSED' if self.is_valid else 'FAILED'} - {', '.join(parts) if parts else 'No issues'}"


class BaseValidator(ABC):
    """Abstract base class for validators"""
    
    def __init__(self):
        self.rules: List[ValidationRule] = []
        self._setup_rules()
    
    @abstractmethod
    def _setup_rules(self) -> None:
        """Setup validation rules (implemented by subclasses)"""
        pass
    
    def add_rule(self, rule: ValidationRule) -> None:
        """Add a validation rule"""
        self.rules.append(rule)
    
    def validate(self, value: Any) -> ValidationResult:
        """
        Validate a value against all rules
        
        Args:
            value: Value to validate
            
        Returns:
            ValidationResult: Validation result
        """
        result = ValidationResult(is_valid=True, errors=[], warnings=[], info=[])
        
        for rule in self.rules:
            try:
                if not rule.validator(value):
                    if rule.severity == 'error':
                        result.add_error(f"{rule.name}: {rule.error_message}")
                    elif rule.severity == 'warning':
                        result.add_warning(f"{rule.name}: {rule.error_message}")
                    else:
                        result.add_info(f"{rule.name}: {rule.error_message}")
                        
            except Exception as e:
                result.add_error(f"{rule.name}: Validation failed - {e}")
        
        return result


class ConfigValidator(BaseValidator):
    """Validator for configuration objects"""
    
    def _setup_rules(self) -> None:
        """Setup configuration validation rules"""
        
        # Required attributes rule
        self.add_rule(ValidationRule(
            name="required_attrs",
            validator=lambda config: self._check_required_attributes(config),
            error_message="Missing required configuration attributes"
        ))
        
        # Database configuration rule
        self.add_rule(ValidationRule(
            name="database_config",
            validator=lambda config: self._check_database_config(config),
            error_message="Invalid database configuration"
        ))
        
        # Statistical configuration rule
        self.add_rule(ValidationRule(
            name="statistical_config",
            validator=lambda config: self._check_statistical_config(config),
            error_message="Invalid statistical configuration"
        ))
    
    def _check_required_attributes(self, config: Any) -> bool:
        """Check if required attributes are present"""
        required_attrs = ['database', 'statistical', 'backtest']
        
        for attr in required_attrs:
            if not hasattr(config, attr):
                logger.error(f"Missing required configuration attribute: {attr}")
                return False
        
        return True
    
    def _check_database_config(self, config: Any) -> bool:
        """Check database configuration"""
        if not hasattr(config, 'database'):
            return True  # Will be caught by required_attrs
        
        db_config = config.database
        
        # Check required database fields
        required_fields = ['host', 'port', 'database_name']
        for field in required_fields:
            if not hasattr(db_config, field):
                logger.error(f"Missing database configuration field: {field}")
                return False
        
        # Validate port number
        if not isinstance(db_config.port, int) or not (1 <= db_config.port <= 65535):
            logger.error(f"Invalid database port: {db_config.port}")
            return False
        
        return True
    
    def _check_statistical_config(self, config: Any) -> bool:
        """Check statistical configuration"""
        if not hasattr(config, 'statistical'):
            return True  # Will be caught by required_attrs
        
        stat_config = config.statistical
        
        # Check significance level
        if hasattr(stat_config, 'significance_level'):
            if not (0 < stat_config.significance_level < 1):
                logger.error(f"Invalid significance level: {stat_config.significance_level}")
                return False
        
        # Check confidence level
        if hasattr(stat_config, 'confidence_level'):
            if not (0 < stat_config.confidence_level < 1):
                logger.error(f"Invalid confidence level: {stat_config.confidence_level}")
                return False
        
        # Check minimum sample size
        if hasattr(stat_config, 'min_sample_size'):
            if not isinstance(stat_config.min_sample_size, int) or stat_config.min_sample_size <= 0:
                logger.error(f"Invalid minimum sample size: {stat_config.min_sample_size}")
                return False
        
        return True


class DataValidator(BaseValidator):
    """Validator for market data"""
    
    def _setup_rules(self) -> None:
        """Setup data validation rules"""
        
        # OHLCV structure rule
        self.add_rule(ValidationRule(
            name="ohlcv_structure",
            validator=lambda data: self._check_ohlcv_structure(data),
            error_message="Invalid OHLCV data structure"
        ))
        
        # Price consistency rule
        self.add_rule(ValidationRule(
            name="price_consistency",
            validator=lambda data: self._check_price_consistency(data),
            error_message="Inconsistent OHLC prices"
        ))
        
        # Volume validity rule
        self.add_rule(ValidationRule(
            name="volume_validity",
            validator=lambda data: self._check_volume_validity(data),
            error_message="Invalid volume data",
            severity="warning"
        ))
        
        # Timestamp continuity rule
        self.add_rule(ValidationRule(
            name="timestamp_continuity",
            validator=lambda data: self._check_timestamp_continuity(data),
            error_message="Gaps in timestamp continuity",
            severity="warning"
        ))
        
        # Data completeness rule
        self.add_rule(ValidationRule(
            name="data_completeness",
            validator=lambda data: self._check_data_completeness(data),
            error_message="Incomplete data (too many NaN values)"
        ))
    
    def _check_ohlcv_structure(self, data: pd.DataFrame) -> bool:
        """Check if data has proper OHLCV structure"""
        if not isinstance(data, pd.DataFrame):
            logger.error("Data must be a pandas DataFrame")
            return False
        
        required_columns = ['open', 'high', 'low', 'close']
        optional_columns = ['volume']
        
        # Check for required columns (case insensitive)
        data_columns_lower = [col.lower() for col in data.columns]
        
        for col in required_columns:
            if col not in data_columns_lower:
                logger.error(f"Missing required column: {col}")
                return False
        
        # Check index is datetime
        if not isinstance(data.index, pd.DatetimeIndex):
            logger.error("DataFrame index must be DatetimeIndex")
            return False
        
        return True
    
    def _check_price_consistency(self, data: pd.DataFrame) -> bool:
        """Check OHLC price consistency"""
        try:
            # Get columns (case insensitive)
            col_map = {col.lower(): col for col in data.columns}
            
            if not all(col in col_map for col in ['open', 'high', 'low', 'close']):
                return True  # Will be caught by structure check
            
            open_col = col_map['open']
            high_col = col_map['high']
            low_col = col_map['low']
            close_col = col_map['close']
            
            # Check High >= Open, Close and Low <= Open, Close
            high_violations = (
                (data[high_col] < data[open_col]) | 
                (data[high_col] < data[close_col])
            ).sum()
            
            low_violations = (
                (data[low_col] > data[open_col]) | 
                (data[low_col] > data[close_col])
            ).sum()
            
            total_violations = high_violations + low_violations
            violation_rate = total_violations / len(data)
            
            if violation_rate > 0.01:  # More than 1% violations
                logger.error(f"Price consistency violations: {violation_rate:.2%}")
                return False
            
            if total_violations > 0:
                logger.warning(f"Minor price consistency violations: {total_violations}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error checking price consistency: {e}")
            return False
    
    def _check_volume_validity(self, data: pd.DataFrame) -> bool:
        """Check volume data validity"""
        col_map = {col.lower(): col for col in data.columns}
        
        if 'volume' not in col_map:
            return True  # Volume is optional
        
        volume_col = col_map['volume']
        
        # Check for negative volumes
        negative_volumes = (data[volume_col] < 0).sum()
        if negative_volumes > 0:
            logger.warning(f"Found {negative_volumes} negative volume values")
            return False
        
        # Check for suspiciously high volumes (outliers)
        volume_median = data[volume_col].median()
        volume_99th = data[volume_col].quantile(0.99)
        
        if volume_99th > volume_median * 1000:  # 1000x median might be suspicious
            logger.warning("Potential volume outliers detected")
        
        return True
    
    def _check_timestamp_continuity(self, data: pd.DataFrame) -> bool:
        """Check timestamp continuity"""
        if len(data) < 2:
            return True
        
        # Calculate time differences
        time_diffs = data.index.to_series().diff().dropna()
        
        # Estimate expected frequency
        mode_diff = time_diffs.mode()
        if len(mode_diff) == 0:
            return True
        
        expected_freq = mode_diff.iloc[0]
        
        # Check for gaps (more than 2x expected frequency)
        gaps = time_diffs[time_diffs > expected_freq * 2]
        
        if len(gaps) > len(data) * 0.05:  # More than 5% gaps
            logger.warning(f"Significant gaps in timestamp continuity: {len(gaps)} gaps")
            return False
        
        return True
    
    def _check_data_completeness(self, data: pd.DataFrame) -> bool:
        """Check data completeness"""
        total_cells = data.size
        nan_cells = data.isna().sum().sum()
        
        if total_cells == 0:
            return False
        
        nan_rate = nan_cells / total_cells
        
        if nan_rate > 0.1:  # More than 10% NaN
            logger.error(f"High NaN rate: {nan_rate:.2%}")
            return False
        
        if nan_rate > 0.05:  # More than 5% NaN
            logger.warning(f"Moderate NaN rate: {nan_rate:.2%}")
        
        return True


class ParameterValidator(BaseValidator):
    """Validator for strategy parameters"""
    
    def __init__(self, parameter_schema: Dict[str, Dict[str, Any]]):
        """
        Initialize with parameter schema
        
        Args:
            parameter_schema: Schema defining parameter constraints
                Format: {
                    'param_name': {
                        'type': int/float/str/bool,
                        'min': min_value,
                        'max': max_value,
                        'choices': [list_of_choices],
                        'required': True/False
                    }
                }
        """
        self.schema = parameter_schema
        super().__init__()
    
    def _setup_rules(self) -> None:
        """Setup parameter validation rules"""
        
        # Required parameters rule
        self.add_rule(ValidationRule(
            name="required_params",
            validator=lambda params: self._check_required_parameters(params),
            error_message="Missing required parameters"
        ))
        
        # Parameter types rule
        self.add_rule(ValidationRule(
            name="param_types",
            validator=lambda params: self._check_parameter_types(params),
            error_message="Invalid parameter types"
        ))
        
        # Parameter ranges rule
        self.add_rule(ValidationRule(
            name="param_ranges",
            validator=lambda params: self._check_parameter_ranges(params),
            error_message="Parameters outside valid ranges"
        ))
        
        # Parameter choices rule
        self.add_rule(ValidationRule(
            name="param_choices",
            validator=lambda params: self._check_parameter_choices(params),
            error_message="Invalid parameter choices"
        ))
    
    def _check_required_parameters(self, params: Dict[str, Any]) -> bool:
        """Check if all required parameters are present"""
        for param_name, param_config in self.schema.items():
            if param_config.get('required', False) and param_name not in params:
                logger.error(f"Missing required parameter: {param_name}")
                return False
        
        return True
    
    def _check_parameter_types(self, params: Dict[str, Any]) -> bool:
        """Check parameter types"""
        for param_name, param_value in params.items():
            if param_name not in self.schema:
                logger.warning(f"Unknown parameter: {param_name}")
                continue
            
            expected_type = self.schema[param_name].get('type')
            if expected_type and not isinstance(param_value, expected_type):
                expected_type_name = self._get_type_name(expected_type)
                actual_type_name = self._get_type_name(type(param_value))
                logger.error(f"Parameter {param_name} should be {expected_type_name}, got {actual_type_name}")
                return False
        
        return True
    
    def _check_parameter_ranges(self, params: Dict[str, Any]) -> bool:
        """Check parameter ranges"""
        for param_name, param_value in params.items():
            if param_name not in self.schema:
                continue
            
            param_config = self.schema[param_name]
            
            # Check minimum value
            if 'min' in param_config and param_value < param_config['min']:
                logger.error(f"Parameter {param_name} ({param_value}) below minimum ({param_config['min']})")
                return False
            
            # Check maximum value
            if 'max' in param_config and param_value > param_config['max']:
                logger.error(f"Parameter {param_name} ({param_value}) above maximum ({param_config['max']})")
                return False
        
        return True
    
    def _check_parameter_choices(self, params: Dict[str, Any]) -> bool:
        """Check parameter choices"""
        for param_name, param_value in params.items():
            if param_name not in self.schema:
                continue
            
            param_config = self.schema[param_name]
            
            if 'choices' in param_config and param_value not in param_config['choices']:
                logger.error(f"Parameter {param_name} ({param_value}) not in valid choices ({param_config['choices']})")
                return False
        
        return True
    
    def _get_type_name(self, type_obj: Type) -> str:
        """
        Safely get a readable type name for complex types
        
        Args:
            type_obj: Type object to get name for
            
        Returns:
            str: Readable type name
        """
        try:
            # Handle basic types
            if hasattr(type_obj, '__name__'):
                return type_obj.__name__
            
            # Handle typing module types
            origin = get_origin(type_obj)
            if origin is not None:
                args = get_args(type_obj)
                if origin is Union:
                    return f"Union[{', '.join(self._get_type_name(arg) for arg in args)}]"
                elif origin is Optional:
                    return f"Optional[{self._get_type_name(args[0])}]"
                else:
                    return f"{origin.__name__}[{', '.join(self._get_type_name(arg) for arg in args)}]"
            
            # Fallback for other types
            return str(type_obj)
            
        except Exception:
            return str(type_obj)


class ValidationService:
    """
    High-level validation service that coordinates different validators
    """
    
    def __init__(self):
        self.config_validator = ConfigValidator()
        self.data_validator = DataValidator()
        self._parameter_validators: Dict[str, ParameterValidator] = {}
    
    def validate_config(self, config: Any) -> ValidationResult:
        """
        Validate configuration object
        
        Args:
            config: Configuration object to validate
            
        Returns:
            ValidationResult: Validation result
        """
        try:
            return self.config_validator.validate(config)
        except Exception as e:
            result = ValidationResult(is_valid=False, errors=[], warnings=[], info=[])
            result.add_error(f"Configuration validation failed: {e}")
            return result
    
    def validate_data(self, data: pd.DataFrame) -> ValidationResult:
        """
        Validate market data
        
        Args:
            data: Market data DataFrame to validate
            
        Returns:
            ValidationResult: Validation result
        """
        try:
            return self.data_validator.validate(data)
        except Exception as e:
            result = ValidationResult(is_valid=False, errors=[], warnings=[], info=[])
            result.add_error(f"Data validation failed: {e}")
            return result
    
    def validate_parameters(
        self, 
        parameters: Dict[str, Any], 
        schema: Dict[str, Dict[str, Any]]
    ) -> ValidationResult:
        """
        Validate strategy parameters
        
        Args:
            parameters: Parameters to validate
            schema: Parameter schema
            
        Returns:
            ValidationResult: Validation result
        """
        try:
            # Create or get parameter validator for this schema
            schema_key = self._generate_schema_hash(schema)
            
            if schema_key not in self._parameter_validators:
                self._parameter_validators[schema_key] = ParameterValidator(schema)
            
            validator = self._parameter_validators[schema_key]
            return validator.validate(parameters)
            
        except Exception as e:
            result = ValidationResult(is_valid=False, errors=[], warnings=[], info=[])
            result.add_error(f"Parameter validation failed: {e}")
            return result
    
    def validate_all(
        self, 
        config: Any, 
        data: pd.DataFrame, 
        parameters: Dict[str, Any],
        parameter_schema: Dict[str, Dict[str, Any]]
    ) -> Dict[str, ValidationResult]:
        """
        Validate configuration, data, and parameters together
        
        Args:
            config: Configuration object
            data: Market data
            parameters: Strategy parameters
            parameter_schema: Parameter schema
            
        Returns:
            Dict[str, ValidationResult]: Validation results for each component
        """
        results = {
            'config': self.validate_config(config),
            'data': self.validate_data(data),
            'parameters': self.validate_parameters(parameters, parameter_schema)
        }
        
        return results
    
    def _generate_schema_hash(self, schema: Dict[str, Dict[str, Any]]) -> str:
        """
        Generate a stable hash for schema dictionary
        
        Args:
            schema: Parameter schema dictionary
            
        Returns:
            str: Stable hash string
        """
        try:
            # Sort the schema items for consistent ordering
            sorted_items = sorted(schema.items())
            
            # Convert to JSON string with sorted keys for consistency
            schema_json = json.dumps(sorted_items, sort_keys=True, default=str)
            
            # Generate SHA-256 hash
            hash_obj = hashlib.sha256(schema_json.encode('utf-8'))
            return hash_obj.hexdigest()
            
        except Exception as e:
            logger.warning(f"Failed to generate schema hash: {e}")
            # Fallback to simple string representation
            return str(sorted(schema.items()))
    
    def is_all_valid(self, results: Dict[str, ValidationResult]) -> bool:
        """Check if all validation results are valid"""
        return all(result.is_valid for result in results.values())
    
    def get_all_errors(self, results: Dict[str, ValidationResult]) -> List[str]:
        """Get all error messages from validation results"""
        all_errors = []
        for component, result in results.items():
            for error in result.errors:
                all_errors.append(f"{component}: {error}")
        return all_errors


# Global validation service instance
_validation_service: Optional[ValidationService] = None


def get_validation_service() -> ValidationService:
    """Get or create global validation service instance"""
    global _validation_service
    
    if _validation_service is None:
        _validation_service = ValidationService()
    
    return _validation_service


def validate_config(config: Any) -> ValidationResult:
    """Convenience function for config validation"""
    service = get_validation_service()
    return service.validate_config(config)


def validate_data(data: pd.DataFrame) -> ValidationResult:
    """Convenience function for data validation"""
    service = get_validation_service()
    return service.validate_data(data)


def validate_parameters(
    parameters: Dict[str, Any], 
    schema: Dict[str, Dict[str, Any]]
) -> ValidationResult:
    """Convenience function for parameter validation"""
    service = get_validation_service()
    return service.validate_parameters(parameters, schema)