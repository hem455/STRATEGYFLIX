from typing import Dict, Type, Any, Optional
from abc import ABC, abstractmethod
import logging
import threading
import inspect

from .config import Config
from .exceptions import ConfigurationError

logger = logging.getLogger(__name__)


class FactoryRegistry:
    """Central registry for managing all factory instances"""
    
    def __init__(self):
        self._data_factory: Optional['DataProviderFactory'] = None
        self._validator_factory: Optional['ValidatorFactory'] = None
        self._engine_factory: Optional['EngineFactory'] = None
        self._analyzer_factory: Optional['AnalyzerFactory'] = None
        self._lock = threading.Lock()
        self._initialized = False
    
    def initialize_factories(self):
        """Initialize all factory instances with default components"""
        with self._lock:
            if self._initialized:
                return
            
            from ..data.timeseries_manager import TimeSeriesManager
            from ..data.split_manager import DataSplitManager
            from ..validation.statistical_validator import StatisticalValidator
            from ..validation.quality_manager import StatisticalQualityManager
            from ..validation.benchmark_comparator import BenchmarkComparator
            from ..validation.superiority_analyzer import StatisticalSuperiorityAnalyzer
            from ..research.vectorbt_engine import VectorbtEngine
            from ..research.optuna_optimizer import OptunaOptimizer
            from ..analysis.walk_forward import WalkForwardAnalyzer
            from ..analysis.market_environment import MarketEnvironmentAnalyzer
            from ..production.jesse_engine import JesseEngine
            from ..production.monitoring import StatisticalMonitor
            
            # Create factory instances
            self._data_factory = DataProviderFactory()
            self._validator_factory = ValidatorFactory()
            self._engine_factory = EngineFactory()
            self._analyzer_factory = AnalyzerFactory()
            
            # Register data providers
            self._data_factory.register('timeseries', TimeSeriesManager)
            self._data_factory.register('split_manager', DataSplitManager)
            
            # Register validators
            self._validator_factory.register('statistical', StatisticalValidator)
            self._validator_factory.register('quality', StatisticalQualityManager)
            self._validator_factory.register('benchmark', BenchmarkComparator)
            self._validator_factory.register('superiority', StatisticalSuperiorityAnalyzer)
            
            # Register engines
            self._engine_factory.register('vectorbt', VectorbtEngine)
            self._engine_factory.register('optuna', OptunaOptimizer)
            self._engine_factory.register('jesse', JesseEngine)
            
            # Register analyzers
            self._analyzer_factory.register('walk_forward', WalkForwardAnalyzer)
            self._analyzer_factory.register('market_environment', MarketEnvironmentAnalyzer)
            self._analyzer_factory.register('statistical_monitor', StatisticalMonitor)
            
            self._initialized = True
            logger.info("All factories initialized with default components")
    
    def get_data_factory(self) -> 'DataProviderFactory':
        """Get data factory instance with initialization check"""
        if not self._initialized:
            self.initialize_factories()
        return self._data_factory
    
    def get_validator_factory(self) -> 'ValidatorFactory':
        """Get validator factory instance with initialization check"""
        if not self._initialized:
            self.initialize_factories()
        return self._validator_factory
    
    def get_engine_factory(self) -> 'EngineFactory':
        """Get engine factory instance with initialization check"""
        if not self._initialized:
            self.initialize_factories()
        return self._engine_factory
    
    def get_analyzer_factory(self) -> 'AnalyzerFactory':
        """Get analyzer factory instance with initialization check"""
        if not self._initialized:
            self.initialize_factories()
        return self._analyzer_factory
    
    def is_initialized(self) -> bool:
        """Check if factories are initialized"""
        return self._initialized


class ComponentFactory(ABC):
    """Base factory for creating system components"""
    
    def __init__(self):
        """Initialize factory with its own registry"""
        self._registry: Dict[str, Type] = {}
        self._lock = threading.Lock()
    
    def register(self, name: str, component_class: Type) -> None:
        """Register a component class with validation"""
        # Validate that component_class is actually a class
        if not inspect.isclass(component_class):
            raise TypeError(f"component_class must be a class, got {type(component_class).__name__}")
        
        with self._lock:
            self._registry[name] = component_class
            logger.debug(f"Registered {component_class.__name__} as '{name}'")
    
    def create(self, name: str, config: Optional[Any] = None, **kwargs) -> Any:
        """Create a component instance"""
        with self._lock:
            if name not in self._registry:
                raise ConfigurationError(f"Unknown component: {name}")
            
            component_class = self._registry[name]
        
        try:
            if config:
                return component_class(config, **kwargs)
            else:
                return component_class(**kwargs)
        except Exception as e:
            logger.error(f"Failed to create {name}: {e}")
            raise ConfigurationError(f"Component creation failed: {e}")
    
    def list_available(self) -> list:
        """List all available components"""
        with self._lock:
            return list(self._registry.keys())


class DataProviderFactory(ComponentFactory):
    """Factory for data providers"""
    pass


class ValidatorFactory(ComponentFactory):
    """Factory for validators"""
    pass


class EngineFactory(ComponentFactory):
    """Factory for engines"""
    pass


class AnalyzerFactory(ComponentFactory):
    """Factory for analyzers"""
    pass


# Global factory registry instance
_factory_registry = FactoryRegistry()


def setup_factories():
    """Setup all factories with default components (called only once)"""
    _factory_registry.initialize_factories()


class StrategyFlixComponentManager:
    """Central component manager for the entire system"""
    
    def __init__(self, config: Config):
        self.config = config
        self._instances: Dict[str, Any] = {}
        self._instances_lock = threading.Lock()
        # Ensure factories are initialized
        setup_factories()
    
    # Configuration mapping for different component types
    _CONFIG_MAPPING = {
        'data_provider': {
            'timeseries': 'database',
            'split_manager': None
        },
        'validator': {
            'statistical': 'statistical',
            'quality': 'statistical',
            'benchmark': 'statistical',
            'superiority': 'statistical'
        },
        'engine': {
            'vectorbt': 'backtest',
            'optuna': 'statistical',
            'jesse': None
        },
        'analyzer': {
            'walk_forward': 'statistical',
            'market_environment': 'statistical',
            'statistical_monitor': 'statistical'
        }
    }
    
    def _get_component_instance(self, component_type: str, instance_type: str, 
                               instance_name: str, **kwargs) -> Any:
        """Common method to get component instances"""
        key = f"{component_type}_{instance_name}"
        
        with self._instances_lock:
            if key not in self._instances:
                # Get the appropriate factory from registry
                if component_type == 'data_provider':
                    factory = _factory_registry.get_data_factory()
                elif component_type == 'validator':
                    factory = _factory_registry.get_validator_factory()
                elif component_type == 'engine':
                    factory = _factory_registry.get_engine_factory()
                elif component_type == 'analyzer':
                    factory = _factory_registry.get_analyzer_factory()
                else:
                    raise ConfigurationError(f"Unknown component type: {component_type}")
                
                # Get config mapping
                config_mapping = self._CONFIG_MAPPING[component_type].get(instance_name)
                
                # Create instance with appropriate config
                if config_mapping and hasattr(self.config, config_mapping):
                    config = getattr(self.config, config_mapping)
                    self._instances[key] = factory.create(instance_name, config, **kwargs)
                else:
                    self._instances[key] = factory.create(instance_name, **kwargs)
        
        return self._instances[key]
    
    def get_data_provider(self, provider_type: str, **kwargs) -> Any:
        """Get a data provider instance"""
        return self._get_component_instance('data_provider', 'provider', provider_type, **kwargs)
    
    def get_validator(self, validator_type: str, **kwargs) -> Any:
        """Get a validator instance"""
        return self._get_component_instance('validator', 'validator', validator_type, **kwargs)
    
    def get_engine(self, engine_type: str, **kwargs) -> Any:
        """Get an engine instance"""
        return self._get_component_instance('engine', 'engine', engine_type, **kwargs)
    
    def get_analyzer(self, analyzer_type: str, **kwargs) -> Any:
        """Get an analyzer instance"""
        return self._get_component_instance('analyzer', 'analyzer', analyzer_type, **kwargs)
    
    def reset_instance(self, instance_key: str) -> None:
        """Reset a specific component instance"""
        with self._instances_lock:
            if instance_key in self._instances:
                del self._instances[instance_key]
                logger.info(f"Reset instance: {instance_key}")
    
    def reset_all_instances(self) -> None:
        """Reset all component instances"""
        with self._instances_lock:
            self._instances.clear()
            logger.info("All component instances reset")