from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, Callable
import pandas as pd

from .models import (
    Strategy, 
    BacktestResult, 
    ValidationResult, 
    Metrics,
    DataSplit
)

# StrategySignalsの条件付きインポート
try:
    from ..research.vectorbt_engine import StrategySignals
    STRATEGY_SIGNALS_AVAILABLE = True
except ImportError:
    StrategySignals = Any  # 型ヒント用
    STRATEGY_SIGNALS_AVAILABLE = False


class IDataProvider(ABC):
    """Interface for data providers"""
    
    @abstractmethod
    def get_data(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Get historical data for a symbol"""
        pass
    
    @abstractmethod
    def validate_symbol(self, symbol: str) -> bool:
        """Validate if symbol is supported"""
        pass


class IDataSplitter(ABC):
    """Interface for data splitting strategies"""
    
    @abstractmethod
    def create_split(
        self, 
        data: pd.DataFrame, 
        **kwargs
    ) -> DataSplit:
        """Create a data split"""
        pass
    
    @abstractmethod
    def get_train_data(self, data: pd.DataFrame, split: DataSplit) -> pd.DataFrame:
        """Get training data from split"""
        pass
    
    @abstractmethod
    def get_test_data(self, data: pd.DataFrame, split: DataSplit) -> pd.DataFrame:
        """Get test data from split"""
        pass


class IValidator(ABC):
    """Interface for validation strategies"""
    
    @abstractmethod
    def validate(self, *args, **kwargs) -> Any:
        """Perform validation"""
        pass


class IStatisticalValidator(IValidator):
    """Interface for statistical validators"""
    
    @abstractmethod
    def validate_out_of_sample(
        self,
        strategy_id: str,
        in_sample_returns: pd.Series,
        out_of_sample_returns: pd.Series,
        **kwargs
    ) -> ValidationResult:
        """Validate out-of-sample performance"""
        pass
    
    @abstractmethod
    def calculate_metrics(self, returns: pd.Series) -> Metrics:
        """Calculate performance metrics"""
        pass


class IBacktestEngine(ABC):
    """Interface for backtest engines"""
    
    @abstractmethod
    def run_backtest(
        self,
        strategy: Strategy,
        data: pd.DataFrame,
        signals: Any,
        **kwargs
    ) -> BacktestResult:
        """Run backtest for a strategy"""
        pass


class IOptimizer(ABC):
    """Interface for parameter optimizers"""
    
    @abstractmethod
    def optimize_parameters(
        self,
        objective_function: Callable,
        param_space: Dict[str, Any],
        **kwargs
    ) -> Any:
        """Optimize strategy parameters"""
        pass


class IBenchmarkComparator(ABC):
    """Interface for benchmark comparison"""
    
    @abstractmethod
    def compare_with_benchmarks(
        self,
        strategy_name: str,
        strategy_returns: pd.Series,
        **kwargs
    ) -> Any:
        """Compare strategy with benchmarks"""
        pass


class ISignalGenerator(ABC):
    """Interface for signal generators"""
    
    @abstractmethod
    def generate_signals(
        self,
        data: pd.DataFrame,
        parameters: Dict[str, Any]
    ) -> StrategySignals:
        """Generate trading signals"""
        pass


class IStrategyService(ABC):
    """Interface for strategy services"""
    
    @abstractmethod
    def develop_and_validate_strategy(
        self,
        strategy_definition: Dict[str, Any],
        data: pd.DataFrame,
        signal_generator: Callable,
        **kwargs
    ) -> Dict[str, Any]:
        """Complete strategy development workflow"""
        pass
    
    @abstractmethod
    def batch_strategy_comparison(
        self,
        strategy_definitions: List[Dict[str, Any]],
        data: pd.DataFrame,
        signal_generators: Dict[str, Callable]
    ) -> Dict[str, Any]:
        """Compare multiple strategies"""
        pass


class IAnalyzer(ABC):
    """Interface for analyzers"""
    
    @abstractmethod
    def analyze(self, data: Any, **kwargs) -> Any:
        """Perform analysis"""
        pass


class IWalkForwardAnalyzer(IAnalyzer):
    """Interface for Walk-Forward analyzers"""
    
    @abstractmethod
    def run_walk_forward_analysis(
        self,
        strategy: Strategy,
        data: pd.DataFrame,
        signal_generator: Callable,
        **kwargs
    ) -> Any:
        """Run Walk-Forward analysis"""
        pass


class IMarketEnvironmentAnalyzer(IAnalyzer):
    """Interface for market environment analyzers"""
    
    @abstractmethod
    def analyze_market_environment(
        self,
        data: pd.DataFrame,
        period_start: str,
        period_end: str
    ) -> Dict[str, Any]:
        """Analyze market environment for a period"""
        pass
    
    @abstractmethod
    def map_strategy_performance_to_market_conditions(
        self,
        strategy_results: List[BacktestResult],
        market_data: pd.DataFrame
    ) -> Dict[str, Any]:
        """Map strategy performance to market conditions"""
        pass


class IReportGenerator(ABC):
    """Interface for report generators"""
    
    @abstractmethod
    def generate_report(self, data: Any, **kwargs) -> Dict[str, Any]:
        """Generate report"""
        pass


class IUIComponent(ABC):
    """Interface for UI components"""
    
    @abstractmethod
    def render(self, data: Any, **kwargs) -> Any:
        """Render UI component"""
        pass