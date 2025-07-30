"""
Research package for StrategyFlix

This package contains modules for research and optimization.
"""

try:
    from .optuna_optimizer import OptunaOptimizer
    OPTUNA_AVAILABLE = True
except ImportError:
    # optunaが利用できない場合はダミークラスを提供
    class OptunaOptimizer:
        def __init__(self, *args, **kwargs):
            raise ImportError("OptunaOptimizer requires optuna package. Please install optuna: pip install optuna")
    
    OPTUNA_AVAILABLE = False

try:
    from .vectorbt_engine import VectorBTEngine
    VECTORBT_AVAILABLE = True
except ImportError:
    # vectorbtが利用できない場合はダミークラスを提供
    class VectorBTEngine:
        def __init__(self, *args, **kwargs):
            raise ImportError("VectorBTEngine requires vectorbt package. Please install vectorbt: pip install vectorbt")
    
    VECTORBT_AVAILABLE = False

__all__ = [
    'OptunaOptimizer',
    'VectorBTEngine',
    'OPTUNA_AVAILABLE',
    'VECTORBT_AVAILABLE'
]
