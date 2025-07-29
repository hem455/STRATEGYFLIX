"""
STRATEGYFLIX - Netflix風UIを持つ暗号資産自動売買システム

統計的厳密性を重視したクオンツシステム

リファクタリング後の新しいアーキテクチャ:
- core/: コアモデル、設定、例外、ファクトリー、インターフェース
- data/: データ管理（分割、時系列）
- validation/: 統計検証（品質管理、ベンチマーク、優位性分析）
- research/: 研究エンジン（vectorbt、Optuna）
- analysis/: 分析機能（Walk-Forward、市場環境）
- services/: 高レベルサービス層
- ui/: Netflix風UI（未実装）
- api/: REST API（未実装）
"""

__version__ = "0.1.0"

import logging

from .core.config import Config
from .core.factory import StrategyFlixComponentManager
from .services.strategy_service import StrategyService
from .core.exceptions import ConfigurationError

# ロガーの設定
logger = logging.getLogger(__name__)

# Quick setup function
def create_strategy_service(config_dict: dict = None) -> StrategyService:
    """
    Quick setup for STRATEGYFLIX system
    
    Args:
        config_dict: Configuration dictionary (optional)
        
    Returns:
        StrategyService: Ready-to-use strategy service
        
    Raises:
        ConfigurationError: 設定の初期化に失敗した場合
    """
    try:
        if config_dict:
            # Create config from dictionary
            logger.info("設定辞書からConfigオブジェクトを作成中...")
            config = Config(**config_dict)
            logger.info("設定辞書からのConfig初期化が完了しました")
        else:
            # Load from environment
            logger.info("環境変数からConfigオブジェクトを読み込み中...")
            config = Config.from_env()
            logger.info("環境変数からのConfig読み込みが完了しました")
        
        logger.info("StrategyServiceの初期化を開始します...")
        service = StrategyService(config)
        logger.info("StrategyServiceの初期化が完了しました")
        return service
        
    except (ValueError, TypeError, KeyError) as e:
        error_msg = f"設定の初期化中にエラーが発生しました: {str(e)}"
        logger.error(error_msg)
        raise ConfigurationError(error_msg) from e
        
    except Exception as e:
        error_msg = f"予期しないエラーが発生しました: {str(e)}"
        logger.error(error_msg)
        raise ConfigurationError(error_msg) from e


# Export main classes for easy import
__all__ = [
    'Config',
    'StrategyFlixComponentManager', 
    'StrategyService',
    'ConfigurationError',
    'create_strategy_service'
]