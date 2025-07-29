"""
STRATEGYFLIX Dashboard Application

Netflix風統計結果表示ダッシュボードのメインアプリケーション
"""

import logging
import importlib
from typing import Optional, Dict, Any
from datetime import datetime

from .refactored_dashboard import StatisticalDashboard
from ..core.config import StatisticalConfig

logger = logging.getLogger(__name__)


class StrategyflixDataService:
    """
    実データとの統合を担当するデータサービス
    本番環境ではSTRATEGYFLIXの実コンポーネントと統合
    """
    
    def __init__(self, config: Optional[StatisticalConfig] = None):
        self.config = config or StatisticalConfig()
        # 実コンポーネントとの統合を初期化（本番環境）
        self.split_manager = self._init_component(
            "DataSplitManager", 
            "..data.split_manager", 
            "DataSplitManager", 
            [self.config]
        )
        self.validator = self._init_component(
            "StatisticalValidator", 
            "..validation.statistical_validator", 
            "StatisticalValidator", 
            [self.config]
        )
        self.strategy_service = self._init_component(
            "StrategyService", 
            "..services.strategy_service", 
            "StrategyService", 
            [self.config]
        )
        self.performance_monitor = self._init_component(
            "PerformanceMonitor", 
            "..production.monitoring", 
            "PerformanceMonitor", 
            []
        )
        
        # 初期化結果をログに記録
        initialized_components = [
            name for name, component in [
                ("DataSplitManager", self.split_manager),
                ("StatisticalValidator", self.validator),
                ("StrategyService", self.strategy_service),
                ("PerformanceMonitor", self.performance_monitor)
            ] if component is not None
        ]
        
        if initialized_components:
            logger.info(f"Successfully initialized components: {', '.join(initialized_components)}")
        else:
            logger.warning("No real components could be initialized, using fallback mode")
    
    def _init_component(self, component_name: str, module_path: str, class_name: str, constructor_args: list) -> Optional[Any]:
        """
        個別コンポーネントの初期化を試行
        
        Args:
            component_name: コンポーネント名（ログ用）
            module_path: モジュールパス（相対インポート）
            class_name: クラス名
            constructor_args: コンストラクタ引数のリスト
            
        Returns:
            初期化されたコンポーネントインスタンス、失敗時はNone
        """
        try:
            # 動的インポート
            module = importlib.import_module(module_path)
            component_class = getattr(module, class_name)
            
            # インスタンス化
            component_instance = component_class(*constructor_args)
            
            logger.debug(f"Successfully initialized {component_name}")
            return component_instance
            
        except ImportError as e:
            logger.warning(f"Failed to import {component_name} from {module_path}: {e}")
            return None
        except AttributeError as e:
            logger.warning(f"Failed to find {class_name} in {module_path}: {e}")
            return None
        except Exception as e:
            logger.warning(f"Failed to initialize {component_name}: {e}")
            return None
    
    def get_latest_validation_result(self):
        """最新の検証結果を取得"""
        if self.strategy_service:
            try:
                # 実コンポーネントから取得
                latest_results = self.strategy_service.get_validation_history(limit=1)
                return latest_results[0] if latest_results else None
            except Exception as e:
                logger.error(f"Failed to get latest validation result: {e}")
                return None
        return None
    
    def get_validation_history(self, limit: int = 10):
        """検証結果履歴を取得"""
        if self.strategy_service:
            try:
                return self.strategy_service.get_validation_history(limit=limit)
            except Exception as e:
                logger.error(f"Failed to get validation history: {e}")
                return None
        return None
    
    def get_latest_walkforward_analysis(self):
        """最新のWalk-Forward分析結果を取得"""
        if self.strategy_service:
            try:
                # Walk-Forward分析結果を取得
                return self.strategy_service.get_latest_walkforward_analysis()
            except Exception as e:
                logger.error(f"Failed to get walk-forward analysis: {e}")
                return None
        return None
    
    def get_active_alerts(self):
        """アクティブなアラートを取得"""
        if self.performance_monitor:
            try:
                return self.performance_monitor.get_active_alerts()
            except Exception as e:
                logger.error(f"Failed to get active alerts: {e}")
                return None
        return None


class StrategyflixApp:
    """
    STRATEGYFLIX メインアプリケーション
    
    統計ダッシュボードとデータ統合を管理
    """
    
    def __init__(self, use_real_data: bool = False):
        # データサービスを初期化
        self.config = StatisticalConfig()
        self.data_service = StrategyflixDataService(self.config) if use_real_data else None
        
        # ダッシュボードを初期化
        self.dashboard = StatisticalDashboard(
            app_name="STRATEGYFLIX",
            external_stylesheets=[
                'https://codepen.io/chriddyp/pen/bWLwgP.css',
                'https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;700&display=swap',
                'https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css'
            ],
            data_service=self.data_service,
            config=self.config
        )
        
        # カスタムCSSを追加
        self._add_custom_css()
        
        # データプロバイダーを設定（将来の実装用）
        self.data_providers = {}
        
        logger.info(f"StrategyflixApp initialized (real_data: {use_real_data})")
    
    def _add_custom_css(self) -> None:
        """カスタムCSSを追加"""
        
        self.dashboard.app.index_string = f'''
        <!DOCTYPE html>
        <html>
            <head>
                {{%metas%}}
                <title>{{%title%}}</title>
                {{%favicon%}}
                {{%css%}}
                <link rel="stylesheet" type="text/css" href="/static/css/netflix_style.css">
            </head>
            <body>
                {{%app_entry%}}
                <footer>
                    {{%config%}}
                    {{%scripts%}}
                    {{%renderer%}}
                </footer>
            </body>
        </html>
        '''
    
    def add_data_provider(self, name: str, provider: Any) -> None:
        """データプロバイダーを追加"""
        
        self.data_providers[name] = provider
        logger.info(f"Added data provider: {name}")
    
    def get_validation_data(self) -> Optional[Dict[str, Any]]:
        """統計検証データを取得"""
        
        # 将来の実装: 実際のデータソースから取得
        # 現在はダミーデータを返す
        return {
            'timestamp': datetime.now().isoformat(),
            'in_sample_metrics': {
                'total_return': 0.245,
                'sharpe_ratio': 1.82,
                'max_drawdown': 0.087,
                'win_rate': 0.678,
                'profit_factor': 2.15
            },
            'out_of_sample_metrics': {
                'total_return': 0.214,
                'sharpe_ratio': 1.65,
                'max_drawdown': 0.092,
                'win_rate': 0.642,
                'profit_factor': 1.89
            },
            'performance_decay': 12.5,
            'statistical_significance': 99.2,
            'certification_level': 'GOLD'
        }
    
    def get_walk_forward_data(self) -> Optional[Dict[str, Any]]:
        """Walk-Forward分析データを取得"""
        
        return {
            'timestamp': datetime.now().isoformat(),
            'periods': 12,
            'stability_score': 85.2,
            'consistency_score': 78.9,
            'adaptation_score': 71.3
        }
    
    def get_performance_data(self) -> Optional[Dict[str, Any]]:
        """パフォーマンスデータを取得"""
        
        return {
            'timestamp': datetime.now().isoformat(),
            'current_performance': {
                'total_return': 0.187,
                'sharpe_ratio': 1.45,
                'volatility': 0.18,
                'max_drawdown': 0.075
            },
            'risk_metrics': {
                'var_95': 0.032,
                'expected_shortfall': 0.048,
                'beta': 0.85,
                'correlation': 0.62
            }
        }
    
    def run(
        self, 
        debug: bool = True, 
        port: int = 8050, 
        host: str = '127.0.0.1'
    ) -> None:
        """アプリケーションを起動"""
        
        logger.info(f"Starting STRATEGYFLIX Dashboard on http://{host}:{port}")
        
        try:
            self.dashboard.run_server(debug=debug, port=port, host=host)
        except Exception as e:
            logger.error(f"Failed to start dashboard: {e}")
            raise


def create_app(use_real_data: bool = False) -> StrategyflixApp:
    """アプリケーションインスタンスを作成"""
    return StrategyflixApp(use_real_data=use_real_data)


if __name__ == "__main__":
    # ロギング設定
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # アプリケーションを作成・起動
    # 環境変数またはコマンドライン引数から実データ使用を決定
    import os
    use_real_data = os.getenv('STRATEGYFLIX_USE_REAL_DATA', 'false').lower() == 'true'
    
    if use_real_data:
        logger.info("Starting STRATEGYFLIX in PRODUCTION mode with real data integration")
    else:
        logger.info("Starting STRATEGYFLIX in DEVELOPMENT mode with fallback data")
    
    app = create_app(use_real_data=use_real_data)
    
    # 開発環境設定
    app.run(
        debug=True,
        port=8050,
        host='127.0.0.1'
    )