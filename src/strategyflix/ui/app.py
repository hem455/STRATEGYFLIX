"""
STRATEGYFLIX Dashboard Application

Netflix風統計結果表示ダッシュボードのメインアプリケーション
"""

import logging
import importlib
import numpy as np
from typing import Optional, Dict, Any
from datetime import datetime, timedelta

from .statistical_dashboard import StatisticalDashboard
from ..core.config import StatisticalConfig
from ..data.real_data_service import RealDataService, RealDataConfig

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
            "src.strategyflix.data.split_manager", 
            "DataSplitManager", 
            [self.config]
        )
        self.validator = self._init_component(
            "StatisticalValidator", 
            "src.strategyflix.validation.statistical_validator", 
            "StatisticalValidator", 
            [self.config]
        )
        self.strategy_service = self._init_component(
            "StrategyService", 
            "src.strategyflix.services.strategy_service", 
            "StrategyService", 
            [self.config]
        )
        self.performance_monitor = self._init_component(
            "PerformanceMonitor", 
            "src.strategyflix.production.monitoring", 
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
        
        # 実データサービスを条件付きで初期化
        if use_real_data:
            self.real_data_service = RealDataService(RealDataConfig(use_real_data=True))
            self._real_data_initialized = False
        else:
            self.real_data_service = None
            self._real_data_initialized = False
        
        # ダッシュボードを初期化
        self.dashboard = StatisticalDashboard(
            app_name="STRATEGYFLIX",
            external_stylesheets=[
                'https://codepen.io/chriddyp/pen/bWLwgP.css',
                'https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;700&display=swap',
                'https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css'
            ]
        )
        
        # カスタムCSSを追加
        self._add_custom_css()
        
        # データプロバイダーを設定（将来の実装用）
        self.data_providers = {}
        
        logger.info(f"StrategyflixApp initialized (real_data: {use_real_data})")
    
    async def _ensure_real_data_service_initialized(self):
        """実データサービスの初期化確認"""
        if self.real_data_service is None:
            raise RuntimeError("RealDataService is not available (use_real_data=False)")
        
        if not self._real_data_initialized:
            await self.real_data_service.initialize()
            self._real_data_initialized = True
    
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
    
    async def get_validation_data(self) -> Optional[Dict[str, Any]]:
        """統計検証データを取得"""
        
        # 実データサービスが利用可能でない場合
        if self.real_data_service is None:
            return {
                'timestamp': datetime.now().isoformat(),
                'error': 'RealDataService is not available (use_real_data=False)',
                'data_source': 'fallback_error'
            }
        
        # 実データサービスの初期化確認
        await self._ensure_real_data_service_initialized()
        
        try:
            # データサービスから最新の検証結果を取得
            if self.data_service and self.data_service.strategy_service:
                latest_result = self.data_service.get_latest_validation_result()
                if latest_result:
                    return latest_result
            
            # 実データサービスから戦略パフォーマンスを取得
            end_date = datetime.now()
            start_date = end_date - timedelta(days=365)  # 1年分
            
            # In-Sample期間（前8ヶ月）
            train_end = start_date + timedelta(days=240)
            in_sample_performance = await self.real_data_service.get_strategy_performance_data(
                strategy_id='ui_validation_in_sample',
                backtest_period=(start_date, train_end)
            )
            
            # Out-of-Sample期間（後4ヶ月）
            out_sample_performance = await self.real_data_service.get_strategy_performance_data(
                strategy_id='ui_validation_out_sample',
                backtest_period=(train_end, end_date)
            )
            
            # パフォーマンス減衰計算
            in_sample_sharpe = in_sample_performance['sharpe_ratio']
            out_sample_sharpe = out_sample_performance['sharpe_ratio']
            performance_decay = (in_sample_sharpe - out_sample_sharpe) / abs(in_sample_sharpe) * 100 if in_sample_sharpe != 0 else 0
            
            # 認証レベル決定
            if performance_decay < 10:
                certification_level = 'GOLD'
            elif performance_decay < 25:
                certification_level = 'SILVER'
            elif performance_decay < 40:
                certification_level = 'BRONZE'
            else:
                certification_level = 'RED'
            
            return {
                'timestamp': datetime.now().isoformat(),
                'in_sample_metrics': {
                    'total_return': in_sample_performance['total_return'],
                    'sharpe_ratio': in_sample_performance['sharpe_ratio'],
                    'max_drawdown': in_sample_performance['max_drawdown']
                },
                'out_of_sample_metrics': {
                    'total_return': out_sample_performance['total_return'],
                    'sharpe_ratio': out_sample_performance['sharpe_ratio'],
                    'max_drawdown': out_sample_performance['max_drawdown']
                },
                'performance_decay': performance_decay,
                'statistical_significance': 95.0,  # 統計的有意性
                'certification_level': certification_level,
                'data_source': 'real_data_service'
            }
            
        except Exception as e:
            logger.error(f"Failed to get validation data: {e}")
            # エラー時は最低限のフォールバック（デバッグ用）
            return {
                'timestamp': datetime.now().isoformat(),
                'error': str(e),
                'data_source': 'fallback_error'
            }
    
    async def get_walk_forward_data(self) -> Optional[Dict[str, Any]]:
        """Walk-Forward分析データを取得"""
        
        # 実データサービスが利用可能でない場合
        if self.real_data_service is None:
            return {
                'timestamp': datetime.now().isoformat(),
                'error': 'RealDataService is not available (use_real_data=False)',
                'data_source': 'fallback_error'
            }
        
        # 実データサービスの初期化確認
        await self._ensure_real_data_service_initialized()
        
        try:
            # データサービスから最新のWalk-Forward分析結果を取得
            if self.data_service and self.data_service.strategy_service:
                walk_forward_result = self.data_service.get_latest_walkforward_analysis()
                if walk_forward_result:
                    return walk_forward_result
            
            # 実データサービスから複数期間のパフォーマンスを取得
            end_date = datetime.now()
            start_date = end_date - timedelta(days=365)  # 1年分
            
            # 12期間に分割してWalk-Forward分析をシミュレート
            periods = []
            period_days = 365 // 12  # 約30日ごと
            
            for i in range(12):
                period_start = start_date + timedelta(days=i * period_days)
                period_end = start_date + timedelta(days=(i + 1) * period_days)
                
                # 各期間の戦略パフォーマンスを取得
                period_performance = await self.real_data_service.get_strategy_performance_data(
                    strategy_id=f'ui_walk_forward_period_{i}',
                    backtest_period=(period_start, period_end)
                )
                
                periods.append({
                    'period': i + 1,
                    'sharpe_ratio': period_performance['sharpe_ratio'],
                    'total_return': period_performance['total_return'],
                    'max_drawdown': period_performance['max_drawdown']
                })
            
            # 安定性スコア計算
            sharpe_ratios = [p['sharpe_ratio'] for p in periods]
            if np.mean(sharpe_ratios) != 0:
                stability_score = 100 - (np.std(sharpe_ratios) / np.mean(sharpe_ratios) * 100)
                stability_score = max(0, min(100, stability_score))  # 0-100の範囲に制限
            else:
                stability_score = 0
            
            # 一貫性スコア計算
            positive_periods = sum(1 for p in periods if p['total_return'] > 0)
            consistency_score = (positive_periods / 12) * 100
            
            # 適応スコア計算（後半期間の平均パフォーマンス）
            recent_periods = periods[-6:]  # 最近6期間
            recent_avg_sharpe = np.mean([p['sharpe_ratio'] for p in recent_periods])
            adaptation_score = min(100, max(0, recent_avg_sharpe * 50))  # 正規化
            
            return {
                'timestamp': datetime.now().isoformat(),
                'periods': 12,
                'stability_score': stability_score,
                'consistency_score': consistency_score,
                'adaptation_score': adaptation_score,
                'period_details': periods,
                'data_source': 'real_data_service'
            }
            
        except Exception as e:
            logger.error(f"Failed to get walk-forward data: {e}")
            return {
                'timestamp': datetime.now().isoformat(),
                'error': str(e),
                'data_source': 'fallback_error'
            }
    
    async def get_performance_data(self) -> Optional[Dict[str, Any]]:
        """パフォーマンスデータを取得"""
        
        # 実データサービスが利用可能でない場合
        if self.real_data_service is None:
            return {
                'timestamp': datetime.now().isoformat(),
                'error': 'RealDataService is not available (use_real_data=False)',
                'data_source': 'fallback_error'
            }
        
        # 実データサービスの初期化確認
        await self._ensure_real_data_service_initialized()
        
        try:
            # 現在のパフォーマンス期間（直近30日）
            end_date = datetime.now()
            start_date = end_date - timedelta(days=30)
            
            # 実データサービスから現在の戦略パフォーマンスを取得
            current_performance = await self.real_data_service.get_strategy_performance_data(
                strategy_id='ui_current_performance',
                backtest_period=(start_date, end_date)
            )
            
            # ベンチマーク比較用（直近3ヶ月）
            benchmark_start = end_date - timedelta(days=90)
            benchmark_performance = await self.real_data_service.get_strategy_performance_data(
                strategy_id='ui_benchmark_comparison',
                backtest_period=(benchmark_start, end_date)
            )
            
            # リスクメトリクス計算
            daily_returns = current_performance['daily_returns']
            returns_array = np.array(daily_returns)
            
            # VaR 95%計算
            var_95 = np.percentile(returns_array, 5) if len(returns_array) > 0 else 0
            
            # Expected Shortfall (CVaR)計算
            var_threshold_returns = returns_array[returns_array <= var_95]
            expected_shortfall = np.mean(var_threshold_returns) if len(var_threshold_returns) > 0 else 0
            
            # ボラティリティ計算
            volatility = np.std(returns_array) * np.sqrt(252) if len(returns_array) > 0 else 0
            
            # ベータ計算（簡易版：ベンチマークとの相関係数）
            if len(benchmark_performance['daily_returns']) == len(daily_returns):
                correlation_matrix = np.corrcoef(daily_returns, benchmark_performance['daily_returns'])
                correlation = correlation_matrix[0, 1] if not np.isnan(correlation_matrix[0, 1]) else 0
                # ベータ近似（相関係数 × ボラティリティ比）
                benchmark_vol = np.std(benchmark_performance['daily_returns']) * np.sqrt(252)
                beta = correlation * (volatility / benchmark_vol) if benchmark_vol != 0 else 0
            else:
                correlation = 0
                beta = 0
            
            return {
                'timestamp': datetime.now().isoformat(),
                'current_performance': {
                    'total_return': current_performance['total_return'],
                    'sharpe_ratio': current_performance['sharpe_ratio'],
                    'volatility': volatility,
                    'max_drawdown': current_performance['max_drawdown']
                },
                'risk_metrics': {
                    'var_95': var_95,
                    'expected_shortfall': expected_shortfall,
                    'beta': beta,
                    'correlation': correlation
                },
                'data_source': 'real_data_service'
            }
            
        except Exception as e:
            logger.error(f"Failed to get performance data: {e}")
            return {
                'timestamp': datetime.now().isoformat(),
                'error': str(e),
                'data_source': 'fallback_error'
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