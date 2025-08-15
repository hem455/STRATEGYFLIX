"""
実データサービス

統合・E2Eテスト用の実データ統合を提供
設計方針に従った実データ統合またはフォールバック機能
"""

import os
import asyncio
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, List, Union
from datetime import datetime, timedelta
import logging
from dataclasses import dataclass

from .websocket_integration import WebSocketIntegrationManager, IntegrationConfig
from .websocket_manager import WebSocketConfig
from .api_anomaly_detector import AnomalyDetectionConfig
from .realtime_data_persister import PersistenceConfig
from .timeseries_manager import TimeSeriesManager
from ..core.config import DatabaseConfig
from ..core.exceptions import DataError

logger = logging.getLogger(__name__)

# モジュールレベルのロック（レースコンディション対策）
_real_data_service_lock = asyncio.Lock()


@dataclass
class RealDataConfig:
    """実データサービス設定"""
    use_real_data: bool = False  # 環境変数 STRATEGYFLIX_USE_REAL_DATA で制御
    fallback_to_historical: bool = True
    historical_data_days: int = 365
    symbols: List[str] = None
    
    def __post_init__(self):
        # 環境変数での制御
        env_real_data = os.getenv('STRATEGYFLIX_USE_REAL_DATA', 'false').lower()
        self.use_real_data = env_real_data in ('true', '1', 'yes')
        
        if self.symbols is None:
            self.symbols = ['BTC_JPY', 'ETH_JPY']


class RealDataService:
    """
    実データサービス
    
    統合・E2Eテスト用の実データ統合を提供
    設計方針: 実データ統合 OR 固定値フォールバック
    """
    
    def __init__(self, config: Optional[RealDataConfig] = None):
        self.config = config or RealDataConfig()
        
        # データベース接続設定の検証と設定
        database_url = os.getenv('DATABASE_URL')
        redis_url = os.getenv('REDIS_URL')
        
        if not database_url:
            raise ValueError("DATABASE_URL environment variable must be set for database connection")
        if not redis_url:
            raise ValueError("REDIS_URL environment variable must be set for Redis connection")
        
        # DatabaseConfig作成（環境変数から取得）
        db_config = DatabaseConfig(
            postgres_url=database_url,
            redis_url=redis_url,
            max_connections=5,
            connection_timeout=30
        )
        
        self.timeseries_manager = TimeSeriesManager(db_config)
        self.websocket_integration: Optional[WebSocketIntegrationManager] = None
        self.is_initialized = False
        
        logger.info(f"RealDataService initialized: use_real_data={self.config.use_real_data}")
    
    async def initialize(self):
        """サービス初期化"""
        try:
            if self.config.use_real_data:
                await self._initialize_real_data_integration()
            else:
                await self._initialize_fallback_data()
            
            self.is_initialized = True
            logger.info("RealDataService initialization completed")
            
        except Exception as e:
            logger.error(f"RealDataService initialization failed: {e}")
            if self.config.fallback_to_historical:
                logger.info("Falling back to historical data")
                await self._initialize_fallback_data()
                self.is_initialized = True
            else:
                raise DataError(f"Real data initialization failed: {e}")
    
    async def _initialize_real_data_integration(self):
        """実データ統合の初期化"""
        logger.info("Initializing real data integration with GMO Coin API")
        
        # GMO APIキーとシークレットの検証
        api_key = os.getenv('GMO_API_KEY')
        api_secret = os.getenv('GMO_API_SECRET')
        
        if not api_key or not api_secret:
            raise ValueError("GMO_API_KEY and GMO_API_SECRET environment variables must be set when real data integration is enabled")
        
        if not api_key.strip() or not api_secret.strip():
            raise ValueError("GMO_API_KEY and GMO_API_SECRET cannot be empty strings")
        
        # GMOコインAPI統合設定
        websocket_config = WebSocketConfig(
            public_ws_url="wss://api.coin.z.com/ws/public/v1",
            private_ws_url="wss://api.coin.z.com/ws/private/v1",
            api_key=api_key,
            api_secret=api_secret,
            channels=['ticker', 'orderbooks', 'trades']
        )
        
        anomaly_config = AnomalyDetectionConfig(
            enable_rate_limit_detection=True,
            enable_response_time_monitoring=True,
            max_response_time=5.0,
            rate_limit_threshold=100
        )
        
        persistence_config = PersistenceConfig(
            enable_db_storage=True,
            enable_file_backup=True,
            backup_interval_minutes=60
        )
        
        integration_config = IntegrationConfig(
            websocket_config=websocket_config,
            anomaly_config=anomaly_config,
            persistence_config=persistence_config
        )
        
        self.websocket_integration = WebSocketIntegrationManager(integration_config)
        await self.websocket_integration.start()
    
    async def _initialize_fallback_data(self):
        """フォールバックデータの初期化"""
        logger.info("Initializing fallback historical data")
        
        # フォールバック用の最低限サンプルデータを生成
        logger.info("Generating fallback sample data...")
        await self._generate_minimal_sample_data()
    
    async def _generate_minimal_sample_data(self):
        """最低限のサンプルデータ生成（テスト用フォールバック）"""
        logger.info("Generating minimal sample data for testing")
        
        # 実運用想定のデータ構造（固定値パターン）
        end_date = datetime.now()
        start_date = end_date - timedelta(days=self.config.historical_data_days)
        
        for symbol in self.config.symbols:
            # 実際のBTC価格パターンを模擬した固定値生成
            sample_data = self._create_realistic_fixed_data(
                symbol=symbol,
                start_date=start_date,
                end_date=end_date
            )
            
            # TimeSeriesManagerに保存
            self.timeseries_manager.store_ohlcv_data(symbol, sample_data)
    
    def _create_realistic_fixed_data(self, symbol: str, start_date: datetime, end_date: datetime) -> pd.DataFrame:
        """
        実際の価格パターンを模擬した固定値データを生成
        ランダム性を排除し、予測可能なパターンを使用
        """
        periods = int((end_date - start_date).total_seconds() / 3600)  # 1時間間隔
        dates = pd.date_range(start=start_date, end=end_date, freq='1h')[:periods]
        
        # BTC基準価格（実際の価格レンジを参考）
        if symbol == 'BTC_JPY':
            base_price = 4500000  # 450万円
            price_variation = 500000  # ±50万円の変動
        elif symbol == 'ETH_JPY':
            base_price = 300000  # 30万円
            price_variation = 50000  # ±5万円の変動
        else:
            base_price = 100000
            price_variation = 10000
        
        # 固定パターンでの価格変動生成（ランダム性なし）
        prices = []
        for i in range(periods):
            # サイン波 + 長期トレンド + 日次変動の組み合わせ
            daily_cycle = np.sin(2 * np.pi * i / 24) * 0.02  # 日次サイクル
            weekly_cycle = np.sin(2 * np.pi * i / (24 * 7)) * 0.05  # 週次サイクル
            trend = (i / periods) * 0.3  # 長期上昇トレンド
            noise = ((i * 17) % 100 - 50) / 1000  # 決定論的な「ノイズ」
            
            price_factor = 1 + daily_cycle + weekly_cycle + trend + noise
            current_price = base_price * price_factor
            prices.append(current_price)
        
        # OHLCV構造（DatetimeIndexを使用）
        df = pd.DataFrame({
            'open': prices,
            'high': [p * (1 + (i % 17) * 0.0001) for i, p in enumerate(prices)],
            'low': [p * (1 - (i % 19) * 0.0001) for i, p in enumerate(prices)],
            'close': prices,
            'volume': [100000 + (i % 50) * 2000 for i in range(periods)]  # 固定ボリュームパターン
        }, index=dates)  # DatetimeIndexを設定
        
        return df
    
    async def get_market_data(self, 
                             symbol: str, 
                             start_date: datetime, 
                             end_date: datetime) -> pd.DataFrame:
        """
        市場データ取得
        
        Args:
            symbol: 通貨ペア
            start_date: 開始日時
            end_date: 終了日時
            
        Returns:
            市場データ（OHLCV）
        """
        if not self.is_initialized:
            await self.initialize()
        
        try:
            if self.config.use_real_data and self.websocket_integration:
                # 実データから取得
                return await self._get_real_market_data(symbol, start_date, end_date)
            else:
                # フォールバックデータから取得
                return await self._get_fallback_market_data(symbol, start_date, end_date)
                
        except Exception as e:
            logger.error(f"Failed to get market data for {symbol}: {e}")
            # フォールバックに切り替え
            return await self._get_fallback_market_data(symbol, start_date, end_date)
    
    async def _get_real_market_data(self, symbol: str, start_date: datetime, end_date: datetime) -> pd.DataFrame:
        """実データから市場データを取得"""
        # TimeSeriesManagerから履歴データを取得
        return self.timeseries_manager.get_ohlcv_data(symbol, start_date, end_date)
    
    async def _get_fallback_market_data(self, symbol: str, start_date: datetime, end_date: datetime) -> pd.DataFrame:
        """フォールバックデータから市場データを取得"""
        return self.timeseries_manager.get_ohlcv_data(symbol, start_date, end_date)
    
    async def get_strategy_performance_data(self, 
                                          strategy_id: str,
                                          backtest_period: tuple) -> Dict[str, Any]:
        """
        戦略パフォーマンスデータ取得
        
        実際のバックテストエンジンまたはフォールバック結果を返す
        """
        if not self.is_initialized:
            await self.initialize()
        
        start_date, end_date = backtest_period
        
        if self.config.use_real_data:
            # 実際のバックテストを実行
            return await self._run_real_backtest(strategy_id, start_date, end_date)
        else:
            # 固定値フォールバック
            return self._generate_fallback_performance(strategy_id, start_date, end_date)
    
    async def _run_real_backtest(self, strategy_id: str, start_date: datetime, end_date: datetime) -> Dict[str, Any]:
        """実際のバックテスト実行"""
        # TODO: 実際のvectorbt統合バックテストエンジンとの統合
        # 現在はフォールバックを返す
        logger.warning(f"Real backtest not yet implemented for {strategy_id}, using fallback")
        return self._generate_fallback_performance(strategy_id, start_date, end_date)
    
    def _generate_fallback_performance(self, strategy_id: str, start_date: datetime, end_date: datetime) -> Dict[str, Any]:
        """フォールバック戦略パフォーマンス生成"""
        days = (end_date - start_date).days
        
        # 実運用想定の固定値パフォーマンス生成
        base_return = 0.0015  # 日次 0.15%
        returns = []
        
        for i in range(days):
            # 決定論的なパフォーマンス変動
            cycle_factor = np.sin(2 * np.pi * i / 30)  # 月次サイクル
            trend_factor = 1 - (i / days) * 0.2  # パフォーマンス減衰
            daily_return = base_return * (1 + cycle_factor * 0.5) * trend_factor
            returns.append(daily_return)
        
        return {
            'strategy_id': strategy_id,
            'period': {'start': start_date, 'end': end_date},
            'daily_returns': returns,
            'total_return': sum(returns),
            'sharpe_ratio': np.mean(returns) / np.std(returns) * np.sqrt(252) if np.std(returns) > 0 else 0,
            'max_drawdown': min(np.minimum.accumulate(returns)) if returns else 0,
            'data_source': 'fallback_fixed_values'
        }
    
    async def cleanup(self):
        """サービスのクリーンアップ"""
        if self.websocket_integration:
            await self.websocket_integration.stop()
        
        logger.info("RealDataService cleanup completed")


# Singleton instance for global access
_real_data_service: Optional[RealDataService] = None

async def get_real_data_service() -> RealDataService:
    """実データサービスのグローバルインスタンス取得"""
    global _real_data_service
    
    if _real_data_service is None:
        async with _real_data_service_lock:
            # ロック内で再度チェック（ダブルチェックパターン）
            if _real_data_service is None:
                _real_data_service = RealDataService()
                await _real_data_service.initialize()
    
    return _real_data_service