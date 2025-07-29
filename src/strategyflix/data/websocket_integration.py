"""
WebSocket統合マネージャー

WebSocketManager、異常検知、データ永続化を統合し、
Phase 7の完全な機能を提供する統合クラス
"""

import asyncio
import logging
import time
from typing import Optional, Dict, Any, Callable, List
from datetime import datetime
from dataclasses import dataclass

from .websocket_manager import WebSocketManager, WebSocketConfig, MessageType
from .api_anomaly_detector import (
    APIAnomalyDetector, 
    AnomalyDetectionConfig, 
    ProtectionAction
)
from .realtime_data_persister import (
    RealtimeDataPersister, 
    PersistenceConfig
)
from .timeseries_manager import TimeSeriesManager
from ..core.exceptions import ConnectionError, TradingExecutionError
from ..core.error_handling import with_error_handling, ErrorSeverity

logger = logging.getLogger(__name__)


@dataclass
class IntegrationConfig:
    """統合設定"""
    websocket_config: WebSocketConfig
    anomaly_config: AnomalyDetectionConfig
    persistence_config: PersistenceConfig
    
    # 統合設定
    enable_anomaly_detection: bool = True
    enable_data_persistence: bool = True
    auto_emergency_stop: bool = True
    
    # 監視対象チャンネル
    monitor_channels: List[str] = None
    
    def __post_init__(self):
        if self.monitor_channels is None:
            self.monitor_channels = ['ticker', 'orderbooks', 'trades', 'executions']


class WebSocketIntegrationManager:
    """
    WebSocket統合マネージャー
    
    Phase 7の全機能を統合し、GMOコイン WebSocket APIの
    完全な実装を提供する
    """
    
    def __init__(
        self,
        config: IntegrationConfig,
        timeseries_manager: Optional[TimeSeriesManager] = None
    ):
        self.config = config
        
        # コア コンポーネント
        self.ws_manager = WebSocketManager(config.websocket_config)
        
        if config.enable_anomaly_detection:
            self.anomaly_detector = APIAnomalyDetector(config.anomaly_config)
        else:
            self.anomaly_detector = None
        
        if config.enable_data_persistence and timeseries_manager:
            self.data_persister = RealtimeDataPersister(
                timeseries_manager, 
                config.persistence_config
            )
        else:
            self.data_persister = None
        
        # 状態管理
        self.is_running = False
        self.is_trading_enabled = True
        
        # カスタムハンドラー
        self.custom_handlers: Dict[MessageType, List[Callable]] = {}
        
        # 統計情報
        self.integration_stats = {
            'start_time': None,
            'total_messages_processed': 0,
            'orders_executed': 0,
            'anomalies_detected': 0,
            'emergency_stops': 0
        }
        
        # タイムスタンプ追跡（異常検知精度向上用）
        self.last_message_timestamp = None
        self.order_start_times = {}  # 注文ID -> 開始時刻
        
        self._setup_integration()
        
        logger.info("WebSocketIntegrationManager initialized")
    
    def _setup_integration(self) -> None:
        """統合セットアップ"""
        
        # 基本メッセージハンドラーを設定
        self._setup_message_handlers()
        
        # 異常検知統合
        if self.anomaly_detector:
            self._setup_anomaly_integration()
        
        # データ永続化統合
        if self.data_persister:
            self._setup_persistence_integration()
    
    def _setup_message_handlers(self) -> None:
        """基本メッセージハンドラーをセットアップ"""
        
        # 各メッセージタイプにハンドラーを登録
        self.ws_manager.add_message_handler(
            MessageType.TICKER, 
            self._handle_ticker_message
        )
        
        self.ws_manager.add_message_handler(
            MessageType.ORDERBOOKS, 
            self._handle_orderbook_message
        )
        
        self.ws_manager.add_message_handler(
            MessageType.TRADES, 
            self._handle_trade_message
        )
        
        self.ws_manager.add_message_handler(
            MessageType.EXECUTIONS, 
            self._handle_execution_message
        )
        
        self.ws_manager.add_message_handler(
            MessageType.ORDER_RESPONSE, 
            self._handle_order_response
        )
        
        self.ws_manager.add_message_handler(
            MessageType.ERROR, 
            self._handle_error_message
        )
    
    def _setup_anomaly_integration(self) -> None:
        """異常検知統合をセットアップ"""
        
        # 保護アクションハンドラーを登録
        self.anomaly_detector.add_action_handler(
            ProtectionAction.EMERGENCY_STOP,
            self._handle_emergency_stop
        )
        
        self.anomaly_detector.add_action_handler(
            ProtectionAction.PAUSE_TRADING,
            self._handle_trading_pause
        )
        
        self.anomaly_detector.add_action_handler(
            ProtectionAction.THROTTLE,
            self._handle_throttling
        )
    
    def _setup_persistence_integration(self) -> None:
        """データ永続化統合をセットアップ"""
        
        # 永続化の設定は既に完了
        # メッセージハンドラー内で自動的にデータが送信される
        pass
    
    @with_error_handling(error_code="INTEGRATION_START_ERROR", severity=ErrorSeverity.HIGH)
    async def start(self) -> None:
        """統合システムを開始"""
        
        if self.is_running:
            logger.warning("Integration manager is already running")
            return
        
        logger.info("Starting WebSocket integration")
        
        try:
            # 異常検知開始
            if self.anomaly_detector:
                await self.anomaly_detector.start_monitoring()
                logger.info("Anomaly detection started")
            
            # データ永続化開始
            if self.data_persister:
                await self.data_persister.start()
                logger.info("Data persistence started")
            
            # WebSocket接続開始
            await self.ws_manager.start()
            logger.info("WebSocket connection started")
            
            # デフォルトチャンネルを購読
            await self._subscribe_default_channels()
            
            self.is_running = True
            self.integration_stats['start_time'] = datetime.now()
            
            logger.info("WebSocket integration fully operational")
            
        except Exception as e:
            logger.error(f"Failed to start integration: {e}")
            await self.stop()  # クリーンアップ
            raise
    
    async def stop(self) -> None:
        """統合システムを停止"""
        
        if not self.is_running:
            logger.warning("Integration manager is not running")
            return
        
        logger.info("Stopping WebSocket integration")
        
        self.is_running = False
        
        try:
            # WebSocket接続停止
            await self.ws_manager.stop()
            
            # データ永続化停止
            if self.data_persister:
                await self.data_persister.stop()
            
            # 異常検知停止
            if self.anomaly_detector:
                await self.anomaly_detector.stop_monitoring()
            
            logger.info("WebSocket integration stopped")
            
        except Exception as e:
            logger.error(f"Error during integration shutdown: {e}")
    
    async def _subscribe_default_channels(self) -> None:
        """デフォルトチャンネルを購読"""
        
        for channel in self.config.monitor_channels:
            try:
                await self.ws_manager.subscribe_channel(channel, "BTC_JPY")
                logger.info(f"Subscribed to {channel} channel")
            except Exception as e:
                logger.warning(f"Failed to subscribe to {channel}: {e}")
    
    # メッセージハンドラー
    
    async def _handle_ticker_message(self, data: Dict[str, Any], source: str) -> None:
        """ティッカーメッセージ処理"""
        
        try:
            self.integration_stats['total_messages_processed'] += 1
            
            # レスポンス時間を記録（異常検知用）
            if self.anomaly_detector:
                current_time = time.time()
                
                # 実際のメッセージ間隔を計算
                if self.last_message_timestamp is not None:
                    message_interval = current_time - self.last_message_timestamp
                    # 異常値（例：10秒以上）を除外
                    if message_interval < 10.0:
                        self.anomaly_detector.record_response_time(message_interval)
                    else:
                        # 初回メッセージや異常な間隔の場合はデフォルト値を使用
                        self.anomaly_detector.record_response_time(0.1)
                else:
                    # 初回メッセージの場合はデフォルト値を使用
                    self.anomaly_detector.record_response_time(0.1)
                
                # タイムスタンプを更新
                self.last_message_timestamp = current_time
            
            # データ永続化
            if self.data_persister:
                symbol = data.get('symbol', 'BTC_JPY')
                self.data_persister.add_market_data(
                    symbol=symbol,
                    data_type='ticker',
                    data=data
                )
            
            # カスタムハンドラーを実行
            await self._execute_custom_handlers(MessageType.TICKER, data, source)
            
            logger.debug(f"Processed ticker data for {data.get('symbol', 'unknown')}")
            
        except Exception as e:
            logger.error(f"Error handling ticker message: {e}")
            if self.anomaly_detector:
                self.anomaly_detector.record_error('ticker_processing_error', {'error': str(e)})
    
    async def _handle_orderbook_message(self, data: Dict[str, Any], source: str) -> None:
        """オーダーブックメッセージ処理"""
        
        try:
            self.integration_stats['total_messages_processed'] += 1
            
            # データ永続化
            if self.data_persister:
                symbol = data.get('symbol', 'BTC_JPY')
                self.data_persister.add_market_data(
                    symbol=symbol,
                    data_type='orderbooks',
                    data=data
                )
            
            # カスタムハンドラーを実行
            await self._execute_custom_handlers(MessageType.ORDERBOOKS, data, source)
            
        except Exception as e:
            logger.error(f"Error handling orderbook message: {e}")
            if self.anomaly_detector:
                self.anomaly_detector.record_error('orderbook_processing_error')
    
    async def _handle_trade_message(self, data: Dict[str, Any], source: str) -> None:
        """取引メッセージ処理"""
        
        try:
            self.integration_stats['total_messages_processed'] += 1
            
            # データ永続化
            if self.data_persister:
                symbol = data.get('symbol', 'BTC_JPY')
                self.data_persister.add_market_data(
                    symbol=symbol,
                    data_type='trades',
                    data=data
                )
            
            # カスタムハンドラーを実行
            await self._execute_custom_handlers(MessageType.TRADES, data, source)
            
        except Exception as e:
            logger.error(f"Error handling trade message: {e}")
            if self.anomaly_detector:
                self.anomaly_detector.record_error('trade_processing_error')
    
    async def _handle_execution_message(self, data: Dict[str, Any], source: str) -> None:
        """約定メッセージ処理"""
        
        try:
            self.integration_stats['total_messages_processed'] += 1
            
            # データ永続化
            if self.data_persister:
                symbol = data.get('symbol', 'BTC_JPY')
                self.data_persister.add_market_data(
                    symbol=symbol,
                    data_type='executions',
                    data=data
                )
            
            # カスタムハンドラーを実行
            await self._execute_custom_handlers(MessageType.EXECUTIONS, data, source)
            
        except Exception as e:
            logger.error(f"Error handling execution message: {e}")
            if self.anomaly_detector:
                self.anomaly_detector.record_error('execution_processing_error')
    
    async def _handle_order_response(self, data: Dict[str, Any], source: str) -> None:
        """注文応答処理"""
        
        try:
            # 注文成功/失敗を記録
            success = data.get('status') == 'success'
            
            # 実際の実行時間を計算
            order_id = data.get('clientOrderId') or data.get('orderId')
            execution_time = 0.5  # デフォルト値
            
            if order_id and order_id in self.order_start_times:
                start_time = self.order_start_times[order_id]
                current_time = time.time()
                execution_time = current_time - start_time
                
                # 異常値（例：60秒以上）を除外
                if execution_time > 60.0:
                    execution_time = 0.5  # デフォルト値に戻す
                
                # 記録を削除（メモリリーク防止）
                del self.order_start_times[order_id]
            
            if self.anomaly_detector:
                self.anomaly_detector.record_order_event(
                    success=success,
                    execution_time=execution_time,
                    details=data
                )
            
            if success:
                self.integration_stats['orders_executed'] += 1
            
            # カスタムハンドラーを実行
            await self._execute_custom_handlers(MessageType.ORDER_RESPONSE, data, source)
            
            logger.info(f"Order response: {data.get('clientOrderId')} - {data.get('status')}")
            
        except Exception as e:
            logger.error(f"Error handling order response: {e}")
    
    async def _handle_error_message(self, data: Dict[str, Any], source: str) -> None:
        """エラーメッセージ処理"""
        
        try:
            error_type = data.get('error', 'unknown_error')
            error_message = data.get('message', 'No error message')
            
            logger.warning(f"WebSocket error received: {error_type} - {error_message}")
            
            # 異常検知にエラーを記録
            if self.anomaly_detector:
                self.anomaly_detector.record_error(
                    error_type=error_type,
                    details={'message': error_message, 'source': source}
                )
            
            # カスタムハンドラーを実行
            await self._execute_custom_handlers(MessageType.ERROR, data, source)
            
        except Exception as e:
            logger.error(f"Error handling error message: {e}")
    
    async def _execute_custom_handlers(
        self, 
        message_type: MessageType, 
        data: Dict[str, Any], 
        source: str
    ) -> None:
        """カスタムハンドラーを実行"""
        
        handlers = self.custom_handlers.get(message_type, [])
        
        for handler in handlers:
            try:
                if asyncio.iscoroutinefunction(handler):
                    await handler(data, source)
                else:
                    handler(data, source)
            except Exception as e:
                logger.error(f"Error in custom handler: {e}")
    
    # 保護アクションハンドラー
    
    async def _handle_emergency_stop(self, action: ProtectionAction, anomalies: List[Any]) -> None:
        """緊急停止処理"""
        
        logger.critical("EMERGENCY STOP TRIGGERED by anomaly detection")
        
        # 取引を無効化
        self.is_trading_enabled = False
        
        # 統計更新
        self.integration_stats['emergency_stops'] += 1
        
        # システム停止（設定に応じて）
        if self.config.auto_emergency_stop:
            logger.critical("Auto emergency stop - shutting down integration")
            await self.stop()
    
    async def _handle_trading_pause(self, action: ProtectionAction, anomalies: List[Any]) -> None:
        """取引一時停止処理"""
        
        logger.warning("Trading paused due to anomaly detection")
        self.is_trading_enabled = False
    
    async def _handle_throttling(self, action: ProtectionAction, anomalies: List[Any]) -> None:
        """スロットリング処理"""
        
        logger.warning("API throttling activated")
        # スロットリングの実装（必要に応じて）
    
    # パブリック API
    
    def add_custom_handler(
        self, 
        message_type: MessageType, 
        handler: Callable
    ) -> None:
        """カスタムメッセージハンドラーを追加"""
        
        if message_type not in self.custom_handlers:
            self.custom_handlers[message_type] = []
        
        self.custom_handlers[message_type].append(handler)
        logger.info(f"Added custom handler for {message_type.value}")
    
    def remove_custom_handler(
        self, 
        message_type: MessageType, 
        handler: Callable
    ) -> None:
        """カスタムメッセージハンドラーを削除"""
        
        try:
            self.custom_handlers[message_type].remove(handler)
            logger.info(f"Removed custom handler for {message_type.value}")
        except (KeyError, ValueError):
            logger.warning(f"Handler not found for {message_type.value}")
    
    async def place_order(
        self,
        order_type: str,
        side: str,
        symbol: str,
        size: float,
        price: Optional[float] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """注文実行（取引有効性チェック付き)"""
        
        if not self.is_trading_enabled:
            raise TradingExecutionError(
                "Trading is currently disabled due to anomaly detection"
            )
        
        if not self.ws_manager.is_connected():
            raise ConnectionError("WebSocket is not connected")
        
        # 注文開始時刻を記録（異常検知精度向上用）
        order_start_time = time.time()
        
        try:
            result = await self.ws_manager.place_order(
                order_type=order_type,
                side=side,
                symbol=symbol,
                size=size,
                price=price,
                **kwargs
            )
            
            # 注文IDを取得して開始時刻を記録
            order_id = result.get('clientOrderId') or result.get('orderId')
            if order_id:
                self.order_start_times[order_id] = order_start_time
            
            return result
            
        except Exception as e:
            # エラーが発生した場合も注文IDがあれば記録を試行
            if 'orderId' in kwargs:
                self.order_start_times[kwargs['orderId']] = order_start_time
            raise
    
    def get_integration_status(self) -> Dict[str, Any]:
        """統合システムの状態を取得"""
        
        status = {
            'is_running': self.is_running,
            'is_trading_enabled': self.is_trading_enabled,
            'start_time': self.integration_stats['start_time'].isoformat() if self.integration_stats['start_time'] else None,
            'websocket': self.ws_manager.get_connection_info(),
            'statistics': self.integration_stats.copy()
        }
        
        if self.anomaly_detector:
            status['anomaly_detection'] = {
                'current_level': self.anomaly_detector.current_level.value,
                'is_emergency_stopped': self.anomaly_detector.is_emergency_stopped,
                'health_metrics': self.anomaly_detector.get_current_health().__dict__
            }
        
        if self.data_persister:
            status['data_persistence'] = self.data_persister.get_status()
        
        return status
    
    def reset_trading_state(self) -> None:
        """取引状態をリセット"""
        
        self.is_trading_enabled = True
        
        if self.anomaly_detector:
            self.anomaly_detector.reset_protection_state()
        
        logger.info("Trading state reset to enabled")
    
    async def emergency_shutdown(self, reason: str) -> None:
        """緊急シャットダウン"""
        
        logger.critical(f"EMERGENCY SHUTDOWN: {reason}")
        
        if self.anomaly_detector:
            self.anomaly_detector.force_emergency_stop(reason)
        
        await self.stop()