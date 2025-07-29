"""
GMOコイン WebSocket API接続管理

WebSocket接続の管理、自動再接続、接続状態監視機能を提供
"""

import asyncio
import json
import logging
import threading
import time
import websockets
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Callable, Any, Union
from dataclasses import dataclass, field
from enum import Enum
import ssl
import hmac
import hashlib
import base64
from urllib.parse import urlencode

from ..core.exceptions import ConnectionError, DataError, TradingExecutionError
from ..core.error_handling import (
    with_error_handling,
    ErrorSeverity,
    CircuitBreaker,
    ErrorCollector,
    CircuitBreakerOpenError
)

logger = logging.getLogger(__name__)

# CircuitBreakerデコレータを作成
circuit_breaker = CircuitBreaker(
    failure_threshold=5,
    recovery_timeout=60,
    expected_exception=Exception
)


class ConnectionState(Enum):
    """WebSocket接続状態"""
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    RECONNECTING = "reconnecting"
    ERROR = "error"
    CLOSED = "closed"


class MessageType(Enum):
    """メッセージタイプ"""
    TICKER = "ticker"
    ORDERBOOKS = "orderbooks"
    TRADES = "trades"
    ORDERS = "orders"
    POSITIONS = "positions"
    BALANCE = "balance"
    EXECUTIONS = "executions"
    ORDER_RESPONSE = "order_response"
    PING = "ping"
    PONG = "pong"
    ERROR = "error"


@dataclass
class WebSocketConfig:
    """WebSocket設定"""
    # GMOコイン WebSocket エンドポイント
    public_url: str = "wss://api.coin.z.com/ws/public/v1"
    private_url: str = "wss://api.coin.z.com/ws/private/v1"
    
    # 認証情報
    api_key: Optional[str] = None
    api_secret: Optional[str] = None
    
    # 接続設定
    ping_interval: int = 30  # ping間隔（秒）
    ping_timeout: int = 10   # pingタイムアウト（秒）
    close_timeout: int = 10  # 切断タイムアウト（秒）
    
    # 再接続設定
    max_reconnect_attempts: int = 10
    reconnect_delay: float = 1.0
    reconnect_backoff: float = 2.0
    max_reconnect_delay: float = 60.0
    
    # メッセージ処理設定
    message_queue_size: int = 1000
    heartbeat_timeout: int = 60  # ハートビートタイムアウト（秒）
    
    # SSL設定
    ssl_verify: bool = True


@dataclass
class ConnectionMetrics:
    """接続メトリクス"""
    connection_time: Optional[datetime] = None
    last_message_time: Optional[datetime] = None
    total_messages_received: int = 0
    total_messages_sent: int = 0
    reconnection_count: int = 0
    error_count: int = 0
    last_error: Optional[str] = None
    uptime_seconds: float = 0.0
    
    # 取引関連メトリクス
    orders_sent: int = 0
    orders_filled: int = 0
    orders_failed: int = 0
    api_response_times: List[float] = field(default_factory=list)
    last_api_response_time: Optional[float] = None
    
    def update_message_received(self):
        """受信メッセージを更新"""
        self.total_messages_received += 1
        self.last_message_time = datetime.now()
    
    def update_message_sent(self):
        """送信メッセージを更新"""
        self.total_messages_sent += 1
    
    def update_error(self, error_message: str):
        """エラーを更新"""
        self.error_count += 1
        self.last_error = error_message
    
    def update_reconnection(self):
        """再接続を更新"""
        self.reconnection_count += 1
    
    def update_order_sent(self):
        """注文送信を更新"""
        self.orders_sent += 1
    
    def update_order_filled(self):
        """注文約定を更新"""
        self.orders_filled += 1
    
    def update_order_failed(self):
        """注文失敗を更新"""
        self.orders_failed += 1
    
    def update_api_response_time(self, response_time: float):
        """API応答時間を更新"""
        self.api_response_times.append(response_time)
        self.last_api_response_time = response_time
        # 直近100件のみ保持
        if len(self.api_response_times) > 100:
            self.api_response_times = self.api_response_times[-100:]
    
    def calculate_uptime(self) -> float:
        """稼働時間を計算"""
        if self.connection_time:
            self.uptime_seconds = (datetime.now() - self.connection_time).total_seconds()
        return self.uptime_seconds


class WebSocketManager:
    """
    GMOコイン WebSocket接続管理クラス
    
    WebSocket接続の管理、自動再接続、状態監視機能を提供
    """
    
    def __init__(self, config: WebSocketConfig):
        self.config = config
        self.state = ConnectionState.DISCONNECTED
        self.metrics = ConnectionMetrics()
        
        # WebSocket接続
        self.websocket: Optional[websockets.WebSocketClientProtocol] = None
        self.public_websocket: Optional[websockets.WebSocketClientProtocol] = None
        self.private_websocket: Optional[websockets.WebSocketClientProtocol] = None
        
        # 非同期制御
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.connection_task: Optional[asyncio.Task] = None
        self.heartbeat_task: Optional[asyncio.Task] = None
        self.message_handler_task: Optional[asyncio.Task] = None
        
        # メッセージ処理
        self.message_queue = asyncio.Queue(maxsize=config.message_queue_size)
        self.message_handlers: Dict[MessageType, List[Callable]] = {
            msg_type: [] for msg_type in MessageType
        }
        
        # 状態管理
        self.is_running = False
        self.reconnect_attempts = 0
        self.last_heartbeat = datetime.now()
        
        # エラーハンドリング
        self.error_collector = ErrorCollector()
        self.circuit_breaker = CircuitBreaker(
            failure_threshold=5,
            recovery_timeout=30,
            expected_exception=(ConnectionError, websockets.exceptions.ConnectionClosed)
        )
        
        # スレッドセーフティ
        self._lock = threading.Lock()
        
        logger.info("WebSocketManager initialized")
    
    @with_error_handling(error_code="WEBSOCKET_START_ERROR", severity=ErrorSeverity.HIGH)
    async def start(self) -> None:
        """WebSocket接続を開始"""
        
        if self.is_running:
            logger.warning("WebSocket is already running")
            return
        
        self.is_running = True
        self.state = ConnectionState.CONNECTING
        
        try:
            # イベントループを取得
            self.loop = asyncio.get_event_loop()
            
            # 接続タスクを開始
            self.connection_task = self.loop.create_task(self._connection_manager())
            
            # メッセージハンドラータスクを開始
            self.message_handler_task = self.loop.create_task(self._message_handler())
            
            logger.info("WebSocket connection started")
            
        except Exception as e:
            self.is_running = False
            self.state = ConnectionState.ERROR
            self.metrics.update_error(str(e))
            logger.error(f"Failed to start WebSocket: {e}")
            raise ConnectionError(f"WebSocket start failed: {e}")
    
    @with_error_handling(error_code="WEBSOCKET_STOP_ERROR", severity=ErrorSeverity.MEDIUM)
    async def stop(self) -> None:
        """WebSocket接続を停止"""
        
        if not self.is_running:
            logger.warning("WebSocket is not running")
            return
        
        logger.info("Stopping WebSocket connection")
        
        self.is_running = False
        self.state = ConnectionState.DISCONNECTED
        
        # タスクをキャンセル
        tasks_to_cancel = [
            self.connection_task,
            self.heartbeat_task,
            self.message_handler_task
        ]
        
        for task in tasks_to_cancel:
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        
        # WebSocket接続を閉じる
        await self._close_connections()
        
        logger.info("WebSocket connection stopped")
    
    async def _connection_manager(self) -> None:
        """接続管理のメインループ"""
        
        while self.is_running:
            try:
                await self._connect()
                
                if self.state == ConnectionState.CONNECTED:
                    # ハートビートタスクを開始
                    self.heartbeat_task = self.loop.create_task(self._heartbeat_loop())
                    
                    # 接続が維持されている間待機
                    await self._wait_for_disconnection()
                
            except Exception as e:
                self.metrics.update_error(str(e))
                logger.error(f"Connection error: {e}")
                await self._handle_connection_error()
    
    @circuit_breaker
    async def _connect(self) -> None:
        """WebSocket接続を確立"""
        
        self.state = ConnectionState.CONNECTING
        logger.info("Attempting WebSocket connection")
        
        try:
            # SSL設定
            ssl_context = ssl.create_default_context() if self.config.ssl_verify else None
            
            # パブリック接続
            self.public_websocket = await websockets.connect(
                self.config.public_url,
                ssl=ssl_context,
                ping_interval=self.config.ping_interval,
                ping_timeout=self.config.ping_timeout,
                close_timeout=self.config.close_timeout
            )
            
            # プライベート接続（認証情報がある場合）
            if self.config.api_key and self.config.api_secret:
                self.private_websocket = await self._connect_private()
            
            # 接続成功
            self.state = ConnectionState.CONNECTED
            self.metrics.connection_time = datetime.now()
            self.reconnect_attempts = 0
            self.last_heartbeat = datetime.now()
            
            logger.info("WebSocket connection established")
            
            # 接続後の初期化
            await self._post_connection_setup()
            
        except Exception as e:
            self.state = ConnectionState.ERROR
            logger.error(f"WebSocket connection failed: {e}")
            raise ConnectionError(f"Connection failed: {e}")
    
    async def _connect_private(self) -> websockets.WebSocketClientProtocol:
        """プライベートWebSocket接続（認証付き）"""
        
        # GMOコイン認証用のヘッダーを生成
        timestamp = str(int(time.time() * 1000))
        method = "GET"
        endpoint = "/ws/private/v1"
        message = timestamp + method + endpoint
        
        signature = hmac.new(
            self.config.api_secret.encode('utf-8'),
            message.encode('utf-8'),
            hashlib.sha256
        ).hexdigest()
        
        headers = {
            "API-KEY": self.config.api_key,
            "API-TIMESTAMP": timestamp,
            "API-SIGN": signature
        }
        
        # SSL設定
        ssl_context = ssl.create_default_context() if self.config.ssl_verify else None
        
        return await websockets.connect(
            self.config.private_url,
            extra_headers=headers,
            ssl=ssl_context,
            ping_interval=self.config.ping_interval,
            ping_timeout=self.config.ping_timeout,
            close_timeout=self.config.close_timeout
        )
    
    async def _post_connection_setup(self) -> None:
        """接続後のセットアップ"""
        
        # 必要なチャンネルを購読
        await self._subscribe_default_channels()
        
        # 初期メッセージを送信
        await self._send_initial_messages()
    
    async def _subscribe_default_channels(self) -> None:
        """デフォルトチャンネルを購読"""
        
        try:
            # ティッカー情報を購読
            ticker_message = {
                "command": "subscribe",
                "channel": "ticker",
                "symbol": "BTC_JPY"
            }
            await self._send_message(ticker_message, is_public=True)
            
            # 板情報を購読
            orderbook_message = {
                "command": "subscribe", 
                "channel": "orderbooks",
                "symbol": "BTC_JPY"
            }
            await self._send_message(orderbook_message, is_public=True)
            
            logger.info("Subscribed to default channels")
            
        except Exception as e:
            logger.warning(f"Failed to subscribe to default channels: {e}")
    
    async def _send_initial_messages(self) -> None:
        """初期メッセージを送信"""
        
        try:
            # プライベート接続が利用可能な場合、残高情報を要求
            if self.private_websocket:
                balance_message = {
                    "command": "subscribe",
                    "channel": "balance"
                }
                await self._send_message(balance_message, is_public=False)
                
                logger.info("Sent initial private messages")
                
        except Exception as e:
            logger.warning(f"Failed to send initial messages: {e}")
    
    async def _wait_for_disconnection(self) -> None:
        """切断まで待機"""
        
        try:
            while self.is_running and self.state == ConnectionState.CONNECTED:
                # メッセージを受信
                await self._receive_messages()
                
        except websockets.exceptions.ConnectionClosed:
            logger.warning("WebSocket connection closed")
            self.state = ConnectionState.DISCONNECTED
            
        except Exception as e:
            logger.error(f"Error during message reception: {e}")
            self.state = ConnectionState.ERROR
            self.metrics.update_error(str(e))
    
    async def _receive_messages(self) -> None:
        """メッセージを受信"""
        
        tasks = []
        
        # パブリック接続からのメッセージ受信
        if self.public_websocket:
            tasks.append(self._receive_from_websocket(self.public_websocket, "public"))
        
        # プライベート接続からのメッセージ受信
        if self.private_websocket:
            tasks.append(self._receive_from_websocket(self.private_websocket, "private"))
        
        if tasks:
            # 最初に完了したタスクの結果を取得
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            
            # 未完了タスクをキャンセル
            for task in pending:
                task.cancel()
    
    async def _receive_from_websocket(self, ws: websockets.WebSocketClientProtocol, source: str) -> None:
        """指定されたWebSocketからメッセージを受信"""
        
        try:
            message = await ws.recv()
            await self._process_received_message(message, source)
            
        except websockets.exceptions.ConnectionClosed:
            logger.warning(f"{source} WebSocket connection closed")
            raise
            
        except Exception as e:
            logger.error(f"Error receiving from {source} WebSocket: {e}")
            raise
    
    async def _process_received_message(self, message: str, source: str) -> None:
        """受信メッセージを処理"""
        
        try:
            self.metrics.update_message_received()
            self.last_heartbeat = datetime.now()
            
            # JSONメッセージをパース
            data = json.loads(message)
            
            # メッセージキューに追加
            try:
                await self.message_queue.put_nowait({
                    'data': data,
                    'source': source,
                    'timestamp': datetime.now()
                })
            except asyncio.QueueFull:
                logger.warning("Message queue is full, dropping message")
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON message: {e}")
            self.metrics.update_error(f"JSON parse error: {e}")
            
        except Exception as e:
            logger.error(f"Error processing message: {e}")
            self.metrics.update_error(str(e))
    
    async def _message_handler(self) -> None:
        """メッセージハンドラーのメインループ"""
        
        while self.is_running:
            try:
                # メッセージキューからメッセージを取得（タイムアウト付き）
                message_data = await asyncio.wait_for(
                    self.message_queue.get(),
                    timeout=1.0
                )
                
                await self._dispatch_message(message_data)
                
            except asyncio.TimeoutError:
                # タイムアウトは正常（キューが空の場合）
                continue
                
            except Exception as e:
                logger.error(f"Error in message handler: {e}")
                self.metrics.update_error(str(e))
    
    async def _dispatch_message(self, message_data: Dict[str, Any]) -> None:
        """メッセージをハンドラーにディスパッチ"""
        
        try:
            data = message_data['data']
            source = message_data['source']
            
            # メッセージタイプを特定
            message_type = self._identify_message_type(data)
            
            # 該当するハンドラーを呼び出し
            handlers = self.message_handlers.get(message_type, [])
            
            for handler in handlers:
                try:
                    if asyncio.iscoroutinefunction(handler):
                        await handler(data, source)
                    else:
                        handler(data, source)
                        
                except Exception as e:
                    logger.error(f"Error in message handler: {e}")
            
        except Exception as e:
            logger.error(f"Error dispatching message: {e}")
    
    def _identify_message_type(self, data: Dict[str, Any]) -> MessageType:
        """メッセージタイプを特定"""
        
        # GMOコインのメッセージ形式に基づいてタイプを判定
        if 'channel' in data:
            channel = data['channel']
            
            if channel == 'ticker':
                return MessageType.TICKER
            elif channel == 'orderbooks':
                return MessageType.ORDERBOOKS
            elif channel == 'trades':
                return MessageType.TRADES
            elif channel == 'orders':
                return MessageType.ORDERS
            elif channel == 'positions':
                return MessageType.POSITIONS
            elif channel == 'balance':
                return MessageType.BALANCE
        
        # エラーメッセージの判定
        if 'error' in data or 'status' in data:
            return MessageType.ERROR
        
        # デフォルト
        return MessageType.PING
    
    async def _heartbeat_loop(self) -> None:
        """ハートビートループ"""
        
        while self.is_running and self.state == ConnectionState.CONNECTED:
            try:
                current_time = datetime.now()
                
                # ハートビートタイムアウトチェック
                if (current_time - self.last_heartbeat).total_seconds() > self.config.heartbeat_timeout:
                    logger.warning("Heartbeat timeout detected")
                    self.state = ConnectionState.ERROR
                    break
                
                # ping送信（WebSocketsライブラリが自動で行うが、念のため）
                await asyncio.sleep(self.config.ping_interval)
                
            except Exception as e:
                logger.error(f"Error in heartbeat loop: {e}")
                break
    
    async def _handle_connection_error(self) -> None:
        """接続エラーの処理"""
        
        if self.reconnect_attempts >= self.config.max_reconnect_attempts:
            logger.error("Maximum reconnection attempts reached")
            self.state = ConnectionState.ERROR
            self.is_running = False
            return
        
        self.state = ConnectionState.RECONNECTING
        self.reconnect_attempts += 1
        self.metrics.update_reconnection()
        
        # 指数バックオフで再接続遅延を計算
        delay = min(
            self.config.reconnect_delay * (self.config.reconnect_backoff ** self.reconnect_attempts),
            self.config.max_reconnect_delay
        )
        
        logger.info(f"Reconnecting in {delay:.1f} seconds (attempt {self.reconnect_attempts})")
        await asyncio.sleep(delay)
    
    async def _close_connections(self) -> None:
        """WebSocket接続を閉じる"""
        
        connections = [self.public_websocket, self.private_websocket]
        
        for ws in connections:
            if ws:
                try:
                    await ws.close()
                except Exception as e:
                    logger.warning(f"Error closing WebSocket: {e}")
        
        self.public_websocket = None
        self.private_websocket = None
    
    async def _send_message(self, message: Dict[str, Any], is_public: bool = True) -> None:
        """メッセージを送信"""
        
        websocket = self.public_websocket if is_public else self.private_websocket
        
        if not websocket:
            raise ConnectionError(f"{'Public' if is_public else 'Private'} WebSocket not connected")
        
        try:
            message_str = json.dumps(message)
            await websocket.send(message_str)
            self.metrics.update_message_sent()
            
            logger.debug(f"Sent message: {message_str}")
            
        except Exception as e:
            logger.error(f"Failed to send message: {e}")
            raise ConnectionError(f"Message send failed: {e}")
    
    # パブリックメソッド
    
    def add_message_handler(self, message_type: MessageType, handler: Callable) -> None:
        """メッセージハンドラーを追加"""
        
        with self._lock:
            self.message_handlers[message_type].append(handler)
            logger.info(f"Added handler for {message_type.value}")
    
    def remove_message_handler(self, message_type: MessageType, handler: Callable) -> None:
        """メッセージハンドラーを削除"""
        
        with self._lock:
            try:
                self.message_handlers[message_type].remove(handler)
                logger.info(f"Removed handler for {message_type.value}")
            except ValueError:
                logger.warning(f"Handler not found for {message_type.value}")
    
    async def subscribe_channel(self, channel: str, symbol: str = "BTC_JPY") -> None:
        """チャンネルを購読"""
        
        message = {
            "command": "subscribe",
            "channel": channel,
            "symbol": symbol
        }
        
        await self._send_message(message, is_public=True)
        logger.info(f"Subscribed to channel: {channel} for {symbol}")
    
    async def unsubscribe_channel(self, channel: str, symbol: str = "BTC_JPY") -> None:
        """チャンネルの購読を解除"""
        
        message = {
            "command": "unsubscribe",
            "channel": channel,
            "symbol": symbol
        }
        
        await self._send_message(message, is_public=True)
        logger.info(f"Unsubscribed from channel: {channel} for {symbol}")
    
    def get_connection_state(self) -> ConnectionState:
        """接続状態を取得"""
        return self.state
    
    def get_metrics(self) -> ConnectionMetrics:
        """接続メトリクスを取得"""
        self.metrics.calculate_uptime()
        return self.metrics
    
    def is_connected(self) -> bool:
        """接続状態をチェック"""
        return self.state == ConnectionState.CONNECTED
    
    def get_connection_info(self) -> Dict[str, Any]:
        """接続情報を取得"""
        
        return {
            'state': self.state.value,
            'is_running': self.is_running,
            'public_connected': self.public_websocket is not None,
            'private_connected': self.private_websocket is not None,
            'reconnect_attempts': self.reconnect_attempts,
            'metrics': {
                'uptime_seconds': self.metrics.calculate_uptime(),
                'messages_received': self.metrics.total_messages_received,
                'messages_sent': self.metrics.total_messages_sent,
                'errors': self.metrics.error_count,
                'reconnections': self.metrics.reconnection_count,
                'last_message': self.metrics.last_message_time.isoformat() if self.metrics.last_message_time else None,
                'orders_sent': self.metrics.orders_sent,
                'orders_filled': self.metrics.orders_filled,
                'orders_failed': self.metrics.orders_failed,
                'avg_api_response_time': sum(self.metrics.api_response_times) / len(self.metrics.api_response_times) if self.metrics.api_response_times else 0
            }
        }
    
    # ===== 注文実行機能 =====
    
    async def place_order(
        self,
        order_type: str,  # 'market', 'limit', 'stop', 'stop_limit'
        side: str,        # 'buy', 'sell'
        symbol: str,      # 'BTC_JPY', 'ETH_JPY' etc
        size: float,      # 注文数量
        price: Optional[float] = None,  # 指値価格（limit注文の場合）
        stop_price: Optional[float] = None,  # ストップ価格
        time_in_force: str = 'GTC',  # 'GTC', 'IOC', 'FOK'
        client_order_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        GMOコイン WebSocket経由で注文を送信
        
        Args:
            order_type: 注文タイプ
            side: 売買方向
            symbol: 通貨ペア
            size: 注文数量
            price: 指値価格
            stop_price: ストップ価格
            time_in_force: 有効期限
            client_order_id: クライアント注文ID
            
        Returns:
            Dict[str, Any]: 注文結果
            
        Raises:
            TradingExecutionError: 注文実行に失敗した場合
            ConnectionError: WebSocket接続がない場合
        """
        
        if not self.private_websocket:
            raise ConnectionError("Private WebSocket not connected. Cannot place orders.")
        
        if self.state != ConnectionState.CONNECTED:
            raise ConnectionError(f"WebSocket not connected. Current state: {self.state.value}")
        
        # クライアント注文IDの生成
        if not client_order_id:
            timestamp = int(time.time() * 1000)
            client_order_id = f"order_{timestamp}_{self.metrics.orders_sent + 1}"
        
        # 注文メッセージの構築
        order_message = {
            "command": "order",
            "channel": "orders",
            "clientOrderId": client_order_id,
            "symbol": symbol,
            "side": side.upper(),
            "executionType": order_type.upper(),
            "size": str(size),
            "timeInForce": time_in_force
        }
        
        # 価格パラメータの追加
        if order_type.lower() in ['limit', 'stop_limit'] and price is not None:
            order_message["price"] = str(price)
        
        if order_type.lower() in ['stop', 'stop_limit'] and stop_price is not None:
            order_message["stopPrice"] = str(stop_price)
        
        try:
            # 注文送信前の時刻記録
            send_time = time.time()
            
            # 注文送信
            await self._send_message(order_message, is_public=False)
            
            # メトリクス更新
            self.metrics.update_order_sent()
            
            logger.info(f"Order placed: {client_order_id} - {side} {size} {symbol} at {price if price else 'market'}")
            
            # 注文応答を待機
            response = await self._wait_for_order_response(client_order_id, timeout=10.0)
            
            # API応答時間を記録
            response_time = time.time() - send_time
            self.metrics.update_api_response_time(response_time)
            
            # レスポンス処理
            if response and response.get('status') == 'success':
                self.metrics.update_order_filled()
                return {
                    'success': True,
                    'client_order_id': client_order_id,
                    'order_id': response.get('orderId'),
                    'status': response.get('status'),
                    'message': 'Order placed successfully',
                    'response_time': response_time,
                    'response': response
                }
            else:
                self.metrics.update_order_failed()
                error_msg = response.get('message', 'Unknown error') if response else 'No response received'
                raise TradingExecutionError(f"Order failed: {error_msg}")
                
        except asyncio.TimeoutError:
            self.metrics.update_order_failed()
            logger.error(f"Order timeout: {client_order_id}")
            raise TradingExecutionError(f"Order timeout: {client_order_id}")
            
        except Exception as e:
            self.metrics.update_order_failed()
            logger.error(f"Order execution failed: {e}")
            raise TradingExecutionError(f"Order execution failed: {e}")
    
    async def cancel_order(
        self,
        order_id: Optional[str] = None,
        client_order_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        注文をキャンセル
        
        Args:
            order_id: 取引所注文ID
            client_order_id: クライアント注文ID
            
        Returns:
            Dict[str, Any]: キャンセル結果
        """
        
        if not self.private_websocket:
            raise ConnectionError("Private WebSocket not connected")
        
        if not order_id and not client_order_id:
            raise ValueError("Either order_id or client_order_id must be provided")
        
        cancel_message = {
            "command": "cancel",
            "channel": "orders"
        }
        
        if order_id:
            cancel_message["orderId"] = order_id
        if client_order_id:
            cancel_message["clientOrderId"] = client_order_id
        
        try:
            await self._send_message(cancel_message, is_public=False)
            
            # キャンセル応答を待機
            response = await self._wait_for_order_response(
                client_order_id or order_id, 
                timeout=5.0,
                response_type="cancel"
            )
            
            return {
                'success': True,
                'message': 'Order cancelled successfully',
                'response': response
            }
            
        except Exception as e:
            logger.error(f"Order cancellation failed: {e}")
            raise TradingExecutionError(f"Order cancellation failed: {e}")
    
    async def _wait_for_order_response(
        self,
        client_order_id: str,
        timeout: float = 10.0,
        response_type: str = "order"
    ) -> Optional[Dict[str, Any]]:
        """
        注文応答を待機
        
        Args:
            client_order_id: クライアント注文ID
            timeout: タイムアウト時間
            response_type: 応答タイプ（'order', 'cancel'）
            
        Returns:
            Optional[Dict[str, Any]]: 注文応答
        """
        
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            try:
                # メッセージキューから注文応答を検索
                message_data = await asyncio.wait_for(
                    self.message_queue.get(),
                    timeout=0.5
                )
                
                data = message_data.get('data', {})
                
                # 注文応答かチェック
                if (data.get('channel') == 'orders' and 
                    data.get('clientOrderId') == client_order_id):
                    return data
                
                # エラー応答かチェック
                if ('error' in data or 'status' in data) and data.get('clientOrderId') == client_order_id:
                    return data
                
                # 該当しないメッセージは再度キューに戻す
                await self.message_queue.put(message_data)
                
            except asyncio.TimeoutError:
                # タイムアウトは正常（応答待ち中）
                continue
                
            except Exception as e:
                logger.warning(f"Error waiting for order response: {e}")
                break
        
        return None
    
    async def get_positions(self) -> Dict[str, Any]:
        """
        現在のポジション情報を取得
        
        Returns:
            Dict[str, Any]: ポジション情報
        """
        
        if not self.private_websocket:
            raise ConnectionError("Private WebSocket not connected")
        
        position_message = {
            "command": "subscribe",
            "channel": "positions"
        }
        
        try:
            await self._send_message(position_message, is_public=False)
            logger.info("Position information requested")
            
            return {'success': True, 'message': 'Position request sent'}
            
        except Exception as e:
            logger.error(f"Failed to get positions: {e}")
            raise ConnectionError(f"Failed to get positions: {e}")
    
    async def get_balance(self) -> Dict[str, Any]:
        """
        現在の残高情報を取得
        
        Returns:
            Dict[str, Any]: 残高情報
        """
        
        if not self.private_websocket:
            raise ConnectionError("Private WebSocket not connected")
        
        balance_message = {
            "command": "subscribe",
            "channel": "balance"
        }
        
        try:
            await self._send_message(balance_message, is_public=False)
            logger.info("Balance information requested")
            
            return {'success': True, 'message': 'Balance request sent'}
            
        except Exception as e:
            logger.error(f"Failed to get balance: {e}")
            raise ConnectionError(f"Failed to get balance: {e}")