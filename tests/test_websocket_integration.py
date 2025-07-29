"""
WebSocket統合テスト

GMOコイン WebSocket API統合の包括的なテストスイート
"""

import pytest
import asyncio
import json
import time
from datetime import datetime, timedelta
from unittest.mock import Mock, AsyncMock, patch, MagicMock
from typing import Dict, Any, List

from src.strategyflix.data.websocket_manager import (
    WebSocketManager, 
    WebSocketConfig, 
    ConnectionState, 
    MessageType
)
from src.strategyflix.data.api_anomaly_detector import (
    APIAnomalyDetector,
    AnomalyDetectionConfig,
    AnomalyLevel,
    ProtectionAction
)
from src.strategyflix.data.realtime_data_persister import (
    RealtimeDataPersister,
    PersistenceConfig
)
from src.strategyflix.core.exceptions import (
    ConnectionError,
    TradingExecutionError,
    MonitoringError
)


class TestWebSocketManager:
    """WebSocketManager統合テスト"""
    
    @pytest.fixture
    def config(self):
        """テスト用WebSocket設定"""
        return WebSocketConfig(
            api_key="test_api_key",
            api_secret="test_api_secret",
            ping_interval=10,
            max_reconnect_attempts=3,
            reconnect_delay=0.1
        )
    
    @pytest.fixture
    def ws_manager(self, config):
        """WebSocketManagerインスタンス"""
        return WebSocketManager(config)
    
    @pytest.mark.asyncio
    async def test_websocket_initialization(self, ws_manager):
        """WebSocket初期化テスト"""
        
        assert ws_manager.state == ConnectionState.DISCONNECTED
        assert not ws_manager.is_running
        assert ws_manager.metrics.total_messages_received == 0
        assert ws_manager.metrics.orders_sent == 0
    
    @pytest.mark.asyncio
    async def test_websocket_connection_lifecycle(self, ws_manager):
        """WebSocket接続ライフサイクルテスト"""
        
        # Mock WebSocket接続
        with patch('websockets.connect') as mock_connect:
            mock_websocket = AsyncMock()
            mock_connect.return_value = mock_websocket
            
            # 接続開始
            await ws_manager.start()
            assert ws_manager.is_running
            
            # 少し待機してタスクを開始させる
            await asyncio.sleep(0.1)
            
            # 接続停止
            await ws_manager.stop()
            assert not ws_manager.is_running
            assert ws_manager.state == ConnectionState.DISCONNECTED
    
    @pytest.mark.asyncio
    async def test_message_handling(self, ws_manager):
        """メッセージハンドリングテスト"""
        
        received_messages = []
        
        def ticker_handler(data, source):
            received_messages.append(('ticker', data, source))
        
        def error_handler(data, source):
            received_messages.append(('error', data, source))
        
        # ハンドラー登録
        ws_manager.add_message_handler(MessageType.TICKER, ticker_handler)
        ws_manager.add_message_handler(MessageType.ERROR, error_handler)
        
        # テストメッセージを処理
        test_messages = [
            {'channel': 'ticker', 'symbol': 'BTC_JPY', 'price': 5000000},
            {'error': 'test_error', 'message': 'Test error message'}
        ]
        
        for msg in test_messages:
            await ws_manager._dispatch_message({
                'data': msg,
                'source': 'test',
                'timestamp': datetime.now()
            })
        
        # メッセージが正しく処理されたかチェック
        assert len(received_messages) == 2
        assert received_messages[0][0] == 'ticker'
        assert received_messages[1][0] == 'error'
    
    @pytest.mark.asyncio
    async def test_order_placement(self, ws_manager):
        """注文実行テスト"""
        
        # Mock WebSocket接続
        mock_private_ws = AsyncMock()
        ws_manager.private_websocket = mock_private_ws
        ws_manager.state = ConnectionState.CONNECTED
        
        # Mock注文応答
        order_response = {
            'channel': 'orders',
            'clientOrderId': 'test_order_123',
            'status': 'success',
            'orderId': 'GMO_ORDER_456'
        }
        
        # メッセージキューに応答を設定
        await ws_manager.message_queue.put({
            'data': order_response,
            'source': 'private',
            'timestamp': datetime.now()
        })
        
        # 注文実行
        result = await ws_manager.place_order(
            order_type='limit',
            side='buy',
            symbol='BTC_JPY',
            size=0.01,
            price=5000000
        )
        
        # 結果検証
        assert result['success'] is True
        assert result['order_id'] == 'GMO_ORDER_456'
        assert ws_manager.metrics.orders_sent == 1
        assert ws_manager.metrics.orders_filled == 1
    
    @pytest.mark.asyncio
    async def test_order_failure_handling(self, ws_manager):
        """注文失敗ハンドリングテスト"""
        
        # Mock WebSocket接続
        mock_private_ws = AsyncMock()
        ws_manager.private_websocket = mock_private_ws
        ws_manager.state = ConnectionState.CONNECTED
        
        # Mock失敗応答
        error_response = {
            'channel': 'orders',
            'clientOrderId': 'test_order_123',
            'status': 'error',
            'message': 'Insufficient balance'
        }
        
        # メッセージキューに応答を設定
        await ws_manager.message_queue.put({
            'data': error_response,
            'source': 'private',
            'timestamp': datetime.now()
        })
        
        # 注文実行（失敗期待）
        with pytest.raises(TradingExecutionError):
            await ws_manager.place_order(
                order_type='market',
                side='buy',
                symbol='BTC_JPY',
                size=0.01
            )
        
        # メトリクス検証
        assert ws_manager.metrics.orders_sent == 1
        assert ws_manager.metrics.orders_failed == 1
    
    @pytest.mark.asyncio
    async def test_connection_error_handling(self, ws_manager):
        """接続エラーハンドリングテスト"""
        
        # 未接続状態で注文を試行
        with pytest.raises(ConnectionError):
            await ws_manager.place_order(
                order_type='market',
                side='buy',
                symbol='BTC_JPY',
                size=0.01
            )
    
    def test_message_type_identification(self, ws_manager):
        """メッセージタイプ識別テスト"""
        
        test_cases = [
            ({'channel': 'ticker'}, MessageType.TICKER),
            ({'channel': 'orderbooks'}, MessageType.ORDERBOOKS),
            ({'channel': 'trades'}, MessageType.TRADES),
            ({'channel': 'orders'}, MessageType.ORDERS),
            ({'clientOrderId': 'test123'}, MessageType.ORDER_RESPONSE),
            ({'error': 'test_error'}, MessageType.ERROR),
            ({'unknown': 'data'}, MessageType.PING)
        ]
        
        for data, expected_type in test_cases:
            result = ws_manager._identify_message_type(data)
            assert result == expected_type


class TestAPIAnomalyDetector:
    """API異常検知テスト"""
    
    @pytest.fixture
    def anomaly_config(self):
        """テスト用異常検知設定"""
        return AnomalyDetectionConfig(
            response_time_warning=0.5,
            response_time_critical=1.0,
            response_time_emergency=2.0,
            error_rate_warning=0.1,
            error_rate_critical=0.2,
            monitoring_window_minutes=1
        )
    
    @pytest.fixture
    def detector(self, anomaly_config):
        """異常検知器インスタンス"""
        return APIAnomalyDetector(anomaly_config)
    
    @pytest.mark.asyncio
    async def test_detector_initialization(self, detector):
        """異常検知器初期化テスト"""
        
        assert not detector.is_monitoring
        assert detector.current_level == AnomalyLevel.NORMAL
        assert not detector.is_trading_paused
        assert not detector.is_emergency_stopped
    
    @pytest.mark.asyncio
    async def test_response_time_anomaly_detection(self, detector):
        """レスポンス時間異常検知テスト"""
        
        # 正常なレスポンス時間を記録
        for _ in range(10):
            detector.record_response_time(0.1)
        
        await detector._update_health_metrics()
        
        # 異常検知実行
        anomalies = await detector._detect_anomalies()
        assert len(anomalies) == 0  # 異常なし
        
        # 高いレスポンス時間を記録
        for _ in range(5):
            detector.record_response_time(1.5)  # Critical level
        
        await detector._update_health_metrics()
        
        # 異常検知実行
        anomalies = await detector._detect_anomalies()
        assert len(anomalies) > 0
        assert anomalies[0].severity == AnomalyLevel.CRITICAL
        assert 'response_time' in anomalies[0].metric_type
    
    @pytest.mark.asyncio
    async def test_error_rate_anomaly_detection(self, detector):
        """エラー率異常検知テスト"""
        
        # 正常な応答を記録
        for _ in range(8):
            detector.record_response_time(0.1)
        
        # エラーを記録
        for _ in range(2):
            detector.record_error('connection_error')
        
        await detector._update_health_metrics()
        
        # 異常検知実行（エラー率20%）
        anomalies = await detector._detect_anomalies()
        assert len(anomalies) > 0
        
        error_anomaly = next(
            (a for a in anomalies if a.metric_type == 'error_rate'), 
            None
        )
        assert error_anomaly is not None
        assert error_anomaly.severity == AnomalyLevel.CRITICAL
    
    @pytest.mark.asyncio
    async def test_protection_action_execution(self, detector):
        """保護アクション実行テスト"""
        
        executed_actions = []
        
        def action_handler(action, anomalies):
            executed_actions.append(action)
        
        # ハンドラー登録
        detector.add_action_handler(ProtectionAction.EMERGENCY_STOP, action_handler)
        detector.add_action_handler(ProtectionAction.PAUSE_TRADING, action_handler)
        
        # 緊急レベルの異常を発生
        for _ in range(10):
            detector.record_response_time(3.0)  # Emergency level
        
        await detector._update_health_metrics()
        anomalies = await detector._detect_anomalies()
        
        # 異常処理を実行
        await detector._handle_anomalies(anomalies)
        
        # 緊急停止が実行されたかチェック
        assert ProtectionAction.EMERGENCY_STOP in executed_actions
        assert detector.is_emergency_stopped
    
    def test_metrics_calculation(self, detector):
        """メトリクス計算テスト"""
        
        # テストデータを追加
        response_times = [0.1, 0.2, 0.15, 0.3, 0.25]
        for rt in response_times:
            detector.record_response_time(rt)
        
        # エラーを追加
        detector.record_error('timeout')
        detector.record_error('network')
        
        # 注文イベントを追加
        detector.record_order_event(True, 0.5)  # 成功
        detector.record_order_event(False, 1.0)  # 失敗
        detector.record_order_event(True, 0.3)  # 成功
        
        # メトリクス確認
        assert len(detector.response_times) == 5
        assert len(detector.error_events) == 2
        assert len(detector.order_events) == 3


class TestRealtimeDataPersister:
    """リアルタイムデータ永続化テスト"""
    
    @pytest.fixture
    def persistence_config(self):
        """テスト用永続化設定"""
        return PersistenceConfig(
            batch_size=5,
            batch_timeout_seconds=1.0,
            max_queue_size=100
        )
    
    @pytest.fixture
    def mock_timeseries_manager(self):
        """Mock TimeSeries Manager"""
        manager = Mock()
        manager.append_data = Mock()
        manager.cleanup_old_data = Mock(return_value=10)
        return manager
    
    @pytest.fixture
    def persister(self, mock_timeseries_manager, persistence_config):
        """データ永続化器インスタンス"""
        return RealtimeDataPersister(
            timeseries_manager=mock_timeseries_manager,
            config=persistence_config
        )
    
    @pytest.mark.asyncio
    async def test_persister_initialization(self, persister):
        """永続化器初期化テスト"""
        
        assert not persister.is_running
        assert len(persister.data_queue) == 0
        assert persister.metrics.records_received == 0
        assert persister.metrics.records_processed == 0
    
    @pytest.mark.asyncio
    async def test_data_collection_and_processing(self, persister):
        """データ収集・処理テスト"""
        
        await persister.start()
        
        try:
            # テストデータを追加
            test_data = [
                ('BTC_JPY', 'ticker', {'bid': 5000000, 'ask': 5001000, 'last': 5000500}),
                ('BTC_JPY', 'ticker', {'bid': 5001000, 'ask': 5002000, 'last': 5001500}),
                ('ETH_JPY', 'trades', {'price': 400000, 'size': 1.5, 'side': 'buy'})
            ]
            
            for symbol, data_type, data in test_data:
                persister.add_market_data(symbol, data_type, data)
            
            # データが受信されたかチェック
            assert persister.metrics.records_received == 3
            assert len(persister.data_queue) == 3
            
            # 少し待機して処理を開始させる
            await asyncio.sleep(0.2)
            
        finally:
            await persister.stop()
    
    def test_ticker_data_conversion(self, persister):
        """ティッカーデータ変換テスト"""
        
        from src.strategyflix.data.realtime_data_persister import MarketDataRecord
        
        records = [
            MarketDataRecord(
                symbol='BTC_JPY',
                timestamp=datetime.now(),
                data_type='ticker',
                data={'bid': 5000000, 'ask': 5001000, 'last': 5000500, 'volume': 1.5}
            ),
            MarketDataRecord(
                symbol='BTC_JPY',
                timestamp=datetime.now(),
                data_type='ticker',
                data={'bid': 5001000, 'ask': 5002000, 'last': 5001500, 'volume': 2.0}
            )
        ]
        
        df = persister._convert_ticker_data(records)
        
        assert df is not None
        assert len(df) == 2
        assert 'bid' in df.columns
        assert 'ask' in df.columns
        assert 'last' in df.columns
        assert 'volume' in df.columns
        assert df['bid'].iloc[0] == 5000000
        assert df['volume'].iloc[1] == 2.0
    
    def test_trade_data_conversion(self, persister):
        """取引データ変換テスト"""
        
        from src.strategyflix.data.realtime_data_persister import MarketDataRecord
        
        records = [
            MarketDataRecord(
                symbol='BTC_JPY',
                timestamp=datetime.now(),
                data_type='trades',
                data={'price': 5000000, 'size': 0.1, 'side': 'buy', 'tradeid': 'trade123'}
            )
        ]
        
        df = persister._convert_trade_data(records)
        
        assert df is not None
        assert len(df) == 1
        assert 'price' in df.columns
        assert 'size' in df.columns
        assert 'side' in df.columns
        assert df['price'].iloc[0] == 5000000
        assert df['side'].iloc[0] == 'buy'
    
    @pytest.mark.asyncio
    async def test_batch_processing(self, persister):
        """バッチ処理テスト"""
        
        from src.strategyflix.data.realtime_data_persister import MarketDataRecord
        
        # テストレコードを作成
        records = []
        for i in range(3):
            records.append(MarketDataRecord(
                symbol='BTC_JPY',
                timestamp=datetime.now(),
                data_type='ticker',
                data={'bid': 5000000 + i * 1000, 'ask': 5001000 + i * 1000}
            ))
        
        persister.current_batch = records
        
        # バッチ処理を実行
        await persister._process_batch()
        
        # バッチがクリアされたかチェック
        assert len(persister.current_batch) == 0
        assert persister.metrics.batch_count == 1
    
    def test_data_grouping(self, persister):
        """データグループ化テスト"""
        
        from src.strategyflix.data.realtime_data_persister import MarketDataRecord
        
        records = [
            MarketDataRecord('BTC_JPY', datetime.now(), 'ticker', {}),
            MarketDataRecord('BTC_JPY', datetime.now(), 'trades', {}),
            MarketDataRecord('ETH_JPY', datetime.now(), 'ticker', {}),
        ]
        
        grouped = persister._group_by_data_type(records)
        
        assert 'ticker' in grouped
        assert 'trades' in grouped
        assert len(grouped['ticker']) == 2
        assert len(grouped['trades']) == 1


class TestWebSocketIntegration:
    """WebSocket統合テスト"""
    
    @pytest.mark.asyncio
    async def test_full_pipeline_integration(self):
        """完全パイプライン統合テスト"""
        
        # 設定作成
        ws_config = WebSocketConfig(
            api_key="test_key",
            api_secret="test_secret"
        )
        
        anomaly_config = AnomalyDetectionConfig(
            response_time_warning=1.0,
            auto_emergency_stop=False  # テスト用に無効化
        )
        
        persistence_config = PersistenceConfig(
            batch_size=3,
            batch_timeout_seconds=0.5
        )
        
        # Mock dependencies
        mock_timeseries = Mock()
        mock_timeseries.append_data = Mock()
        
        # コンポーネント作成
        ws_manager = WebSocketManager(ws_config)
        anomaly_detector = APIAnomalyDetector(anomaly_config)
        data_persister = RealtimeDataPersister(mock_timeseries, persistence_config)
        
        # 統合イベントハンドラー
        async def market_data_handler(data, source):
            """市場データハンドラー"""
            if data.get('channel') == 'ticker':
                # データ永続化に送信
                data_persister.add_market_data(
                    symbol=data.get('symbol', 'BTC_JPY'),
                    data_type='ticker',
                    data=data
                )
        
        def response_time_tracker(data, source):
            """レスポンス時間トラッカー"""
            # 擬似的なレスポンス時間を記録
            anomaly_detector.record_response_time(0.1)
        
        try:
            # ハンドラー登録
            ws_manager.add_message_handler(MessageType.TICKER, market_data_handler)
            ws_manager.add_message_handler(MessageType.TICKER, response_time_tracker)
            
            # システム開始
            await anomaly_detector.start_monitoring()
            await data_persister.start()
            
            # テストメッセージを処理
            test_messages = [
                {'channel': 'ticker', 'symbol': 'BTC_JPY', 'bid': 5000000, 'ask': 5001000},
                {'channel': 'ticker', 'symbol': 'ETH_JPY', 'bid': 400000, 'ask': 401000}
            ]
            
            for msg in test_messages:
                await ws_manager._dispatch_message({
                    'data': msg,
                    'source': 'test',
                    'timestamp': datetime.now()
                })
            
            # 少し待機して処理を完了させる
            await asyncio.sleep(0.2)
            
            # 結果検証
            assert data_persister.metrics.records_received >= 2
            assert anomaly_detector.current_health.avg_response_time > 0
            
        finally:
            # クリーンアップ
            await anomaly_detector.stop_monitoring()
            await data_persister.stop()
    
    @pytest.mark.asyncio
    async def test_error_propagation(self):
        """エラー伝播テスト"""
        
        ws_config = WebSocketConfig()
        anomaly_config = AnomalyDetectionConfig(auto_emergency_stop=True)
        
        ws_manager = WebSocketManager(ws_config)
        anomaly_detector = APIAnomalyDetector(anomaly_config)
        
        emergency_triggered = asyncio.Event()
        
        def emergency_handler(action, anomalies):
            if action == ProtectionAction.EMERGENCY_STOP:
                emergency_triggered.set()
        
        try:
            # 緊急停止ハンドラー登録
            anomaly_detector.add_action_handler(
                ProtectionAction.EMERGENCY_STOP, 
                emergency_handler
            )
            
            await anomaly_detector.start_monitoring()
            
            # 異常レベルのエラーを生成
            for _ in range(10):
                anomaly_detector.record_error('critical_error')
            
            # 異常検知を待機
            await asyncio.wait_for(emergency_triggered.wait(), timeout=2.0)
            
            # 緊急停止が実行されたかチェック
            assert anomaly_detector.is_emergency_stopped
            
        finally:
            await anomaly_detector.stop_monitoring()


if __name__ == "__main__":
    # 個別テスト実行用
    pytest.main([__file__, "-v"])