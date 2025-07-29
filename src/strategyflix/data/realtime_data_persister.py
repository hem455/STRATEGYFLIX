"""
リアルタイムデータ永続化機能

WebSocketから受信した市場データを効率的に永続化し、
統計分析に使用できる形式で保存する
"""

import asyncio
import json
import logging
import threading
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import deque
import pandas as pd
import numpy as np

from ..core.exceptions import DataError, DatabaseError
from ..core.error_handling import (
    with_error_handling,
    ErrorSeverity
)
from .timeseries_manager import TimeSeriesManager

logger = logging.getLogger(__name__)


@dataclass
class MarketDataRecord:
    """市場データレコード"""
    symbol: str
    timestamp: datetime
    data_type: str  # 'ticker', 'orderbook', 'trade', 'execution'
    data: Dict[str, Any]
    source: str = "websocket"
    processed: bool = False


@dataclass
class PersistenceMetrics:
    """永続化メトリクス"""
    records_received: int = 0
    records_processed: int = 0
    records_failed: int = 0
    batch_count: int = 0
    last_batch_time: Optional[datetime] = None
    avg_processing_time: float = 0.0
    queue_size: int = 0
    
    def update_processed(self, processing_time: float):
        """処理完了を更新"""
        self.records_processed += 1
        
        # 移動平均で処理時間を更新
        if self.avg_processing_time == 0:
            self.avg_processing_time = processing_time
        else:
            self.avg_processing_time = (self.avg_processing_time * 0.9 + processing_time * 0.1)
    
    def update_failed(self):
        """処理失敗を更新"""
        self.records_failed += 1


@dataclass
class PersistenceConfig:
    """永続化設定"""
    # バッチ処理設定
    batch_size: int = 100
    batch_timeout_seconds: float = 5.0
    max_queue_size: int = 10000
    
    # データ保持設定
    ticker_retention_days: int = 30
    orderbook_retention_days: int = 7
    trade_retention_days: int = 90
    execution_retention_days: int = 365
    
    # 圧縮設定
    enable_compression: bool = True
    compression_threshold_hours: int = 24
    
    # インデックス設定
    enable_indexing: bool = True
    index_columns: List[str] = field(default_factory=lambda: ['timestamp', 'symbol'])
    
    # パフォーマンス設定
    max_workers: int = 3
    write_timeout_seconds: float = 30.0


class RealtimeDataPersister:
    """
    リアルタイムデータ永続化エンジン
    
    WebSocketから受信した市場データを効率的にバッチ処理し、
    TimeSeries形式で永続化する
    """
    
    def __init__(
        self, 
        timeseries_manager: TimeSeriesManager,
        config: PersistenceConfig
    ):
        self.timeseries_manager = timeseries_manager
        self.config = config
        
        # データキュー
        self.data_queue: deque = deque(maxlen=config.max_queue_size)
        
        # メトリクス
        self.metrics = PersistenceMetrics()
        
        # 処理状態
        self.is_running = False
        self.processing_task: Optional[asyncio.Task] = None
        
        # データ変換器
        self.data_converters: Dict[str, Callable] = {
            'ticker': self._convert_ticker_data,
            'orderbook': self._convert_orderbook_data,
            'trades': self._convert_trade_data,
            'executions': self._convert_execution_data
        }
        
        # スレッドセーフティ
        self._lock = threading.Lock()
        
        # バッチ管理
        self.current_batch: List[MarketDataRecord] = []
        self.last_batch_time = datetime.now()
        
        logger.info("RealtimeDataPersister initialized")
    
    @with_error_handling(error_code="PERSISTER_START_ERROR", severity=ErrorSeverity.HIGH)
    async def start(self) -> None:
        """データ永続化を開始"""
        
        if self.is_running:
            logger.warning("Data persister is already running")
            return
        
        self.is_running = True
        logger.info("Starting realtime data persistence")
        
        # 処理タスクを開始
        self.processing_task = asyncio.create_task(self._processing_loop())
    
    async def stop(self) -> None:
        """データ永続化を停止"""
        
        self.is_running = False
        
        if self.processing_task and not self.processing_task.done():
            # 残りのデータを処理
            await self._flush_remaining_data()
            
            self.processing_task.cancel()
            try:
                await self.processing_task
            except asyncio.CancelledError:
                pass
        
        logger.info("Realtime data persistence stopped")
    
    def add_market_data(
        self, 
        symbol: str, 
        data_type: str, 
        data: Dict[str, Any],
        timestamp: Optional[datetime] = None
    ) -> None:
        """
        市場データを追加
        
        Args:
            symbol: 通貨ペア
            data_type: データタイプ
            data: データ内容
            timestamp: タイムスタンプ（Noneの場合は現在時刻）
        """
        
        if not self.is_running:
            logger.warning("Data persister is not running, data will be dropped")
            return
        
        if timestamp is None:
            timestamp = datetime.now()
        
        record = MarketDataRecord(
            symbol=symbol,
            timestamp=timestamp,
            data_type=data_type,
            data=data
        )
        
        with self._lock:
            if len(self.data_queue) >= self.config.max_queue_size:
                # キューが満杯の場合は古いデータを削除
                self.data_queue.popleft()
                logger.warning("Data queue full, dropping old data")
            
            self.data_queue.append(record)
            self.metrics.records_received += 1
            self.metrics.queue_size = len(self.data_queue)
    
    async def _processing_loop(self) -> None:
        """データ処理メインループ"""
        
        while self.is_running:
            try:
                # バッチサイズまたはタイムアウトで処理を実行
                should_process = (
                    len(self.current_batch) >= self.config.batch_size or
                    (len(self.current_batch) > 0 and 
                     (datetime.now() - self.last_batch_time).total_seconds() >= self.config.batch_timeout_seconds)
                )
                
                if should_process:
                    await self._process_batch()
                
                # 新しいデータをバッチに追加
                await self._collect_batch_data()
                
                # 短い間隔で処理
                await asyncio.sleep(0.1)
                
            except Exception as e:
                logger.error(f"Error in processing loop: {e}")
                await asyncio.sleep(1)
    
    async def _collect_batch_data(self) -> None:
        """バッチデータを収集"""
        
        batch_limit = self.config.batch_size - len(self.current_batch)
        
        with self._lock:
            for _ in range(min(batch_limit, len(self.data_queue))):
                if self.data_queue:
                    record = self.data_queue.popleft()
                    self.current_batch.append(record)
            
            self.metrics.queue_size = len(self.data_queue)
    
    async def _process_batch(self) -> None:
        """バッチ処理を実行"""
        
        if not self.current_batch:
            return
        
        start_time = datetime.now()
        batch_size = len(self.current_batch)
        
        # バッチサイズを保存（ログ用）
        original_batch_size = batch_size
        
        try:
            # データタイプ別にグループ化
            grouped_data = self._group_by_data_type(self.current_batch)
            
            # 各データタイプを並列処理
            tasks = []
            for data_type, records in grouped_data.items():
                task = asyncio.create_task(
                    self._process_data_type_batch(data_type, records)
                )
                tasks.append(task)
            
            # すべてのタスクが完了するまで待機
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # 結果を集計
            processed_count = 0
            failed_count = 0
            
            for result in results:
                if isinstance(result, Exception):
                    logger.error(f"Batch processing error: {result}")
                    # 例外が発生した場合、そのタスクで処理されるはずだったレコード数を失敗としてカウント
                    # 各タスクは特定のデータタイプのレコードを処理するため、
                    # そのデータタイプのレコード数を失敗としてカウント
                    for data_type, records in grouped_data.items():
                        if len(records) > 0:  # 実際のレコード数を使用
                            failed_count += len(records)
                            break  # 最初のデータタイプのみカウント（概算）
                else:
                    processed_count += result
            
            # メトリクス更新
            processing_time = (datetime.now() - start_time).total_seconds()
            
            for _ in range(processed_count):
                self.metrics.update_processed(processing_time / processed_count)
            
            for _ in range(failed_count):
                self.metrics.update_failed()
            
            self.metrics.batch_count += 1
            self.metrics.last_batch_time = datetime.now()
            
            logger.debug(f"Processed batch: {processed_count} records in {processing_time:.3f}s")
            
        except Exception as e:
            logger.error(f"Batch processing failed: {e}")
            
            # すべて失敗として記録
            for _ in range(batch_size):
                self.metrics.update_failed()
        
        finally:
            # バッチをクリア
            self.current_batch.clear()
            self.last_batch_time = datetime.now()
    
    def _group_by_data_type(self, records: List[MarketDataRecord]) -> Dict[str, List[MarketDataRecord]]:
        """データタイプ別にレコードをグループ化"""
        
        grouped = {}
        for record in records:
            data_type = record.data_type
            if data_type not in grouped:
                grouped[data_type] = []
            grouped[data_type].append(record)
        
        return grouped
    
    async def _process_data_type_batch(
        self, 
        data_type: str, 
        records: List[MarketDataRecord]
    ) -> int:
        """特定のデータタイプのバッチを処理"""
        
        if data_type not in self.data_converters:
            logger.warning(f"No converter found for data type: {data_type}")
            return 0
        
        converter = self.data_converters[data_type]
        processed_count = 0
        
        try:
            # シンボル別にさらにグループ化
            symbol_groups = {}
            for record in records:
                symbol = record.symbol
                if symbol not in symbol_groups:
                    symbol_groups[symbol] = []
                symbol_groups[symbol].append(record)
            
            # シンボル別に処理
            for symbol, symbol_records in symbol_groups.items():
                try:
                    # データを変換
                    df = converter(symbol_records)
                    
                    if df is not None and not df.empty:
                        # TimeSeries形式で保存
                        series_name = f"{symbol}_{data_type}"
                        await self._save_to_timeseries(series_name, df, data_type)
                        processed_count += len(symbol_records)
                        
                        logger.debug(f"Saved {len(symbol_records)} {data_type} records for {symbol}")
                    
                except Exception as e:
                    logger.error(f"Error processing {symbol} {data_type}: {e}")
        
        except Exception as e:
            logger.error(f"Error processing {data_type} batch: {e}")
        
        return processed_count
    
    async def _save_to_timeseries(
        self, 
        series_name: str, 
        df: pd.DataFrame, 
        data_type: str
    ) -> None:
        """TimeSeries形式でデータを保存"""
        
        try:
            # データタイプに応じた保持期間を設定
            retention_days = self._get_retention_days(data_type)
            
            # 非同期でTimeSeries保存
            await asyncio.get_event_loop().run_in_executor(
                None,
                self.timeseries_manager.append_data,
                series_name, df, retention_days
            )
            
        except Exception as e:
            logger.error(f"Failed to save timeseries {series_name}: {e}")
            raise DatabaseError(f"TimeSeries save failed: {e}")
    
    def _get_retention_days(self, data_type: str) -> int:
        """データタイプに応じた保持期間を取得"""
        
        retention_map = {
            'ticker': self.config.ticker_retention_days,
            'orderbook': self.config.orderbook_retention_days,
            'trades': self.config.trade_retention_days,
            'executions': self.config.execution_retention_days
        }
        
        return retention_map.get(data_type, 30)  # デフォルト30日
    
    def _convert_ticker_data(self, records: List[MarketDataRecord]) -> Optional[pd.DataFrame]:
        """ティッカーデータをDataFrameに変換"""
        
        if not records:
            return None
        
        rows = []
        for record in records:
            try:
                data = record.data
                row = {
                    'timestamp': record.timestamp,
                    'symbol': record.symbol,
                    'bid': float(data.get('bid', 0)),
                    'ask': float(data.get('ask', 0)),
                    'last': float(data.get('last', 0)),
                    'volume': float(data.get('volume', 0)),
                    'high': float(data.get('high', 0)),
                    'low': float(data.get('low', 0))
                }
                rows.append(row)
            except (ValueError, KeyError) as e:
                logger.warning(f"Failed to convert ticker data: {e}")
        
        if not rows:
            return None
        
        df = pd.DataFrame(rows)
        df.set_index('timestamp', inplace=True)
        return df
    
    def _convert_orderbook_data(self, records: List[MarketDataRecord]) -> Optional[pd.DataFrame]:
        """オーダーブックデータをDataFrameに変換"""
        
        if not records:
            return None
        
        rows = []
        for record in records:
            try:
                data = record.data
                
                # 買い注文と売り注文を処理
                bids = data.get('bids', [])
                asks = data.get('asks', [])
                
                # 最良の買い/売り価格を抽出
                best_bid = float(bids[0]['price']) if bids else 0
                best_ask = float(asks[0]['price']) if asks else 0
                bid_volume = float(bids[0]['size']) if bids else 0
                ask_volume = float(asks[0]['size']) if asks else 0
                
                row = {
                    'timestamp': record.timestamp,
                    'symbol': record.symbol,
                    'best_bid': best_bid,
                    'best_ask': best_ask,
                    'bid_volume': bid_volume,
                    'ask_volume': ask_volume,
                    'spread': best_ask - best_bid if best_ask > 0 and best_bid > 0 else 0
                }
                rows.append(row)
            except (ValueError, KeyError, IndexError) as e:
                logger.warning(f"Failed to convert orderbook data: {e}")
        
        if not rows:
            return None
        
        df = pd.DataFrame(rows)
        df.set_index('timestamp', inplace=True)
        return df
    
    def _convert_trade_data(self, records: List[MarketDataRecord]) -> Optional[pd.DataFrame]:
        """取引データをDataFrameに変換"""
        
        if not records:
            return None
        
        rows = []
        for record in records:
            try:
                data = record.data
                
                # 取引リストを処理
                trades = data.get('trades', [data])  # 単一取引または取引リスト
                
                for trade in trades:
                    row = {
                        'timestamp': record.timestamp,
                        'symbol': record.symbol,
                        'price': float(trade.get('price', 0)),
                        'size': float(trade.get('size', 0)),
                        'side': trade.get('side', 'unknown'),
                        'trade_id': trade.get('tradeid', ''),
                    }
                    rows.append(row)
            except (ValueError, KeyError) as e:
                logger.warning(f"Failed to convert trade data: {e}")
        
        if not rows:
            return None
        
        df = pd.DataFrame(rows)
        df.set_index('timestamp', inplace=True)
        return df
    
    def _convert_execution_data(self, records: List[MarketDataRecord]) -> Optional[pd.DataFrame]:
        """約定データをDataFrameに変換"""
        
        if not records:
            return None
        
        rows = []
        for record in records:
            try:
                data = record.data
                row = {
                    'timestamp': record.timestamp,
                    'symbol': record.symbol,
                    'order_id': data.get('orderId', ''),
                    'client_order_id': data.get('clientOrderId', ''),
                    'side': data.get('side', ''),
                    'execution_type': data.get('executionType', ''),
                    'size': float(data.get('size', 0)),
                    'price': float(data.get('price', 0)),
                    'commission': float(data.get('commission', 0)),
                    'status': data.get('status', '')
                }
                rows.append(row)
            except (ValueError, KeyError) as e:
                logger.warning(f"Failed to convert execution data: {e}")
        
        if not rows:
            return None
        
        df = pd.DataFrame(rows)
        df.set_index('timestamp', inplace=True)
        return df
    
    async def _flush_remaining_data(self) -> None:
        """残りのデータをフラッシュ"""
        
        logger.info("Flushing remaining data before shutdown")
        
        # キューに残っているデータをバッチに追加
        await self._collect_batch_data()
        
        # 最終バッチを処理
        remaining_records = len(self.current_batch)
        if self.current_batch:
            await self._process_batch()
        
        logger.info(f"Flushed {remaining_records} remaining records")
    
    def get_metrics(self) -> PersistenceMetrics:
        """永続化メトリクスを取得"""
        
        with self._lock:
            self.metrics.queue_size = len(self.data_queue)
        
        return self.metrics
    
    def get_status(self) -> Dict[str, Any]:
        """永続化状態を取得"""
        
        metrics = self.get_metrics()
        
        return {
            'is_running': self.is_running,
            'queue_size': metrics.queue_size,
            'current_batch_size': len(self.current_batch),
            'records_received': metrics.records_received,
            'records_processed': metrics.records_processed,
            'records_failed': metrics.records_failed,
            'batch_count': metrics.batch_count,
            'avg_processing_time': metrics.avg_processing_time,
            'last_batch_time': metrics.last_batch_time.isoformat() if metrics.last_batch_time else None,
            'success_rate': (metrics.records_processed / max(metrics.records_received, 1)) * 100
        }
    
    async def cleanup_old_data(self) -> Dict[str, int]:
        """古いデータをクリーンアップ"""
        
        logger.info("Starting data cleanup")
        cleaned_counts = {}
        
        try:
            # データタイプ別にクリーンアップ
            for data_type in ['ticker', 'orderbook', 'trades', 'executions']:
                retention_days = self._get_retention_days(data_type)
                cutoff_date = datetime.now() - timedelta(days=retention_days)
                
                # TimeSeries Managerを使用してクリーンアップ
                cleaned_count = await asyncio.get_event_loop().run_in_executor(
                    None,
                    self.timeseries_manager.cleanup_old_data,
                    f"*_{data_type}", cutoff_date
                )
                
                cleaned_counts[data_type] = cleaned_count
                logger.info(f"Cleaned {cleaned_count} old {data_type} records")
            
        except Exception as e:
            logger.error(f"Data cleanup failed: {e}")
            raise DatabaseError(f"Data cleanup failed: {e}")
        
        return cleaned_counts