from datetime import datetime, timedelta
from typing import Dict, List, Optional, Union, Any
import pandas as pd
import numpy as np
import redis
import json
import logging
from sqlmodel import SQLModel, create_engine, Session, select, Field
from sqlalchemy import text

from ..core.config import DatabaseConfig
from ..core.exceptions import DataIntegrityError

logger = logging.getLogger(__name__)


class TimeSeriesData(SQLModel, table=True):
    """時系列データのSQLModelクラス"""
    __tablename__ = "timeseries_data"
    __table_args__ = {'extend_existing': True}
    
    id: Optional[int] = Field(default=None, primary_key=True)
    symbol: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    created_at: datetime = datetime.now()


class TimeSeriesManager:
    """
    時系列データ管理システム
    
    Redis/PostgreSQLベースのハイブリッドストレージで
    高速アクセスとデータ永続化を両立
    """
    
    def __init__(self, config: DatabaseConfig):
        self.config = config
        
        # PostgreSQL接続
        self.engine = create_engine(
            config.postgres_url,
            pool_size=config.max_connections,
            pool_timeout=config.connection_timeout
        )
        
        # Redis接続
        self.redis_client = redis.from_url(config.redis_url)
        
        # テーブル作成
        SQLModel.metadata.create_all(self.engine)
        
        logger.info("TimeSeriesManager initialized")
    
    def store_ohlcv_data(
        self,
        symbol: str,
        data: pd.DataFrame,
        cache_duration: int = 3600
    ) -> None:
        """
        OHLCV データを保存（PostgreSQL + Redis キャッシュ）
        
        Args:
            symbol: 通貨ペアシンボル
            data: OHLCV DataFrame (columns: open, high, low, close, volume)
            cache_duration: Redis キャッシュ期間（秒）
        """
        if not isinstance(data.index, pd.DatetimeIndex):
            raise DataIntegrityError("Data must have DatetimeIndex")
        
        required_columns = ['open', 'high', 'low', 'close', 'volume']
        if not all(col in data.columns for col in required_columns):
            raise DataIntegrityError(f"Data must have columns: {required_columns}")
        
        # PostgreSQLに永続化
        with Session(self.engine) as session:
            for timestamp, row in data.iterrows():
                ts_data = TimeSeriesData(
                    symbol=symbol,
                    timestamp=timestamp,
                    open=float(row['open']),
                    high=float(row['high']),
                    low=float(row['low']),
                    close=float(row['close']),
                    volume=float(row['volume'])
                )
                session.add(ts_data)
            session.commit()
        
        # Redisにキャッシュ
        cache_key = f"ohlcv:{symbol}"
        cache_data = {
            "data": data.to_json(date_format='iso'),
            "last_updated": datetime.now().isoformat()
        }
        
        self.redis_client.setex(
            cache_key,
            cache_duration,
            json.dumps(cache_data)
        )
        
        logger.info(f"Stored {len(data)} records for {symbol}")
    
    def get_ohlcv_data(
        self,
        symbol: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        use_cache: bool = True
    ) -> pd.DataFrame:
        """
        OHLCV データを取得
        
        Args:
            symbol: 通貨ペアシンボル
            start_date: 開始日時
            end_date: 終了日時
            use_cache: キャッシュを使用するか
            
        Returns:
            pd.DataFrame: OHLCV データ
        """
        # キャッシュから取得を試行
        if use_cache:
            cache_key = f"ohlcv:{symbol}"
            cached_data = self.redis_client.get(cache_key)
            
            if cached_data:
                try:
                    cache_dict = json.loads(cached_data)
                    df = pd.read_json(cache_dict["data"])
                    df.index = pd.to_datetime(df.index)
                    
                    # 日付範囲でフィルタ
                    if start_date:
                        df = df[df.index >= start_date]
                    if end_date:
                        df = df[df.index <= end_date]
                    
                    logger.debug(f"Retrieved {len(df)} cached records for {symbol}")
                    return df
                except Exception as e:
                    logger.warning(f"Cache read error: {e}")
        
        # PostgreSQLから取得
        with Session(self.engine) as session:
            stmt = select(TimeSeriesData).where(
                TimeSeriesData.symbol == symbol
            )
            
            if start_date:
                stmt = stmt.where(TimeSeriesData.timestamp >= start_date)
            if end_date:
                stmt = stmt.where(TimeSeriesData.timestamp <= end_date)
            
            stmt = stmt.order_by(TimeSeriesData.timestamp)
            
            results = session.exec(stmt).all()
        
        if not results:
            return pd.DataFrame()
        
        # DataFrameに変換
        data_list = []
        for record in results:
            data_list.append({
                'timestamp': record.timestamp,
                'open': record.open,
                'high': record.high,
                'low': record.low,
                'close': record.close,
                'volume': record.volume
            })
        
        df = pd.DataFrame(data_list)
        df.set_index('timestamp', inplace=True)
        df.index = pd.to_datetime(df.index)
        
        logger.info(f"Retrieved {len(df)} records for {symbol} from database")
        return df
    
    def update_latest_data(
        self,
        symbol: str,
        latest_data: Dict[str, Any]
    ) -> None:
        """
        最新データを更新（リアルタイム用）
        
        Args:
            symbol: 通貨ペアシンボル
            latest_data: 最新のOHLCVデータ
        """
        # Redisの最新データキャッシュを更新
        latest_key = f"latest:{symbol}"
        latest_data['timestamp'] = datetime.now().isoformat()
        
        self.redis_client.setex(
            latest_key,
            300,  # 5分間キャッシュ
            json.dumps(latest_data)
        )
        
        # WebSocketクライアント用の更新通知
        notification_key = f"updates:{symbol}"
        self.redis_client.lpush(notification_key, json.dumps(latest_data))
        self.redis_client.ltrim(notification_key, 0, 100)  # 最新100件のみ保持
        
        logger.debug(f"Updated latest data for {symbol}")
    
    def get_latest_data(self, symbol: str) -> Optional[Dict[str, Any]]:
        """
        最新データを取得
        
        Args:
            symbol: 通貨ペアシンボル
            
        Returns:
            Dict[str, Any]: 最新データ
        """
        latest_key = f"latest:{symbol}"
        latest_data = self.redis_client.get(latest_key)
        
        if latest_data:
            return json.loads(latest_data)
        
        return None
    
    def get_data_statistics(self, symbol: str) -> Dict[str, Any]:
        """
        データ統計情報を取得
        
        Args:
            symbol: 通貨ペアシンボル
            
        Returns:
            Dict[str, Any]: 統計情報
        """
        with Session(self.engine) as session:
            # データ数とdate range
            count_stmt = text(
                "SELECT COUNT(*), MIN(timestamp), MAX(timestamp) "
                "FROM timeseries_data WHERE symbol = :symbol"
            )
            result = session.exec(count_stmt, {"symbol": symbol}).first()
            
            if not result or result[0] == 0:
                return {
                    "symbol": symbol,
                    "count": 0,
                    "start_date": None,
                    "end_date": None,
                    "missing_periods": []
                }
            
            count, start_date, end_date = result
            
            # 欠損期間の検出
            missing_periods = self._detect_missing_periods(symbol, start_date, end_date)
            
            return {
                "symbol": symbol,
                "count": count,
                "start_date": start_date,
                "end_date": end_date,
                "missing_periods": missing_periods
            }
    
    def validate_data_integrity(
        self,
        symbol: str,
        expected_interval: str = "1H"
    ) -> Dict[str, Any]:
        """
        データ整合性を検証
        
        Args:
            symbol: 通貨ペアシンボル
            expected_interval: 期待される時間間隔
            
        Returns:
            Dict[str, Any]: 検証結果
        """
        data = self.get_ohlcv_data(symbol)
        
        if data.empty:
            return {
                "is_valid": False,
                "errors": ["No data found"],
                "warnings": []
            }
        
        errors = []
        warnings = []
        
        # 時系列順序チェック
        if not data.index.is_monotonic_increasing:
            errors.append("Data is not in chronological order")
        
        # 重複データチェック
        duplicates = data.index.duplicated().sum()
        if duplicates > 0:
            errors.append(f"Found {duplicates} duplicate timestamps")
        
        # OHLC関係チェック
        invalid_ohlc = (
            (data['high'] < data['low']) |
            (data['high'] < data['open']) |
            (data['high'] < data['close']) |
            (data['low'] > data['open']) |
            (data['low'] > data['close'])
        ).sum()
        
        if invalid_ohlc > 0:
            errors.append(f"Found {invalid_ohlc} invalid OHLC relationships")
        
        # 負の値チェック
        negative_values = (
            (data['open'] < 0) |
            (data['high'] < 0) |
            (data['low'] < 0) |
            (data['close'] < 0) |
            (data['volume'] < 0)
        ).sum()
        
        if negative_values > 0:
            errors.append(f"Found {negative_values} negative values")
        
        # 異常値チェック（価格変動が1000%を超える）
        returns = data['close'].pct_change()
        extreme_returns = (abs(returns) > 10).sum()
        
        if extreme_returns > 0:
            warnings.append(f"Found {extreme_returns} extreme returns (>1000%)")
        
        # ボリュームゼロチェック
        zero_volume = (data['volume'] == 0).sum()
        if zero_volume > 0:
            warnings.append(f"Found {zero_volume} periods with zero volume")
        
        return {
            "is_valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "total_records": len(data),
            "date_range": {
                "start": data.index[0].isoformat(),
                "end": data.index[-1].isoformat()
            }
        }
    
    def cleanup_old_cache(self, max_age_hours: int = 24) -> int:
        """
        古いキャッシュデータを削除
        
        Args:
            max_age_hours: 削除対象の最大経過時間
            
        Returns:
            int: 削除されたキー数
        """
        cutoff_time = datetime.now() - timedelta(hours=max_age_hours)
        deleted_count = 0
        
        # パターンマッチでキャッシュキーを取得
        for pattern in ["ohlcv:*", "latest:*", "updates:*"]:
            keys = self.redis_client.keys(pattern)
            
            for key in keys:
                try:
                    # TTLをチェック
                    ttl = self.redis_client.ttl(key)
                    if ttl == -1:  # TTLが設定されていない
                        self.redis_client.delete(key)
                        deleted_count += 1
                except Exception as e:
                    logger.warning(f"Error checking key {key}: {e}")
        
        logger.info(f"Cleaned up {deleted_count} old cache entries")
        return deleted_count
    
    def _detect_missing_periods(
        self,
        symbol: str,
        start_date: datetime,
        end_date: datetime,
        expected_interval: str = "1H"
    ) -> List[Dict[str, datetime]]:
        """
        欠損期間を検出
        
        Args:
            symbol: 通貨ペアシンボル
            start_date: 開始日時
            end_date: 終了日時
            expected_interval: 期待される間隔
            
        Returns:
            List[Dict[str, datetime]]: 欠損期間のリスト
        """
        data = self.get_ohlcv_data(symbol, start_date, end_date, use_cache=False)
        
        if data.empty:
            return []
        
        # 期待される時間インデックスを生成
        expected_index = pd.date_range(
            start=start_date,
            end=end_date,
            freq=expected_interval
        )
        
        # 欠損期間を特定
        missing_timestamps = expected_index.difference(data.index)
        
        # 連続する欠損期間をグループ化
        missing_periods = []
        if len(missing_timestamps) > 0:
            current_start = missing_timestamps[0]
            current_end = missing_timestamps[0]
            
            for i in range(1, len(missing_timestamps)):
                if (missing_timestamps[i] - current_end).total_seconds() <= 3600:  # 1時間以内
                    current_end = missing_timestamps[i]
                else:
                    missing_periods.append({
                        "start": current_start,
                        "end": current_end
                    })
                    current_start = missing_timestamps[i]
                    current_end = missing_timestamps[i]
            
            # 最後のperiodを追加
            missing_periods.append({
                "start": current_start,
                "end": current_end
            })
        
        return missing_periods