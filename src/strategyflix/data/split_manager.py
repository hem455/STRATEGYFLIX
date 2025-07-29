from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
import hashlib
import json
import logging

from ..core.models import DataSplit, SplitType, AccessRequest
from ..core.exceptions import (
    DataSnoopingError,
    InsufficientSampleSizeError,
    DataIntegrityError
)

logger = logging.getLogger(__name__)


class DataSplitManager:
    """
    データ分割管理クラス
    
    統計的厳密性を保証するために、訓練期間とテスト期間を厳密に分離し、
    データスヌーピングを完全に防止する。
    """
    
    def __init__(self, min_sample_size: int = 30):
        self.min_sample_size = min_sample_size
        self._splits: Dict[str, DataSplit] = {}
        self._access_log: List[AccessRequest] = []
        self._locked_splits: set = set()
    
    def create_split(
        self,
        data: pd.DataFrame,
        split_type: SplitType,
        train_ratio: float = 0.7,
        split_id: Optional[str] = None
    ) -> DataSplit:
        """
        データ分割を作成する
        
        Args:
            data: 時系列データ（DatetimeIndexが必要）
            split_type: 分割方法
            train_ratio: 訓練データの比率（Hold-Out用）
            split_id: カスタム分割ID
            
        Returns:
            DataSplit: 作成された分割情報
            
        Raises:
            InsufficientSampleSizeError: サンプルサイズが不十分
            DataIntegrityError: データに問題がある場合
        """
        if not isinstance(data.index, pd.DatetimeIndex):
            raise DataIntegrityError("Data must have DatetimeIndex")
        
        if len(data) < self.min_sample_size * 2:
            raise InsufficientSampleSizeError(
                f"Data size {len(data)} is too small. "
                f"Minimum required: {self.min_sample_size * 2}"
            )
        
        if split_id is None:
            split_id = self._generate_split_id(data, split_type, train_ratio)
        
        data_start = data.index[0]
        data_end = data.index[-1]
        
        if split_type == SplitType.HOLD_OUT:
            split_point = data_start + (data_end - data_start) * train_ratio
            
            train_start = data_start
            train_end = split_point
            test_start = split_point + timedelta(days=1)
            test_end = data_end
            
        elif split_type == SplitType.TIME_SERIES_SPLIT:
            # 時系列分割では、訓練期間を固定し、テスト期間を未来に設定
            total_days = (data_end - data_start).days
            train_days = int(total_days * train_ratio)
            
            train_start = data_start
            train_end = data_start + timedelta(days=train_days)
            test_start = train_end + timedelta(days=1)
            test_end = data_end
            
        else:  # WALK_FORWARD
            # Walk-Forwardでは基本の分割を作成し、後で複数期間に展開
            split_point = data_start + (data_end - data_start) * 0.5
            
            train_start = data_start
            train_end = split_point
            test_start = split_point + timedelta(days=1)
            test_end = data_end
        
        # 各期間のサンプル数をチェック
        train_data = data[train_start:train_end]
        test_data = data[test_start:test_end]
        
        if len(train_data) < self.min_sample_size:
            raise InsufficientSampleSizeError(
                f"Training data size {len(train_data)} is too small"
            )
        
        if len(test_data) < self.min_sample_size:
            raise InsufficientSampleSizeError(
                f"Test data size {len(test_data)} is too small"
            )
        
        split = DataSplit(
            train_start=train_start,
            train_end=train_end,
            test_start=test_start,
            test_end=test_end,
            split_type=split_type,
            is_locked=True  # データスヌーピング防止のため、作成時に自動的にロック
        )
        
        self._splits[split_id] = split
        
        # データスヌーピング防止のため、作成時に自動的にロック
        self.lock_split(split_id)
        
        logger.info(f"Created data split {split_id}: {split_type.value}")
        logger.info(f"Train: {train_start} to {train_end} ({len(train_data)} samples)")
        logger.info(f"Test: {test_start} to {test_end} ({len(test_data)} samples)")
        
        return split
    
    def modify_split_point_test_only(self, split_id: str, new_train_ratio: float) -> None:
        """
        テスト専用：分割点の変更を試みる（ロックされた分割では失敗する）
        
        **注意**: このメソッドはテスト目的でのみ使用してください。
        本番環境では使用しないでください。データスヌーピングを防ぐため、
        分割は作成時に自動的にロックされます。
        
        Args:
            split_id: 変更対象の分割ID
            new_train_ratio: 新しい訓練データ比率（0.0 < ratio < 1.0）
            
        Raises:
            DataSnoopingError: 分割がロックされている場合
            ValueError: 分割が見つからない場合、または無効な比率の場合
        """
        # 入力値の検証
        if not 0.0 < new_train_ratio < 1.0:
            raise ValueError(f"Invalid train_ratio: {new_train_ratio}. Must be between 0.0 and 1.0")
        
        # 分割の存在確認
        if split_id not in self._splits:
            raise ValueError(f"Split {split_id} not found")
        
        split = self._splits[split_id]
        
        # 分割がロックされている場合は変更を拒否
        if split.is_locked:
            raise DataSnoopingError(f"Cannot modify locked data split {split_id}")
        
        # 元のデータ期間を取得
        data_start = split.train_start
        data_end = split.test_end
        
        # 新しい分割点を計算
        total_duration = data_end - data_start
        new_split_point = data_start + total_duration * new_train_ratio
        
        # 新しい期間を設定
        new_train_start = data_start
        new_train_end = new_split_point
        new_test_start = new_split_point + timedelta(days=1)
        new_test_end = data_end
        
        # 最小サンプルサイズのチェック
        train_duration = (new_train_end - new_train_start).days
        test_duration = (new_test_end - new_test_start).days
        
        if train_duration < self.min_sample_size:
            raise ValueError(
                f"New train period ({train_duration} days) is too short. "
                f"Minimum required: {self.min_sample_size} days"
            )
        
        if test_duration < self.min_sample_size:
            raise ValueError(
                f"New test period ({test_duration} days) is too short. "
                f"Minimum required: {self.min_sample_size} days"
            )
        
        # 分割を更新
        split.train_start = new_train_start
        split.train_end = new_train_end
        split.test_start = new_test_start
        split.test_end = new_test_end
        
        logger.warning(
            f"TEST ONLY: Modified split {split_id} - "
            f"New train ratio: {new_train_ratio:.2f} "
            f"(Train: {train_duration} days, Test: {test_duration} days)"
        )
    
    def modify_split_point(self, split: DataSplit, new_train_ratio: float) -> None:
        """
        分割点の変更を試みる（ロックされた分割では失敗する）
        
        **非推奨**: このメソッドは後方互換性のため残されていますが、
        新しいコードでは modify_split_point_test_only() を使用してください。
        
        Args:
            split: 変更対象の分割
            new_train_ratio: 新しい訓練データ比率
            
        Raises:
            DataSnoopingError: 分割がロックされている場合
        """
        # 分割がロックされている場合は変更を拒否
        if split.is_locked:
            raise DataSnoopingError("Cannot modify locked data split")
        
        # ロックされていない場合のみ変更を許可（実際の実装では使用しない）
        logger.warning("Attempting to modify unlocked split - this should not happen in production")
    
    def get_train_data(
        self,
        data: pd.DataFrame,
        split_id: str,
        requester_id: str = "system"
    ) -> pd.DataFrame:
        """
        訓練データを取得する
        
        Args:
            data: 元データ
            split_id: 分割ID
            requester_id: 要求者ID
            
        Returns:
            pd.DataFrame: 訓練データ
        """
        split = self._get_split(split_id)
        
        # アクセスログを記録
        self._log_access(
            requester_id,
            f"train_data_{split_id}",
            split_id,
            "training"
        )
        
        return data.loc[split.train_start:split.train_end].copy()
    
    def get_test_data(
        self,
        data: pd.DataFrame,
        split_id: str,
        requester_id: str = "system",
        purpose: str = "validation"
    ) -> pd.DataFrame:
        """
        テストデータを取得する（厳格なアクセス制御付き）
        
        Args:
            data: 元データ
            split_id: 分割ID
            requester_id: 要求者ID
            purpose: 使用目的
            
        Returns:
            pd.DataFrame: テストデータ
            
        Raises:
            DataSnoopingError: 不正なアクセスの場合
        """
        split = self._get_split(split_id)
        
        # テストデータへのアクセス制御
        if purpose == "optimization":
            raise DataSnoopingError(
                "Test data cannot be used for optimization. "
                "This would cause data snooping."
            )
        
        if split.is_locked and purpose != "final_validation":
            raise DataSnoopingError(
                f"Split {split_id} is locked. "
                "Test data can only be accessed for final validation."
            )
        
        # アクセスログを記録
        self._log_access(
            requester_id,
            f"test_data_{split_id}",
            split_id,
            purpose
        )
        
        logger.warning(f"Test data accessed for {purpose} by {requester_id}")
        
        return data.loc[split.test_start:split.test_end].copy()
    
    def lock_split(self, split_id: str) -> None:
        """
        分割をロックして、テストデータへの不正アクセスを防止
        
        Args:
            split_id: 分割ID
        """
        if split_id not in self._splits:
            raise ValueError(f"Split {split_id} not found")
        
        self._splits[split_id].is_locked = True
        self._locked_splits.add(split_id)
        
        logger.info(f"Split {split_id} has been locked")
    
    def create_walk_forward_splits(
        self,
        data: pd.DataFrame,
        window_size: int,
        step_size: int,
        min_test_size: int = None
    ) -> List[Tuple[str, DataSplit]]:
        """
        Walk-Forward分析用の複数分割を作成
        
        Args:
            data: 時系列データ
            window_size: 訓練ウィンドウサイズ（日数）
            step_size: ステップサイズ（日数）
            min_test_size: 最小テストサイズ
            
        Returns:
            List[Tuple[str, DataSplit]]: (split_id, DataSplit)のリスト
        """
        if not isinstance(data.index, pd.DatetimeIndex):
            raise DataIntegrityError("Data must have DatetimeIndex")
        
        if min_test_size is None:
            min_test_size = self.min_sample_size
        
        splits = []
        data_start = data.index[0]
        data_end = data.index[-1]
        
        current_train_start = data_start
        
        while True:
            train_end = current_train_start + timedelta(days=window_size)
            test_start = train_end + timedelta(days=1)
            test_end = test_start + timedelta(days=min_test_size)
            
            # データ範囲を超えないかチェック
            if test_end > data_end:
                break
            
            # 実際のデータ存在をチェック
            train_data = data[current_train_start:train_end]
            test_data = data[test_start:test_end]
            
            if len(train_data) < self.min_sample_size or len(test_data) < min_test_size:
                current_train_start += timedelta(days=step_size)
                continue
            
            split_id = f"wf_{current_train_start.strftime('%Y%m%d')}_{train_end.strftime('%Y%m%d')}"
            
            split = DataSplit(
                train_start=current_train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                split_type=SplitType.WALK_FORWARD
            )
            
            self._splits[split_id] = split
            splits.append((split_id, split))
            
            current_train_start += timedelta(days=step_size)
        
        logger.info(f"Created {len(splits)} walk-forward splits")
        return splits
    
    def enforce_split_integrity(self, split_id: str) -> bool:
        """
        分割の整合性を強制チェック
        
        Args:
            split_id: 分割ID
            
        Returns:
            bool: 整合性が保たれているか
        """
        split = self._get_split(split_id)
        
        # 時系列順序のチェック
        if split.train_start >= split.train_end:
            return False
        
        if split.test_start >= split.test_end:
            return False
        
        if split.train_end >= split.test_start:
            return False
        
        # 重複期間のチェック
        if split.train_end >= split.test_start - timedelta(days=1):
            return False
        
        return True
    
    def prevent_data_snooping(
        self,
        split_id: str,
        access_request: AccessRequest
    ) -> bool:
        """
        データスヌーピング防止チェック
        
        Args:
            split_id: 分割ID
            access_request: アクセス要求
            
        Returns:
            bool: アクセス許可するか
        """
        # テストデータへの最適化目的でのアクセスを禁止
        if (access_request.requested_data.startswith("test_") and 
            access_request.purpose in ["optimization", "parameter_tuning"]):
            return False
        
        # ロックされた分割への最終検証以外のアクセスを禁止
        if (split_id in self._locked_splits and 
            access_request.purpose != "final_validation"):
            return False
        
        return True
    
    def get_access_log(self, split_id: Optional[str] = None) -> List[AccessRequest]:
        """
        アクセスログを取得
        
        Args:
            split_id: 特定の分割のログのみ取得する場合
            
        Returns:
            List[AccessRequest]: アクセスログ
        """
        if split_id is None:
            return self._access_log.copy()
        
        return [
            req for req in self._access_log 
            if req.split_id == split_id
        ]
    
    def _generate_split_id(
        self,
        data: pd.DataFrame,
        split_type: SplitType,
        train_ratio: float
    ) -> str:
        """分割IDを生成"""
        data_hash = hashlib.md5(
            json.dumps({
                "start": data.index[0].isoformat(),
                "end": data.index[-1].isoformat(),
                "size": len(data),
                "split_type": split_type.value,
                "train_ratio": train_ratio
            }).encode()
        ).hexdigest()[:8]
        
        return f"{split_type.value}_{data_hash}"
    
    def _get_split(self, split_id: str) -> DataSplit:
        """分割を取得"""
        if split_id not in self._splits:
            raise ValueError(f"Split {split_id} not found")
        return self._splits[split_id]
    
    def _log_access(
        self,
        user_id: str,
        requested_data: str,
        split_id: str,
        purpose: str
    ) -> None:
        """アクセスログを記録"""
        access_request = AccessRequest(
            user_id=user_id,
            requested_data=requested_data,
            split_id=split_id,
            timestamp=datetime.now(),
            purpose=purpose
        )
        
        self._access_log.append(access_request)