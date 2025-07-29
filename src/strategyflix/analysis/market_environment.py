from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import numpy as np
from dataclasses import dataclass
from datetime import datetime, timedelta
import logging
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from ..core.models import BacktestResult, Metrics
from ..core.config import StatisticalConfig
from ..core.interfaces import IMarketEnvironmentAnalyzer
from ..validation.statistical_validator import StatisticalValidator

logger = logging.getLogger(__name__)


@dataclass
class MarketRegime:
    """市場環境の定義"""
    regime_id: str
    regime_name: str
    start_date: datetime
    end_date: datetime
    characteristics: Dict[str, float]
    cluster_label: int
    regime_score: float


@dataclass
class MarketEnvironmentMetrics:
    """市場環境メトリクス"""
    volatility: float
    trend_strength: float
    correlation_structure: float
    liquidity_proxy: float
    momentum_factor: float
    mean_reversion_factor: float
    market_stress_level: float


@dataclass
class StrategyPerformanceMapping:
    """戦略パフォーマンスと市場環境のマッピング"""
    strategy_name: str
    market_regime_performance: Dict[str, Metrics]
    regime_preferences: Dict[str, float]
    regime_adaptability: float
    optimal_regimes: List[str]
    problematic_regimes: List[str]


@dataclass
class MarketEnvironmentAnalysis:
    """市場環境分析結果"""
    analysis_period: Tuple[datetime, datetime]
    identified_regimes: List[MarketRegime]
    regime_transitions: List[Dict[str, Any]]
    strategy_performance_mapping: List[StrategyPerformanceMapping]
    stability_assessment: Dict[str, Any]
    regime_predictability: Dict[str, Any]
    recommendations: Dict[str, Any]


class MarketEnvironmentAnalyzer(IMarketEnvironmentAnalyzer):
    """
    市場環境マッピング機能
    
    各期間の市場状況分析機能、相関分析機能、安定性評価機能を提供
    """
    
    def __init__(self, config: StatisticalConfig):
        self.config = config
        self.min_regime_duration = 30  # 最小レジーム期間（日）
        self.lookback_window = 252     # ルックバック期間（1年）
        self.regime_count = 4          # クラスター数（デフォルト）
        self.regime_names = None       # レジーム名（動的生成）
        
    def _generate_regime_names(self) -> Dict[int, str]:
        """レジーム名を動的に生成"""
        if self.regime_names is None:
            # デフォルトのレジーム名パターン
            default_names = [
                "Low Volatility Trending",
                "High Volatility Stressed", 
                "Sideways Consolidation",
                "Momentum Breakout",
                "Mean Reversion",
                "Volatility Breakout",
                "Trend Continuation",
                "Market Stress"
            ]
            
            # regime_countに基づいてレジーム名を生成
            self.regime_names = {}
            for i in range(self.regime_count):
                if i < len(default_names):
                    self.regime_names[i] = default_names[i]
                else:
                    # 追加のレジーム名を動的に生成
                    self.regime_names[i] = f"Regime_{i}"
        
        return self.regime_names
    
    def analyze_market_environment(
        self,
        data: pd.DataFrame,
        period_start: str,
        period_end: str
    ) -> Dict[str, Any]:
        """
        指定期間の市場環境を分析
        
        Args:
            data: OHLCV市場データ
            period_start: 分析開始日
            period_end: 分析終了日
            
        Returns:
            Dict[str, Any]: 市場環境分析結果
        """
        # 期間データの抽出
        mask = (data.index >= period_start) & (data.index <= period_end)
        period_data = data[mask]
        
        if len(period_data) < self.min_regime_duration:
            raise ValueError("Insufficient data for market environment analysis")
        
        # 市場環境メトリクスの計算
        env_metrics = self._calculate_market_metrics(period_data)
        
        # 市場レジームの特定
        regime_analysis = self._identify_market_regimes(period_data)
        
        # 相関構造分析
        correlation_analysis = self._analyze_correlation_structure(period_data)
        
        # ボラティリティ分析
        volatility_analysis = self._analyze_volatility_regime(period_data)
        
        # トレンド分析
        trend_analysis = self._analyze_trend_characteristics(period_data)
        
        return {
            'period': (period_start, period_end),
            'environment_metrics': env_metrics,
            'regime_analysis': regime_analysis,
            'correlation_analysis': correlation_analysis,
            'volatility_analysis': volatility_analysis,
            'trend_analysis': trend_analysis,
            'market_state_summary': self._summarize_market_state(
                env_metrics, regime_analysis, volatility_analysis, trend_analysis
            )
        }
    
    def map_strategy_performance_to_market_conditions(
        self,
        strategy_results: List[BacktestResult],
        market_data: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        戦略パフォーマンスを市場環境にマッピング
        
        Args:
            strategy_results: 戦略のバックテスト結果リスト
            market_data: 市場データ
            
        Returns:
            Dict[str, Any]: パフォーマンスマッピング結果
        """
        if not strategy_results:
            return {}
        
        # 全期間での市場レジーム特定
        full_regime_analysis = self._identify_market_regimes(market_data)
        regimes = full_regime_analysis['regimes']
        
        # 戦略別パフォーマンスマッピング
        strategy_mappings = []
        
        for result in strategy_results:
            strategy_mapping = self._map_single_strategy_performance(
                result, regimes, market_data
            )
            strategy_mappings.append(strategy_mapping)
        
        # 複数戦略の比較分析
        comparative_analysis = self._analyze_strategy_regime_preferences(strategy_mappings)
        
        # 市場環境に基づく戦略推奨
        regime_recommendations = self._generate_regime_based_recommendations(
            strategy_mappings, regimes
        )
        
        return {
            'strategy_mappings': strategy_mappings,
            'comparative_analysis': comparative_analysis,
            'regime_recommendations': regime_recommendations,
            'market_regimes': regimes,
            'analysis_summary': self._summarize_performance_mapping(strategy_mappings)
        }
    
    def analyze(self, data: Any, **kwargs) -> Any:
        """IAnalyzerインターフェースの実装"""
        # 入力検証
        if data is None:
            raise ValueError("data parameter cannot be None")
        
        if 'period_start' in kwargs and 'period_end' in kwargs:
            # 期間分析モード
            period_start = kwargs['period_start']
            period_end = kwargs['period_end']
            
            # 期間パラメータの検証
            if not isinstance(period_start, str) or not isinstance(period_end, str):
                raise ValueError("period_start and period_end must be strings")
            
            try:
                # 日付形式の検証
                pd.to_datetime(period_start)
                pd.to_datetime(period_end)
            except ValueError as e:
                raise ValueError(f"Invalid date format: {e}")
            
            return self.analyze_market_environment(data, period_start, period_end)
        else:
            # 戦略パフォーマンスマッピングモード
            strategy_results = kwargs.get('strategy_results', [])
            
            # strategy_resultsの検証
            if not isinstance(strategy_results, list):
                raise ValueError("strategy_results must be a list")
            
            # リスト内の各要素がBacktestResult型かチェック
            for i, result in enumerate(strategy_results):
                if not isinstance(result, BacktestResult):
                    raise ValueError(f"strategy_results[{i}] must be a BacktestResult instance")
            
            return self.map_strategy_performance_to_market_conditions(strategy_results, data)
    
    def _calculate_market_metrics(
        self,
        data: pd.DataFrame
    ) -> MarketEnvironmentMetrics:
        """市場環境メトリクスを計算"""
        
        # 基本的な価格データ
        close_prices = data['close'] if 'close' in data.columns else data.iloc[:, -1]
        returns = close_prices.pct_change().dropna()
        
        # ボラティリティ
        volatility = returns.std() * np.sqrt(252)  # 年率化
        
        # トレンド強度（移動平均との乖離）
        ma_20 = close_prices.rolling(20).mean()
        ma_50 = close_prices.rolling(50).mean()
        trend_strength = abs(ma_20 - ma_50).mean() / close_prices.mean()
        
        # 相関構造（自己相関）
        autocorr_5 = returns.autocorr(lag=5)
        autocorr_10 = returns.autocorr(lag=10)
        correlation_structure = (abs(autocorr_5) + abs(autocorr_10)) / 2
        
        # 流動性プロキシ（ボリューム分析）
        if 'volume' in data.columns:
            volume = data['volume']
            avg_volume = volume.mean()
            volume_volatility = volume.std() / avg_volume if avg_volume > 0 else 0
            liquidity_proxy = 1 / (1 + volume_volatility)
        else:
            liquidity_proxy = 0.5  # デフォルト値
        
        # モメンタム要因
        momentum_5 = returns.rolling(5).mean()
        momentum_factor = momentum_5.std()
        
        # 平均回帰要因
        detrended_prices = close_prices - close_prices.rolling(50).mean()
        mean_reversion_factor = abs(detrended_prices.autocorr(lag=1))
        
        # 市場ストレスレベル（VIX的指標）
        rolling_vol = returns.rolling(20).std()
        stress_threshold = rolling_vol.quantile(0.8)
        stress_periods = (rolling_vol > stress_threshold).sum() / len(rolling_vol)
        market_stress_level = stress_periods
        
        return MarketEnvironmentMetrics(
            volatility=volatility,
            trend_strength=trend_strength,
            correlation_structure=correlation_structure,
            liquidity_proxy=liquidity_proxy,
            momentum_factor=momentum_factor,
            mean_reversion_factor=mean_reversion_factor,
            market_stress_level=market_stress_level
        )
    
    def _identify_market_regimes(
        self,
        data: pd.DataFrame
    ) -> Dict[str, Any]:
        """市場レジームを特定"""
        
        close_prices = data['close'] if 'close' in data.columns else data.iloc[:, -1]
        returns = close_prices.pct_change().dropna()
        
        # 特徴量の計算
        features = self._calculate_regime_features(data, returns)
        
        # データの標準化
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        
        # K-meansクラスタリング
        kmeans = KMeans(n_clusters=self.regime_count, random_state=42, n_init=10)
        regime_labels = kmeans.fit_predict(features_scaled)
        
        # レジーム期間の特定
        regimes = self._create_regime_periods(data.index, regime_labels)
        
        # レジーム特性の分析
        regime_characteristics = self._analyze_regime_characteristics(
            regimes, features, regime_labels
        )
        
        # レジーム転換の分析
        regime_transitions = self._analyze_regime_transitions(regime_labels, data.index)
        
        return {
            'regimes': regimes,
            'regime_characteristics': regime_characteristics,
            'regime_transitions': regime_transitions,
            'features_used': features.columns.tolist() if hasattr(features, 'columns') else [],
            'cluster_centers': kmeans.cluster_centers_,
            'regime_stability': self._calculate_regime_stability(regime_labels)
        }
    
    def _calculate_regime_features(
        self,
        data: pd.DataFrame,
        returns: pd.Series
    ) -> pd.DataFrame:
        """レジーム特定用の特徴量を計算"""
        
        close_prices = data['close'] if 'close' in data.columns else data.iloc[:, -1]
        
        # ローリング統計の計算
        window = 20
        
        features_dict = {
            'volatility': returns.rolling(window).std(),
            'mean_return': returns.rolling(window).mean(),
            'skewness': returns.rolling(window).skew(),
            'kurtosis': returns.rolling(window).kurt(),
            'momentum_5': returns.rolling(5).mean(),
            'momentum_20': returns.rolling(20).mean(),
            'price_ma_ratio': close_prices / close_prices.rolling(50).mean(),
            'rsi': self._calculate_rsi(close_prices, window),
            'bollinger_position': self._calculate_bollinger_position(close_prices, window)
        }
        
        # ボリューム特徴量（利用可能な場合）
        if 'volume' in data.columns:
            volume = data['volume']
            features_dict.update({
                'volume_ma_ratio': volume / volume.rolling(window).mean(),
                'volume_volatility': volume.rolling(window).std() / volume.rolling(window).mean()
            })
        
        # DataFrameの作成と欠損値処理
        features_df = pd.DataFrame(features_dict, index=data.index)
        features_df = features_df.fillna(method='ffill').fillna(method='bfill')
        
        return features_df
    
    def _calculate_rsi(self, prices: pd.Series, window: int = 14) -> pd.Series:
        """RSIを計算"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _calculate_bollinger_position(
        self,
        prices: pd.Series,
        window: int = 20
    ) -> pd.Series:
        """ボリンジャーバンド内の位置を計算"""
        ma = prices.rolling(window).mean()
        std = prices.rolling(window).std()
        upper_band = ma + (2 * std)
        lower_band = ma - (2 * std)
        
        # 0-1の範囲で正規化
        position = (prices - lower_band) / (upper_band - lower_band)
        return position.fillna(0.5)
    
    def _create_regime_periods(
        self,
        dates: pd.DatetimeIndex,
        regime_labels: np.ndarray
    ) -> List[MarketRegime]:
        """レジーム期間オブジェクトを作成"""
        
        regimes = []
        current_regime = regime_labels[0]
        start_date = dates[0]
        
        # 動的にレジーム名を生成
        regime_names = self._generate_regime_names()
        
        for i in range(1, len(regime_labels)):
            if regime_labels[i] != current_regime:
                # 前のレジーム期間の終了
                end_date = dates[i-1]
                
                if (end_date - start_date).days >= self.min_regime_duration:
                    regime = MarketRegime(
                        regime_id=f"regime_{len(regimes):03d}",
                        regime_name=regime_names.get(current_regime, f"Regime_{current_regime}"),
                        start_date=start_date,
                        end_date=end_date,
                        characteristics={},  # 後で設定
                        cluster_label=current_regime,
                        regime_score=0.0  # 後で計算
                    )
                    regimes.append(regime)
                
                # 新しいレジーム期間の開始
                current_regime = regime_labels[i]
                start_date = dates[i]
        
        # 最後のレジーム期間
        end_date = dates[-1]
        if (end_date - start_date).days >= self.min_regime_duration:
            regime = MarketRegime(
                regime_id=f"regime_{len(regimes):03d}",
                regime_name=regime_names.get(current_regime, f"Regime_{current_regime}"),
                start_date=start_date,
                end_date=end_date,
                characteristics={},
                cluster_label=current_regime,
                regime_score=0.0
            )
            regimes.append(regime)
        
        return regimes
    
    def _analyze_regime_characteristics(
        self,
        regimes: List[MarketRegime],
        features: pd.DataFrame,
        regime_labels: np.ndarray
    ) -> Dict[str, Dict[str, float]]:
        """各レジームの特性を分析"""
        
        characteristics = {}
        
        for regime in regimes:
            cluster_label = regime.cluster_label
            
            # 該当するレジームのデータを抽出
            regime_mask = regime_labels == cluster_label
            regime_features = features[regime_mask]
            
            if len(regime_features) > 0:
                regime_stats = {
                    'mean_volatility': regime_features['volatility'].mean(),
                    'mean_return': regime_features['mean_return'].mean(),
                    'avg_momentum': regime_features['momentum_20'].mean(),
                    'volatility_persistence': regime_features['volatility'].autocorr(lag=1),
                    'trend_strength': abs(regime_features['momentum_20']).mean(),
                    'market_stress': (regime_features['volatility'] > regime_features['volatility'].quantile(0.8)).mean()
                }
                
                characteristics[regime.regime_name] = regime_stats
                
                # レジームオブジェクトの特性を更新
                regime.characteristics = regime_stats
        
        return characteristics
    
    def _analyze_regime_transitions(
        self,
        regime_labels: np.ndarray,
        dates: pd.DatetimeIndex
    ) -> List[Dict[str, Any]]:
        """レジーム転換を分析"""
        
        transitions = []
        
        for i in range(1, len(regime_labels)):
            if regime_labels[i] != regime_labels[i-1]:
                transition = {
                    'date': dates[i],
                    'from_regime': int(regime_labels[i-1]),
                    'to_regime': int(regime_labels[i]),
                    'transition_id': f"{regime_labels[i-1]}_{regime_labels[i]}"
                }
                transitions.append(transition)
        
        # 転換頻度の分析
        transition_matrix = self._calculate_transition_matrix(regime_labels)
        
        return transitions
    
    def _calculate_transition_matrix(
        self,
        regime_labels: np.ndarray
    ) -> np.ndarray:
        """レジーム転換マトリックスを計算"""
        
        n_regimes = len(np.unique(regime_labels))
        transition_matrix = np.zeros((n_regimes, n_regimes))
        
        for i in range(1, len(regime_labels)):
            from_regime = regime_labels[i-1]
            to_regime = regime_labels[i]
            transition_matrix[from_regime, to_regime] += 1
        
        # 正規化（行の合計を1にする）
        row_sums = transition_matrix.sum(axis=1)
        transition_matrix = transition_matrix / row_sums[:, np.newaxis]
        transition_matrix = np.nan_to_num(transition_matrix)
        
        return transition_matrix
    
    def _calculate_regime_stability(
        self,
        regime_labels: np.ndarray
    ) -> Dict[str, float]:
        """レジームの安定性を計算"""
        
        # レジーム持続期間の分析
        regime_durations = []
        current_regime = regime_labels[0]
        current_duration = 1
        
        for i in range(1, len(regime_labels)):
            if regime_labels[i] == current_regime:
                current_duration += 1
            else:
                regime_durations.append(current_duration)
                current_regime = regime_labels[i]
                current_duration = 1
        
        regime_durations.append(current_duration)
        
        return {
            'average_duration': np.mean(regime_durations),
            'median_duration': np.median(regime_durations),
            'duration_volatility': np.std(regime_durations),
            'stability_score': np.mean(regime_durations) / np.std(regime_durations) if np.std(regime_durations) > 0 else 0
        }
    
    def _analyze_correlation_structure(
        self,
        data: pd.DataFrame
    ) -> Dict[str, Any]:
        """相関構造を分析"""
        
        close_prices = data['close'] if 'close' in data.columns else data.iloc[:, -1]
        returns = close_prices.pct_change().dropna()
        
        # 自己相関分析
        autocorrelations = {}
        for lag in [1, 5, 10, 20]:
            autocorrelations[f'lag_{lag}'] = returns.autocorr(lag=lag)
        
        # ローリング相関
        rolling_autocorr = pd.DataFrame({
            f'autocorr_lag_{lag}': [returns.iloc[i:i+60].autocorr(lag=lag) 
                                  for i in range(len(returns)-60)] 
            for lag in [1, 5, 10]
        })
        
        return {
            'static_autocorrelations': autocorrelations,
            'correlation_stability': rolling_autocorr.std().mean(),
            'mean_correlation_strength': np.mean([abs(v) for v in autocorrelations.values()]),
            'correlation_persistence': rolling_autocorr.mean().mean()
        }
    
    def _analyze_volatility_regime(
        self,
        data: pd.DataFrame
    ) -> Dict[str, Any]:
        """ボラティリティレジームを分析"""
        
        close_prices = data['close'] if 'close' in data.columns else data.iloc[:, -1]
        returns = close_prices.pct_change().dropna()
        
        # ローリングボラティリティ
        rolling_vol = returns.rolling(20).std() * np.sqrt(252)
        
        # ボラティリティレジームの判定
        vol_quantiles = rolling_vol.quantile([0.33, 0.67])
        
        vol_regimes = pd.cut(rolling_vol, 
                           bins=[-np.inf, vol_quantiles.iloc[0], vol_quantiles.iloc[1], np.inf],
                           labels=['Low Vol', 'Medium Vol', 'High Vol'])
        
        # ボラティリティクラスタリング
        vol_persistence = rolling_vol.autocorr(lag=1)
        
        return {
            'average_volatility': rolling_vol.mean(),
            'volatility_range': (rolling_vol.min(), rolling_vol.max()),
            'volatility_persistence': vol_persistence,
            'regime_distribution': vol_regimes.value_counts(normalize=True).to_dict(),
            'volatility_stability': 1 - rolling_vol.std() / rolling_vol.mean() if rolling_vol.mean() > 0 else 0
        }
    
    def _analyze_trend_characteristics(
        self,
        data: pd.DataFrame
    ) -> Dict[str, Any]:
        """トレンド特性を分析"""
        
        close_prices = data['close'] if 'close' in data.columns else data.iloc[:, -1]
        returns = close_prices.pct_change().dropna()
        
        # 移動平均分析
        ma_short = close_prices.rolling(20).mean()
        ma_long = close_prices.rolling(50).mean()
        
        # トレンド強度
        trend_signal = (ma_short > ma_long).astype(int)
        trend_persistence = trend_signal.rolling(20).mean()
        
        # トレンド転換点
        trend_changes = trend_signal.diff().abs().sum()
        
        # モメンタム分析
        momentum_short = returns.rolling(5).mean()
        momentum_long = returns.rolling(20).mean()
        
        return {
            'trend_persistence_avg': trend_persistence.mean(),
            'trend_change_frequency': trend_changes / len(trend_signal),
            'momentum_correlation': momentum_short.corr(momentum_long),
            'trend_strength': abs(ma_short - ma_long).mean() / close_prices.mean(),
            'directional_bias': (returns > 0).mean() - 0.5  # 上昇バイアス
        }
    
    def _summarize_market_state(
        self,
        env_metrics: MarketEnvironmentMetrics,
        regime_analysis: Dict[str, Any],
        volatility_analysis: Dict[str, Any],
        trend_analysis: Dict[str, Any]
    ) -> Dict[str, Any]:
        """市場状態をサマリー"""
        
        # 市場状態の総合判定
        vol_level = "High" if env_metrics.volatility > 0.3 else "Medium" if env_metrics.volatility > 0.15 else "Low"
        trend_strength = "Strong" if env_metrics.trend_strength > 0.05 else "Moderate" if env_metrics.trend_strength > 0.02 else "Weak"
        stress_level = "High" if env_metrics.market_stress_level > 0.3 else "Medium" if env_metrics.market_stress_level > 0.15 else "Low"
        
        return {
            'volatility_level': vol_level,
            'trend_strength': trend_strength,
            'stress_level': stress_level,
            'market_efficiency': 1 - env_metrics.correlation_structure,
            'regime_count': len(regime_analysis.get('regimes', [])),
            'dominant_regime': self._identify_dominant_regime(regime_analysis),
            'market_character': self._characterize_market(env_metrics),
            'trading_environment': self._assess_trading_environment(
                env_metrics, volatility_analysis, trend_analysis
            )
        }
    
    def _identify_dominant_regime(
        self,
        regime_analysis: Dict[str, Any]
    ) -> str:
        """支配的なレジームを特定"""
        
        regimes = regime_analysis.get('regimes', [])
        if not regimes:
            return "Unknown"
        
        # 期間の長さで重み付けして最も支配的なレジームを特定
        regime_durations = {}
        for regime in regimes:
            duration = (regime.end_date - regime.start_date).days
            regime_name = regime.regime_name
            regime_durations[regime_name] = regime_durations.get(regime_name, 0) + duration
        
        if regime_durations:
            return max(regime_durations, key=regime_durations.get)
        
        return "Unknown"
    
    def _characterize_market(
        self,
        env_metrics: MarketEnvironmentMetrics
    ) -> str:
        """市場の特性を判定"""
        
        if env_metrics.volatility > 0.3 and env_metrics.market_stress_level > 0.3:
            return "Crisis/Stressed"
        elif env_metrics.trend_strength > 0.05 and env_metrics.volatility < 0.2:
            return "Trending/Stable"
        elif env_metrics.mean_reversion_factor > 0.3:
            return "Mean-Reverting/Choppy"
        elif env_metrics.momentum_factor > 0.02:
            return "Momentum/Directional"
        else:
            return "Neutral/Balanced"
    
    def _assess_trading_environment(
        self,
        env_metrics: MarketEnvironmentMetrics,
        volatility_analysis: Dict[str, Any],
        trend_analysis: Dict[str, Any]
    ) -> str:
        """取引環境を評価"""
        
        # 複数の要因を考慮した環境評価
        if (env_metrics.volatility < 0.25 and 
            trend_analysis['trend_persistence_avg'] > 0.6 and
            env_metrics.liquidity_proxy > 0.7):
            return "Favorable"
        elif (env_metrics.volatility > 0.4 or
              env_metrics.market_stress_level > 0.4):
            return "Challenging"
        else:
            return "Moderate"
    
    def _map_single_strategy_performance(
        self,
        result: BacktestResult,
        regimes: List[MarketRegime],
        market_data: pd.DataFrame
    ) -> StrategyPerformanceMapping:
        """単一戦略のパフォーマンスマッピング"""
        
        strategy_returns = result.returns
        regime_performance = {}
        regime_preferences = {}
        
        # StatisticalValidatorのインスタンスを一度だけ作成
        validator = StatisticalValidator(self.config)
        
        for regime in regimes:
            # レジーム期間のリターンを抽出
            regime_mask = ((strategy_returns.index >= regime.start_date) & 
                          (strategy_returns.index <= regime.end_date))
            regime_returns = strategy_returns[regime_mask]
            
            if len(regime_returns) > 0:
                # レジーム期間のメトリクス計算
                regime_metrics = validator.calculate_metrics(regime_returns)
                
                regime_performance[regime.regime_name] = regime_metrics
                
                # レジーム選好度（シャープレシオベース）
                preference_score = max(0, regime_metrics.sharpe_ratio)
                regime_preferences[regime.regime_name] = preference_score
        
        # 適応性スコア
        if regime_preferences:
            preference_values = list(regime_preferences.values())
            adaptability = 1 - (np.std(preference_values) / (np.mean(preference_values) + 0.1))
        else:
            adaptability = 0
        
        # 最適・問題レジームの特定
        if regime_preferences:
            sorted_prefs = sorted(regime_preferences.items(), key=lambda x: x[1], reverse=True)
            optimal_regimes = [name for name, score in sorted_prefs[:2] if score > 0]
            problematic_regimes = [name for name, score in sorted_prefs[-2:] if score < 0]
        else:
            optimal_regimes = []
            problematic_regimes = []
        
        return StrategyPerformanceMapping(
            strategy_name=f"Strategy_{result.strategy_id}",
            market_regime_performance=regime_performance,
            regime_preferences=regime_preferences,
            regime_adaptability=adaptability,
            optimal_regimes=optimal_regimes,
            problematic_regimes=problematic_regimes
        )
    
    def _analyze_strategy_regime_preferences(
        self,
        strategy_mappings: List[StrategyPerformanceMapping]
    ) -> Dict[str, Any]:
        """戦略のレジーム選好を比較分析"""
        
        if not strategy_mappings:
            return {}
        
        # 全戦略のレジーム選好を集約
        all_regime_names = set()
        for mapping in strategy_mappings:
            all_regime_names.update(mapping.regime_preferences.keys())
        
        regime_comparison = {}
        for regime_name in all_regime_names:
            regime_scores = []
            for mapping in strategy_mappings:
                score = mapping.regime_preferences.get(regime_name, 0)
                regime_scores.append(score)
            
            regime_comparison[regime_name] = {
                'mean_performance': np.mean(regime_scores),
                'performance_std': np.std(regime_scores),
                'best_strategy_count': sum(1 for score in regime_scores if score > np.mean(regime_scores)),
                'consensus_score': np.mean(regime_scores) * (1 - np.std(regime_scores))
            }
        
        return {
            'regime_comparison': regime_comparison,
            'most_favorable_regime': max(regime_comparison.keys(), 
                                       key=lambda x: regime_comparison[x]['consensus_score']),
            'most_challenging_regime': min(regime_comparison.keys(),
                                         key=lambda x: regime_comparison[x]['consensus_score']),
            'strategy_diversification': np.mean([m.regime_adaptability for m in strategy_mappings])
        }
    
    def _generate_regime_based_recommendations(
        self,
        strategy_mappings: List[StrategyPerformanceMapping],
        regimes: List[MarketRegime]
    ) -> Dict[str, Any]:
        """レジームベースの推奨事項を生成"""
        
        recommendations = {}
        
        for regime in regimes:
            regime_name = regime.regime_name
            
            # 該当レジームで最も良好なパフォーマンスの戦略を特定
            best_strategies = []
            for mapping in strategy_mappings:
                regime_perf = mapping.regime_preferences.get(regime_name, 0)
                if regime_perf > 0:
                    best_strategies.append((mapping.strategy_name, regime_perf))
            
            best_strategies.sort(key=lambda x: x[1], reverse=True)
            
            recommendations[regime_name] = {
                'recommended_strategies': [s[0] for s in best_strategies[:3]],
                'performance_scores': [s[1] for s in best_strategies[:3]],
                'regime_characteristics': regime.characteristics,
                'trading_advice': self._generate_trading_advice(regime, best_strategies)
            }
        
        return recommendations
    
    def _generate_trading_advice(
        self,
        regime: MarketRegime,
        best_strategies: List[Tuple[str, float]]
    ) -> str:
        """取引アドバイスを生成"""
        
        if not best_strategies:
            return "No strategies show positive performance in this regime"
        
        regime_name = regime.regime_name.lower()
        
        if "volatility" in regime_name and "high" in regime_name:
            return "High volatility environment - consider risk management and position sizing"
        elif "trending" in regime_name:
            return "Trending market - momentum strategies may be favorable"
        elif "consolidation" in regime_name or "sideways" in regime_name:
            return "Range-bound market - mean reversion strategies may work better"
        elif "breakout" in regime_name:
            return "Breakout environment - trend following with tight stops recommended"
        else:
            return "Mixed market conditions - diversified approach recommended"
    
    def _summarize_performance_mapping(
        self,
        strategy_mappings: List[StrategyPerformanceMapping]
    ) -> Dict[str, Any]:
        """パフォーマンスマッピングをサマリー"""
        
        if not strategy_mappings:
            return {}
        
        # 全体的な適応性
        avg_adaptability = np.mean([m.regime_adaptability for m in strategy_mappings])
        
        # 最も一貫性のある戦略
        best_adaptability = max(strategy_mappings, key=lambda x: x.regime_adaptability)
        
        # レジーム別の戦略数
        regime_strategy_count = {}
        for mapping in strategy_mappings:
            for regime_name in mapping.regime_preferences.keys():
                regime_strategy_count[regime_name] = regime_strategy_count.get(regime_name, 0) + 1
        
        return {
            'total_strategies': len(strategy_mappings),
            'average_adaptability': avg_adaptability,
            'most_adaptable_strategy': best_adaptability.strategy_name,
            'regime_coverage': regime_strategy_count,
            'overall_assessment': "Good" if avg_adaptability > 0.7 else "Moderate" if avg_adaptability > 0.4 else "Poor"
        }