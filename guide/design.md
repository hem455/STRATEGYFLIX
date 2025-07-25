# Design Document

## Overview

STRATEGYFLIXは、統計的厳密性を重視した暗号資産自動売買システムです。Netflix風のモダンなUIを通じて、研究フェーズでの厳密な統計検証から実運用フェーズでの自動売買まで、一貫したワークフローを提供します。

システムの核心は「統計的確証済み戦略のみを実運用する」という哲学にあり、データスヌーピングを完全に排除し、Out-of-Sample検証による真の戦略性能評価を実現します。

## Architecture

### システム全体アーキテクチャ

```mermaid
graph TB
    subgraph "Presentation Layer"
        UI[Netflix風 Dashboard UI]
        API[REST API Gateway]
    end
    
    subgraph "Application Layer"
        AUTH[認証・認可サービス]
        ORCH[オーケストレーションサービス]
        STAT[統計検証サービス]
    end
    
    subgraph "Research Engine"
        VBT[vectorbt バックテストエンジン]
        OPT[Optuna 最適化エンジン]
        VAL[Out-of-Sample検証エンジン]
        WFA[Walk-Forward分析エンジン]
    end
    
    subgraph "Trading Engine"
        JESSE[Jesse 実運用エンジン]
        RISK[リスク管理エンジン]
        MONITOR[統計的監視エンジン]
    end
    
    subgraph "Data Layer"
        SPLIT[データ分割管理]
        REDIS[Redis キャッシュ]
        POSTGRES[PostgreSQL DB]
        TIMESERIES[時系列データストア]
    end
    
    subgraph "External Services"
        GMO[GMOコイン WebSocket API]
        MARKET[市場データプロバイダー]
    end
    
    UI --> API
    API --> AUTH
    API --> ORCH
    ORCH --> STAT
    ORCH --> VBT
    ORCH --> JESSE
    
    VBT --> OPT
    VBT --> VAL
    VAL --> WFA
    
    JESSE --> RISK
    JESSE --> MONITOR
    
    STAT --> SPLIT
    VBT --> SPLIT
    JESSE --> SPLIT
    
    SPLIT --> REDIS
    SPLIT --> POSTGRES
    SPLIT --> TIMESERIES
    
    JESSE --> GMO
    VBT --> MARKET
```

### レイヤー別責務

#### 1. Presentation Layer
- **Netflix風 Dashboard UI**: Plotly Dashベースの統計結果表示UI
- **REST API Gateway**: フロントエンドとバックエンドの統一インターフェース

#### 2. Application Layer
- **認証・認可サービス**: ユーザー管理とアクセス制御
- **オーケストレーションサービス**: 研究・実運用フローの制御
- **統計検証サービス**: 統計的有意性検定とバリデーション

#### 3. Research Engine
- **vectorbt バックテストエンジン**: 高速並列バックテスト実行
- **Optuna 最適化エンジン**: ベイズ最適化によるパラメータ調整
- **Out-of-Sample検証エンジン**: 未知データでの性能検証
- **Walk-Forward分析エンジン**: 時系列安定性分析

#### 4. Trading Engine
- **Jesse 実運用エンジン**: 統計的確証済み戦略の自動売買
- **リスク管理エンジン**: 統計的異常検知とフェイルセーフ
- **統計的監視エンジン**: リアルタイム性能監視

#### 5. Data Layer
- **データ分割管理**: 訓練/テスト期間の厳密分離
- **Redis キャッシュ**: 高速データアクセス
- **PostgreSQL DB**: 構造化データ永続化
- **時系列データストア**: 価格・取引データ管理

## Components and Interfaces

### 1. 統計検証コンポーネント

#### StatisticalValidator
```python
class StatisticalValidator:
    def validate_out_of_sample(
        self, 
        strategy_results: StrategyResults,
        split_config: DataSplitConfig
    ) -> ValidationResult
    
    def calculate_performance_decay(
        self,
        in_sample_metrics: Metrics,
        out_of_sample_metrics: Metrics
    ) -> PerformanceDecay
    
    def run_significance_tests(
        self,
        returns: pd.Series
    ) -> SignificanceTestResult
```

#### DataSplitManager
```python
class DataSplitManager:
    def create_split(
        self,
        data: pd.DataFrame,
        split_type: SplitType,
        train_ratio: float
    ) -> DataSplit
    
    def enforce_split_integrity(
        self,
        split: DataSplit
    ) -> bool
    
    def prevent_data_snooping(
        self,
        split: DataSplit,
        access_request: AccessRequest
    ) -> bool
```

### 2. 研究エンジンコンポーネント

#### VectorbtEngine
```python
class VectorbtEngine:
    def run_backtest(
        self,
        strategy: Strategy,
        data: pd.DataFrame,
        parameters: Dict
    ) -> BacktestResult
    
    def parallel_optimization(
        self,
        strategy: Strategy,
        data: pd.DataFrame,
        param_space: Dict
    ) -> OptimizationResult
```

#### OptunaOptimizer
```python
class OptunaOptimizer:
    def optimize_parameters(
        self,
        objective_function: Callable,
        param_space: Dict,
        n_trials: int
    ) -> OptimizationResult
    
    def apply_statistical_constraints(
        self,
        trial: optuna.Trial,
        constraints: StatisticalConstraints
    ) -> bool
```

### 3. 実運用エンジンコンポーネント

#### JesseEngine
```python
class JesseEngine:
    def deploy_strategy(
        self,
        validated_strategy: ValidatedStrategy
    ) -> DeploymentResult
    
    def execute_trades(
        self,
        signals: TradingSignals
    ) -> ExecutionResult
    
    def monitor_performance(
        self,
        strategy_id: str
    ) -> PerformanceMetrics
```

#### StatisticalMonitor
```python
class StatisticalMonitor:
    def detect_performance_drift(
        self,
        current_metrics: Metrics,
        expected_metrics: Metrics
    ) -> DriftDetectionResult
    
    def check_statistical_anomalies(
        self,
        returns: pd.Series
    ) -> AnomalyDetectionResult
```

### 4. UIコンポーネント

#### StatisticalDashboard
```python
class StatisticalDashboard:
    def render_performance_comparison(
        self,
        in_sample: Metrics,
        out_of_sample: Metrics
    ) -> dash.html.Div
    
    def render_confidence_badges(
        self,
        validation_results: List[ValidationResult]
    ) -> dash.html.Div
    
    def render_walk_forward_analysis(
        self,
        wfa_results: WalkForwardResult
    ) -> dash.html.Div
```

## Data Models

### 1. 統計検証関連モデル

```python
@dataclass
class DataSplit:
    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime
    split_type: SplitType
    is_locked: bool = False

@dataclass
class ValidationResult:
    strategy_id: str
    in_sample_metrics: Metrics
    out_of_sample_metrics: Metrics
    performance_decay: float
    p_value: float
    confidence_level: float
    is_statistically_significant: bool
    certification_level: CertificationLevel

@dataclass
class PerformanceDecay:
    decay_percentage: float
    is_acceptable: bool
    warning_level: WarningLevel
    
enum CertificationLevel:
    GOLD = "gold"      # 全検定クリア、本番稼働推奨
    SILVER = "silver"  # 基本検定クリア、要注意監視
    BRONZE = "bronze"  # 一部検定のみ、研究継続推奨
    RED = "red"        # 統計的に無意味、稼働禁止
```

### 2. 戦略・取引関連モデル

```python
@dataclass
class Strategy:
    id: str
    name: str
    parameters: Dict[str, Any]
    validation_status: ValidationStatus
    certification_level: CertificationLevel
    created_at: datetime
    last_validated_at: datetime

@dataclass
class BacktestResult:
    strategy_id: str
    returns: pd.Series
    trades: List[Trade]
    metrics: Metrics
    execution_time: float
    data_period: DateRange

@dataclass
class Metrics:
    total_return: float
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    profit_factor: float
    trade_count: int
    statistical_significance: float
```

### 3. 監視・アラート関連モデル

```python
@dataclass
class StatisticalAlert:
    alert_type: AlertType
    severity: Severity
    message: str
    strategy_id: str
    triggered_at: datetime
    metrics: Dict[str, float]

@dataclass
class PerformanceDrift:
    strategy_id: str
    expected_return: float
    actual_return: float
    drift_magnitude: float
    is_significant: bool
    detected_at: datetime
```

## Error Handling

### 1. 統計検証エラー

```python
class StatisticalValidationError(Exception):
    """統計検証プロセスでのエラー"""
    pass

class DataSnoopingError(StatisticalValidationError):
    """データスヌーピング検出時のエラー"""
    pass

class InsufficientSampleSizeError(StatisticalValidationError):
    """統計的に不十分なサンプルサイズエラー"""
    pass

class PerformanceDecayError(StatisticalValidationError):
    """許容範囲を超えるパフォーマンス劣化エラー"""
    pass
```

### 2. 取引実行エラー

```python
class TradingExecutionError(Exception):
    """取引実行時のエラー"""
    pass

class StatisticalAnomalyError(TradingExecutionError):
    """統計的異常検知時のエラー"""
    pass

class RiskLimitExceededError(TradingExecutionError):
    """リスク限度超過エラー"""
    pass
```

### 3. エラーハンドリング戦略

#### 段階的フェイルセーフ
1. **警告レベル**: ログ記録とアラート送信
2. **注意レベル**: 一時停止と管理者通知
3. **危険レベル**: 緊急停止と全取引停止
4. **致命的レベル**: システム全体停止

#### 統計的異常対応
```python
def handle_statistical_anomaly(anomaly: StatisticalAnomaly):
    if anomaly.severity == Severity.HIGH:
        # 緊急停止
        emergency_stop_all_strategies()
        send_critical_alert(anomaly)
    elif anomaly.severity == Severity.MEDIUM:
        # 該当戦略のみ停止
        stop_strategy(anomaly.strategy_id)
        send_warning_alert(anomaly)
    else:
        # 監視強化
        increase_monitoring_frequency(anomaly.strategy_id)
        log_anomaly(anomaly)
```

## Testing Strategy

### 1. 統計検証テスト

#### 単体テスト
- データ分割の整合性テスト
- 統計的有意性検定の正確性テスト
- Performance Decay計算の検証テスト

#### 統合テスト
- End-to-End統計検証フローテスト
- データスヌーピング防止機能テスト
- Walk-Forward分析の一貫性テスト

### 2. バックテストエンジンテスト

#### パフォーマンステスト
- 大量データでの並列処理性能テスト
- メモリ使用量最適化テスト
- 計算精度検証テスト

#### 信頼性テスト
- 長時間実行安定性テスト
- エラー回復機能テスト
- データ整合性テスト

### 3. 実運用エンジンテスト

#### シミュレーションテスト
- 模擬取引環境での動作テスト
- 異常市況での対応テスト
- フェイルセーフ機能テスト

#### ストレステスト
- 高頻度取引負荷テスト
- ネットワーク障害対応テスト
- 同時多戦略実行テスト

### 4. テスト自動化

#### CI/CDパイプライン
```yaml
test_pipeline:
  - unit_tests:
      - statistical_validation_tests
      - data_split_tests
      - performance_calculation_tests
  
  - integration_tests:
      - end_to_end_validation_flow
      - backtest_engine_integration
      - trading_engine_integration
  
  - performance_tests:
      - load_testing
      - stress_testing
      - memory_profiling
  
  - security_tests:
      - data_access_control
      - api_security_scan
      - dependency_vulnerability_scan
```

#### 統計的品質保証
- 検証結果の再現性テスト
- 統計的有意性の一貫性テスト
- ベンチマーク比較の正確性テスト

この設計書では、統計的厳密性を保証しながら、高性能なバックテストと信頼性の高い実運用を実現するアーキテクチャを提案しています。特に、データスヌーピング防止とOut-of-Sample検証を中心とした統計検証レイヤーが、システム全体の信頼性を支える重要な要素となっています。