from typing import Optional
from dataclasses import dataclass
import os


@dataclass
class DatabaseConfig:
    """データベース接続設定"""
    postgres_url: str
    redis_url: str
    max_connections: int = 10
    connection_timeout: int = 30


@dataclass
class TradingConfig:
    """取引関連設定"""
    max_position_size: float
    max_drawdown_threshold: float
    risk_per_trade: float
    emergency_stop_threshold: float
    
    # GMOコイン API設定
    gmo_api_key: Optional[str] = None
    gmo_secret_key: Optional[str] = None
    gmo_websocket_url: str = "wss://api.coin.z.com/ws/public/v1"


@dataclass
class StatisticalConfig:
    """統計検証設定"""
    significance_level: float = 0.05
    min_sample_size: int = 30
    max_performance_decay: float = 0.5  # 50%
    confidence_level: float = 0.95
    bonferroni_correction: bool = True


@dataclass
class BacktestConfig:
    """バックテスト設定"""
    commission: float = 0.001  # 0.1%
    slippage: float = 0.0005   # 0.05%
    max_parallel_processes: int = 4
    memory_limit_gb: int = 8


@dataclass
class UIConfig:
    """UI設定"""
    host: str = "0.0.0.0"
    port: int = 8050
    debug: bool = False
    theme: str = "netflix"


@dataclass
class Config:
    """アプリケーション全体設定"""
    database: DatabaseConfig
    trading: TradingConfig
    statistical: StatisticalConfig
    backtest: BacktestConfig
    ui: UIConfig
    
    @classmethod
    def from_env(cls) -> "Config":
        """環境変数から設定を読み込み"""
        return cls(
            database=DatabaseConfig(
                postgres_url=os.getenv(
                    "POSTGRES_URL", 
                    "postgresql://user:password@localhost/strategyflix"
                ),
                redis_url=os.getenv("REDIS_URL", "redis://localhost:6379"),
                max_connections=int(os.getenv("DB_MAX_CONNECTIONS", "10")),
                connection_timeout=int(os.getenv("DB_CONNECTION_TIMEOUT", "30"))
            ),
            trading=TradingConfig(
                max_position_size=float(os.getenv("MAX_POSITION_SIZE", "1.0")),
                max_drawdown_threshold=float(os.getenv("MAX_DRAWDOWN_THRESHOLD", "0.2")),
                risk_per_trade=float(os.getenv("RISK_PER_TRADE", "0.02")),
                emergency_stop_threshold=float(os.getenv("EMERGENCY_STOP_THRESHOLD", "0.1")),
                gmo_api_key=os.getenv("GMO_API_KEY"),
                gmo_secret_key=os.getenv("GMO_SECRET_KEY"),
                gmo_websocket_url=os.getenv(
                    "GMO_WEBSOCKET_URL", 
                    "wss://api.coin.z.com/ws/public/v1"
                )
            ),
            statistical=StatisticalConfig(
                significance_level=float(os.getenv("SIGNIFICANCE_LEVEL", "0.05")),
                min_sample_size=int(os.getenv("MIN_SAMPLE_SIZE", "30")),
                max_performance_decay=float(os.getenv("MAX_PERFORMANCE_DECAY", "0.5")),
                confidence_level=float(os.getenv("CONFIDENCE_LEVEL", "0.95")),
                bonferroni_correction=os.getenv("BONFERRONI_CORRECTION", "true").lower() == "true"
            ),
            backtest=BacktestConfig(
                commission=float(os.getenv("COMMISSION", "0.001")),
                slippage=float(os.getenv("SLIPPAGE", "0.0005")),
                max_parallel_processes=int(os.getenv("MAX_PARALLEL_PROCESSES", "4")),
                memory_limit_gb=int(os.getenv("MEMORY_LIMIT_GB", "8"))
            ),
            ui=UIConfig(
                host=os.getenv("UI_HOST", "0.0.0.0"),
                port=int(os.getenv("UI_PORT", "8050")),
                debug=os.getenv("DEBUG", "false").lower() == "true",
                theme=os.getenv("UI_THEME", "netflix")
            )
        )