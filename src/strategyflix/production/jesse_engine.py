from typing import Dict, List, Optional, Any, Callable, Union
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import logging
import json
import threading
import time
import subprocess
import os
from pathlib import Path
import yaml

from ..core.models import (
    Strategy, 
    BacktestResult, 
    Metrics, 
    Trade,
    CertificationLevel,
    ValidationStatus
)
from ..core.config import Config
from ..core.exceptions import (
    DeploymentError, 
    MonitoringError,
    ValidationError
)
from ..validation.statistical_validator import StatisticalValidator

logger = logging.getLogger(__name__)


@dataclass
class JesseStrategy:
    """Jesse用戦略定義"""
    strategy_id: str
    strategy_name: str
    strategy_class: str
    parameters: Dict[str, Any]
    symbol: str
    timeframe: str
    capital: float
    certification_level: CertificationLevel
    validation_metrics: Metrics
    deployment_config: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DeploymentResult:
    """デプロイメント結果"""
    strategy_id: str
    deployment_status: str
    deployment_time: datetime
    jesse_process_id: Optional[int]
    configuration_path: str
    initial_capital: float
    validation_summary: Dict[str, Any]
    error_message: Optional[str] = None


@dataclass
class TradingSession:
    """取引セッション"""
    session_id: str
    strategy_id: str
    start_time: datetime
    end_time: Optional[datetime]
    status: str  # 'running', 'stopped', 'error', 'completed'
    jesse_process: Optional[subprocess.Popen]
    live_trades: List[Trade] = field(default_factory=list)
    performance_metrics: Optional[Metrics] = None
    alerts: List[Dict[str, Any]] = field(default_factory=list)


class JesseEngine:
    """
    Jesse実運用エンジン
    
    統計的確証済み戦略のデプロイ機能、自動売買実行機能、
    パフォーマンス監視機能を提供
    """
    
    def __init__(self, config: Config):
        self.config = config
        self.validator = StatisticalValidator(config.statistical)
        
        # Jesse関連設定
        self.jesse_project_path = getattr(config, 'jesse_project_path', './jesse_strategies')
        self.min_certification_level = getattr(config, 'min_certification_level', CertificationLevel.SILVER)
        self.max_concurrent_strategies = getattr(config, 'max_concurrent_strategies', 3)
        
        # 実行中のセッション管理
        self.active_sessions: Dict[str, TradingSession] = {}
        self.deployment_history: List[DeploymentResult] = []
        self._session_lock = threading.Lock()
        
        # Jesse環境の初期化
        self._setup_jesse_environment()
        
        logger.info(f"JesseEngine initialized with project path: {self.jesse_project_path}")
    
    def deploy_strategy(
        self,
        strategy: Strategy,
        validation_result: Dict[str, Any],
        deployment_config: Optional[Dict[str, Any]] = None,
        strategy_logic: Optional[Dict[str, str]] = None
    ) -> DeploymentResult:
        """
        統計的確証済み戦略をJesseにデプロイ
        
        Args:
            strategy: デプロイ対象戦略
            validation_result: 統計的検証結果
            deployment_config: デプロイメント設定
            strategy_logic: 実際の戦略ロジック辞書（オプション）
            
        Returns:
            DeploymentResult: デプロイメント結果
        """
        try:
            # 統計的確証の検証
            self._validate_strategy_for_deployment(strategy, validation_result)
            
            # Jesse戦略の作成
            jesse_strategy = self._create_jesse_strategy(strategy, validation_result, deployment_config)
            
            # Jesse設定ファイルの生成
            config_path = self._generate_jesse_config(jesse_strategy)
            
            # Jesse戦略ファイルの生成
            strategy_path = self._generate_jesse_strategy_file(jesse_strategy, strategy_logic)
            
            # デプロイメント結果の記録
            deployment_result = DeploymentResult(
                strategy_id=strategy.id,
                deployment_status="deployed",
                deployment_time=datetime.now(),
                jesse_process_id=None,
                configuration_path=config_path,
                initial_capital=jesse_strategy.capital,
                validation_summary=self._create_validation_summary(validation_result)
            )
            
            self.deployment_history.append(deployment_result)
            
            logger.info(f"Strategy {strategy.name} successfully deployed to Jesse")
            return deployment_result
            
        except Exception as e:
            error_result = DeploymentResult(
                strategy_id=strategy.id,
                deployment_status="failed",
                deployment_time=datetime.now(),
                jesse_process_id=None,
                configuration_path="",
                initial_capital=0,
                validation_summary={},
                error_message=str(e)
            )
            
            self.deployment_history.append(error_result)
            logger.error(f"Strategy deployment failed: {e}")
            raise DeploymentError(f"Failed to deploy strategy {strategy.name}: {e}")
    
    def start_live_trading(
        self,
        strategy_id: str,
        trading_config: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        ライブトレーディングを開始
        
        Args:
            strategy_id: 戦略ID
            trading_config: 取引設定
            
        Returns:
            str: セッションID
        """
        with self._session_lock:
            # 並行実行数チェック
            active_count = sum(1 for s in self.active_sessions.values() if s.status == 'running')
            if active_count >= self.max_concurrent_strategies:
                raise DeploymentError(f"Maximum concurrent strategies limit reached: {self.max_concurrent_strategies}")
            
            # デプロイメント確認
            deployment = self._find_deployment(strategy_id)
            if not deployment:
                raise DeploymentError(f"Strategy {strategy_id} not deployed")
            
            # セッション作成
            session_id = f"session_{strategy_id}_{int(time.time())}"
            
            try:
                # Jesse プロセス起動
                jesse_process = self._start_jesse_process(deployment, trading_config)
                
                session = TradingSession(
                    session_id=session_id,
                    strategy_id=strategy_id,
                    start_time=datetime.now(),
                    end_time=None,
                    status='running',
                    jesse_process=jesse_process
                )
                
                self.active_sessions[session_id] = session
                
                logger.info(f"Live trading started for strategy {strategy_id}, session: {session_id}")
                return session_id
                
            except Exception as e:
                logger.error(f"Failed to start live trading: {e}")
                raise DeploymentError(f"Failed to start live trading: {e}")
    
    def stop_live_trading(self, session_id: str) -> None:
        """
        ライブトレーディングを停止
        
        Args:
            session_id: セッションID
        """
        with self._session_lock:
            if session_id not in self.active_sessions:
                raise MonitoringError(f"Session {session_id} not found")
            
            session = self.active_sessions[session_id]
            
            try:
                # Jesse プロセス停止
                if session.jesse_process and session.jesse_process.poll() is None:
                    session.jesse_process.terminate()
                    session.jesse_process.wait(timeout=30)
                
                # セッション状態更新
                session.status = 'stopped'
                session.end_time = datetime.now()
                
                logger.info(f"Live trading stopped for session: {session_id}")
                
            except Exception as e:
                session.status = 'error'
                session.end_time = datetime.now()
                logger.error(f"Error stopping live trading: {e}")
                raise MonitoringError(f"Error stopping session {session_id}: {e}")
    
    def get_live_performance(self, session_id: str) -> Dict[str, Any]:
        """
        ライブパフォーマンスを取得
        
        Args:
            session_id: セッションID
            
        Returns:
            Dict[str, Any]: パフォーマンス情報
        """
        if session_id not in self.active_sessions:
            raise MonitoringError(f"Session {session_id} not found")
        
        session = self.active_sessions[session_id]
        
        try:
            # Jesse の実行ログから情報を取得
            performance_data = self._extract_jesse_performance(session)
            
            # 統計的メトリクスの計算
            if performance_data.get('trades'):
                returns = self._calculate_returns_from_trades(performance_data['trades'])
                current_metrics = self.validator.calculate_metrics(returns)
                session.performance_metrics = current_metrics
            
            return {
                'session_id': session_id,
                'strategy_id': session.strategy_id,
                'status': session.status,
                'duration': (datetime.now() - session.start_time).total_seconds(),
                'trade_count': len(session.live_trades),
                'current_metrics': session.performance_metrics.__dict__ if session.performance_metrics else None,
                'jesse_performance': performance_data,
                'alerts': session.alerts
            }
            
        except Exception as e:
            logger.error(f"Error getting live performance: {e}")
            return {
                'session_id': session_id,
                'error': str(e),
                'status': 'error'
            }
    
    def get_deployment_status(self, strategy_id: str) -> Dict[str, Any]:
        """
        デプロイメント状態を取得
        
        Args:
            strategy_id: 戦略ID
            
        Returns:
            Dict[str, Any]: デプロイメント状態
        """
        deployment = self._find_deployment(strategy_id)
        
        if not deployment:
            return {'deployed': False, 'message': 'Strategy not deployed'}
        
        # アクティブセッション確認
        active_sessions = [s for s in self.active_sessions.values() 
                          if s.strategy_id == strategy_id and s.status == 'running']
        
        return {
            'deployed': True,
            'deployment_time': deployment.deployment_time.isoformat(),
            'deployment_status': deployment.deployment_status,
            'configuration_path': deployment.configuration_path,
            'initial_capital': deployment.initial_capital,
            'validation_summary': deployment.validation_summary,
            'active_sessions': len(active_sessions),
            'session_details': [
                {
                    'session_id': s.session_id,
                    'start_time': s.start_time.isoformat(),
                    'status': s.status,
                    'trade_count': len(s.live_trades)
                }
                for s in active_sessions
            ]
        }
    
    def emergency_stop_all(self) -> Dict[str, Any]:
        """
        全戦略の緊急停止
        
        Returns:
            Dict[str, Any]: 停止結果
        """
        logger.warning("Emergency stop initiated for all strategies")
        
        # ロックを保持して実行中のセッションIDを収集
        running_session_ids = []
        with self._session_lock:
            for session_id, session in self.active_sessions.items():
                if session.status == 'running':
                    running_session_ids.append(session_id)
        
        # ロックを解放してから各セッションを停止
        stopped_sessions = []
        failed_sessions = []
        
        for session_id in running_session_ids:
            try:
                self.stop_live_trading(session_id)
                stopped_sessions.append(session_id)
            except Exception as e:
                failed_sessions.append({'session_id': session_id, 'error': str(e)})
        
        return {
            'emergency_stop_time': datetime.now().isoformat(),
            'stopped_sessions': stopped_sessions,
            'failed_sessions': failed_sessions,
            'total_affected': len(stopped_sessions) + len(failed_sessions)
        }
    
    def _validate_strategy_for_deployment(
        self,
        strategy: Strategy,
        validation_result: Dict[str, Any]
    ) -> None:
        """デプロイメント前の戦略検証"""
        
        # 認証レベルチェック
        if strategy.certification_level.value < self.min_certification_level.value:
            raise ValidationError(
                f"Strategy certification level {strategy.certification_level.name} "
                f"is below minimum required {self.min_certification_level.name}"
            )
        
        # 検証状態チェック
        if strategy.validation_status != ValidationStatus.VALIDATED:
            raise ValidationError(
                f"Strategy validation status is {strategy.validation_status.name}, "
                "but VALIDATED is required for deployment"
            )
        
        # Walk-Forward結果チェック
        if 'walk_forward_analysis' in validation_result:
            wf_analysis = validation_result['walk_forward_analysis']
            overall_score = wf_analysis.get('overall_assessment', {}).get('overall_score', 0)
            
            if overall_score < 0.6:  # 60%以下は危険
                raise ValidationError(
                    f"Walk-Forward analysis score {overall_score:.2f} is too low for deployment"
                )
        
        # Out-of-Sample検証結果チェック
        if 'out_of_sample_validation' in validation_result:
            oos_result = validation_result['out_of_sample_validation']
            if not oos_result.get('is_significant', False):
                raise ValidationError(
                    "Out-of-sample validation is not statistically significant"
                )
    
    def _create_jesse_strategy(
        self,
        strategy: Strategy,
        validation_result: Dict[str, Any],
        deployment_config: Optional[Dict[str, Any]]
    ) -> JesseStrategy:
        """Jesse戦略オブジェクトを作成"""
        
        config = deployment_config or {}
        
        # デフォルト設定
        default_config = {
            'symbol': 'BTC-USDT',
            'timeframe': '1h',
            'capital': 10000,
            'exchange': 'Binance Futures'
        }
        
        default_config.update(config)
        
        return JesseStrategy(
            strategy_id=strategy.id,
            strategy_name=strategy.name,
            strategy_class=f"Strategy{strategy.id.replace('-', '')}",
            parameters=strategy.parameters,
            symbol=default_config['symbol'],
            timeframe=default_config['timeframe'],
            capital=default_config['capital'],
            certification_level=strategy.certification_level,
            validation_metrics=self._extract_validation_metrics(validation_result),
            deployment_config=default_config
        )
    
    def _generate_jesse_config(self, jesse_strategy: JesseStrategy) -> str:
        """Jesse設定ファイルを生成"""
        
        config_dir = Path(self.jesse_project_path) / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        
        # Jesse設定の作成
        jesse_config = {
            'exchanges': {
                jesse_strategy.deployment_config.get('exchange', 'Binance Futures'): {
                    'fee': 0.0004,
                    'type': 'futures',
                    'settlement_currency': 'USDT'
                }
            },
            'logging': {
                'level': 'INFO',
                'file': f'logs/{jesse_strategy.strategy_id}.log'
            },
            'strategy': {
                'class': jesse_strategy.strategy_class,
                'symbol': jesse_strategy.symbol,
                'timeframe': jesse_strategy.timeframe,
                'capital': jesse_strategy.capital,
                'parameters': jesse_strategy.parameters
            },
            'risk_management': {
                'max_drawdown': 0.20,  # 20%
                'daily_loss_limit': 0.05,  # 5%
                'position_size_limit': 0.30  # 30%
            }
        }
        
        config_path = config_dir / f"{jesse_strategy.strategy_id}_config.yaml"
        
        with open(config_path, 'w') as f:
            yaml.dump(jesse_config, f, default_flow_style=False)
        
        logger.info(f"Generated Jesse config: {config_path}")
        return str(config_path)
    
    def _generate_jesse_strategy_file(
        self, 
        jesse_strategy: JesseStrategy, 
        strategy_logic: Optional[Dict[str, str]] = None
    ) -> str:
        """Jesse戦略ファイルを生成
        
        Args:
            jesse_strategy: Jesse戦略オブジェクト
            strategy_logic: 実際の戦略ロジック辞書（オプション）
        """
        
        strategies_dir = Path(self.jesse_project_path) / "strategies"
        strategies_dir.mkdir(parents=True, exist_ok=True)
        
        # 戦略テンプレートの生成
        strategy_template = self._create_strategy_template(jesse_strategy, strategy_logic)
        
        strategy_path = strategies_dir / f"{jesse_strategy.strategy_class}.py"
        
        with open(strategy_path, 'w') as f:
            f.write(strategy_template)
        
        logger.info(f"Generated Jesse strategy file: {strategy_path}")
        return str(strategy_path)
    
    def _create_strategy_template(
        self, 
        jesse_strategy: JesseStrategy, 
        strategy_logic: Optional[Dict[str, str]] = None
    ) -> str:
        """Jesse戦略テンプレートを作成
        
        Args:
            jesse_strategy: Jesse戦略オブジェクト
            strategy_logic: 実際の戦略ロジック辞書
                - 'entry_long': ロングエントリーロジック
                - 'entry_short': ショートエントリーロジック
                - 'exit_long': ロングエグジットロジック
                - 'exit_short': ショートエグジットロジック
                - 'position_management': ポジション管理ロジック
        """
        
        # デフォルトロジック（フォールバック用）
        default_logic = {
            'entry_long': '''# Example: Simple moving average crossover
        fast_ma = ta.sma(self.candles, period=self.fast_period)
        slow_ma = ta.sma(self.candles, period=self.slow_period)
        
        return utils.crossed(fast_ma, slow_ma, direction='above')''',
            
            'entry_short': '''# Example: Simple moving average crossover
        fast_ma = ta.sma(self.candles, period=self.fast_period)
        slow_ma = ta.sma(self.candles, period=self.slow_period)
        
        return utils.crossed(fast_ma, slow_ma, direction='below')''',
            
            'exit_long': '''# Default long exit logic
        return False''',
            
            'exit_short': '''# Default short exit logic
        return False''',
            
            'position_management': '''# Implement position management logic if needed
        pass'''
        }
        
        # 提供されたロジックでデフォルトを上書き
        if strategy_logic:
            default_logic.update(strategy_logic)
        
        template = f'''
import jesse.indicators as ta
from jesse.strategies import Strategy
from jesse import utils


class {jesse_strategy.strategy_class}(Strategy):
    """
    Statistically validated strategy: {jesse_strategy.strategy_name}
    Certification Level: {jesse_strategy.certification_level.name}
    Validation Metrics: Sharpe {jesse_strategy.validation_metrics.sharpe_ratio:.3f}
    """
    
    def __init__(self):
        super().__init__()
        
        # Strategy parameters from statistical validation
        {self._format_parameters(jesse_strategy.parameters)}
        
        # Risk management
        self.stop_loss_percentage = 0.02  # 2%
        self.take_profit_percentage = 0.06  # 6%
        
    def should_long(self) -> bool:
        """Long entry logic"""
        {default_logic['entry_long']}
    
    def should_short(self) -> bool:
        """Short entry logic"""  
        {default_logic['entry_short']}
    
    def should_cancel_entry(self) -> bool:
        """Cancel entry logic"""
        return False
    
    def go_long(self):
        """Execute long position"""
        qty = utils.size_to_qty(
            self.capital * 0.1,  # 10% of capital
            self.price
        )
        
        self.buy = qty, self.price
        
        # Set stop loss and take profit
        self.stop_loss = qty, self.price * (1 - self.stop_loss_percentage)
        self.take_profit = qty, self.price * (1 + self.take_profit_percentage)
    
    def go_short(self):
        """Execute short position"""
        qty = utils.size_to_qty(
            self.capital * 0.1,  # 10% of capital  
            self.price
        )
        
        self.sell = qty, self.price
        
        # Set stop loss and take profit
        self.stop_loss = qty, self.price * (1 + self.stop_loss_percentage)
        self.take_profit = qty, self.price * (1 - self.take_profit_percentage)
    
    def update_position(self):
        """Update position logic"""
        {default_logic['position_management']}
'''
        
        return template
    
    def _format_parameters(self, parameters: Dict[str, Any]) -> str:
        """パラメータを文字列形式にフォーマット"""
        formatted = []
        for key, value in parameters.items():
            if isinstance(value, str):
                formatted.append(f"        self.{key} = '{value}'")
            else:
                formatted.append(f"        self.{key} = {value}")
        
        return '\n'.join(formatted) if formatted else "        # No parameters"
    
    def _setup_jesse_environment(self) -> None:
        """Jesse環境をセットアップ"""
        project_path = Path(self.jesse_project_path)
        
        # ディレクトリ作成
        directories = ['strategies', 'config', 'logs', 'data']
        for directory in directories:
            (project_path / directory).mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Jesse environment setup completed at {project_path}")
    
    def _start_jesse_process(
        self,
        deployment: DeploymentResult,
        trading_config: Optional[Dict[str, Any]]
    ) -> subprocess.Popen:
        """Jesse プロセスを起動"""
        
        config = trading_config or {}
        
        # Jesse実行コマンドの構築
        cmd = [
            'jesse',
            'live',
            '--config', deployment.configuration_path
        ]
        
        # 追加オプション
        if config.get('debug'):
            cmd.append('--debug')
        
        if config.get('paper_trading', True):  # デフォルトでペーパートレーディング
            cmd.append('--paper')
        
        # プロセス起動
        process = subprocess.Popen(
            cmd,
            cwd=self.jesse_project_path,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        logger.info(f"Started Jesse process with PID: {process.pid}")
        return process
    
    def _extract_jesse_performance(self, session: TradingSession) -> Dict[str, Any]:
        """Jesse実行ログからパフォーマンス情報を抽出"""
        
        # この実装はサンプルです。実際のJesseログ形式に合わせて調整が必要
        try:
            if session.jesse_process and session.jesse_process.stdout:
                # 最近のログを読み取り
                performance_data = {
                    'total_trades': len(session.live_trades),
                    'current_balance': 0,  # Jesseログから抽出
                    'unrealized_pnl': 0,   # Jesseログから抽出
                    'daily_pnl': 0,        # Jesseログから抽出
                    'last_update': datetime.now().isoformat()
                }
                
                return performance_data
            
        except Exception as e:
            logger.warning(f"Failed to extract Jesse performance: {e}")
        
        return {'error': 'Unable to extract performance data'}
    
    def _calculate_returns_from_trades(self, trades: List[Dict[str, Any]]) -> pd.Series:
        """取引データからリターンシリーズを計算"""
        
        if not trades:
            return pd.Series(dtype=float)
        
        # 簡単な実装例
        returns = []
        for trade in trades:
            pnl_percent = trade.get('pnl_percent', 0)
            returns.append(pnl_percent / 100)  # パーセントから小数に変換
        
        return pd.Series(returns)
    
    def _find_deployment(self, strategy_id: str) -> Optional[DeploymentResult]:
        """戦略IDからデプロイメント結果を検索"""
        for deployment in self.deployment_history:
            if (deployment.strategy_id == strategy_id and 
                deployment.deployment_status == "deployed"):
                return deployment
        return None
    
    def _create_validation_summary(self, validation_result: Dict[str, Any]) -> Dict[str, Any]:
        """検証結果のサマリーを作成"""
        summary = {
            'validation_date': datetime.now().isoformat(),
            'has_out_of_sample': 'out_of_sample_validation' in validation_result,
            'has_walk_forward': 'walk_forward_analysis' in validation_result,
            'has_benchmark_comparison': 'benchmark_comparison' in validation_result
        }
        
        # Out-of-Sample結果
        if 'out_of_sample_validation' in validation_result:
            oos = validation_result['out_of_sample_validation']
            summary['out_of_sample'] = {
                'is_significant': oos.get('is_significant', False),
                'p_value': oos.get('p_value', 1.0),
                'performance_decay': oos.get('performance_decay', 1.0)
            }
        
        # Walk-Forward結果
        if 'walk_forward_analysis' in validation_result:
            wf = validation_result['walk_forward_analysis']
            overall_assessment = wf.get('overall_assessment', {})
            summary['walk_forward'] = {
                'overall_score': overall_assessment.get('overall_score', 0),
                'rating': overall_assessment.get('rating', 'Unknown'),
                'total_periods': wf.get('total_periods', 0)
            }
        
        return summary
    
    def _extract_validation_metrics(self, validation_result: Dict[str, Any]) -> Metrics:
        """検証結果からメトリクスを抽出"""
        
        # デフォルトメトリクス
        default_metrics = Metrics(
            total_return=0.0,
            sharpe_ratio=0.0,
            max_drawdown=0.0,
            win_rate=0.0,
            profit_factor=1.0,
            trade_count=0,
            statistical_significance=0.0
        )
        
        # Out-of-Sample結果からメトリクスを抽出
        if 'out_of_sample_validation' in validation_result:
            oos_metrics = validation_result['out_of_sample_validation'].get('metrics')
            if oos_metrics:
                return oos_metrics
        
        # Walk-Forward結果からメトリクスを抽出
        if 'walk_forward_analysis' in validation_result:
            wf_analysis = validation_result['walk_forward_analysis']
            aggregate_perf = wf_analysis.get('aggregate_performance', {})
            if 'aggregate_metrics' in aggregate_perf:
                return aggregate_perf['aggregate_metrics']
        
        return default_metrics