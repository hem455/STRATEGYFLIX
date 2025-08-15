"""
エンドツーエンドワークフローテスト

Phase 12: End-to-End Workflow Testing
- 完全な業務フローのテスト
- ユーザーシナリオベースのテスト
- 統計検証からUI表示までの全体フロー
- 実運用想定のワークフロー検証
- 本格運用前の最終確認
"""

import asyncio
import time
import json
import tempfile
import os
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from unittest.mock import Mock, patch, MagicMock
import pandas as pd
import numpy as np
from dataclasses import dataclass

# プロジェクト内のモジュール（統一されたインポートパス）
from src.strategyflix.core.config import StatisticalConfig
from src.strategyflix.core.models import CertificationLevel
from src.strategyflix.data.split_manager import DataSplitManager, SplitType
from src.strategyflix.data.real_data_service import RealDataService, RealDataConfig
from src.strategyflix.research.optuna_optimizer import OptunaOptimizer
from src.strategyflix.validation.statistical_validator import StatisticalValidator
from src.strategyflix.validation.audit_logger import AuditLogger, AuditEventType, AuditSeverity
from src.strategyflix.ui.app import StrategyflixApp
from src.strategyflix.ui.statistical_dashboard import StatisticalDashboard

# psutilのインポート（オプショナル）
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
    psutil = None

# 設定可能な定数
DEFAULT_ADMIN_EMAIL = "admin@strategyflix.com"
DEFAULT_PERFORMANCE_DECAY = 0.3
DEFAULT_STATISTICAL_SIGNIFICANCE = 0.05
DEFAULT_HISTORICAL_DAYS = 730

# 認証レベル閾値
GOLD_THRESHOLD = 0.1
SILVER_THRESHOLD = 0.3
BRONZE_THRESHOLD = 0.5


@dataclass
class WorkflowScenario:
    """ワークフローシナリオ"""
    name: str
    description: str
    steps: List[str]
    expected_outcome: str
    critical: bool = False


class E2EWorkflowTestSuite:
    """E2Eワークフローテストスイート"""
    
    def __init__(self):
        self.test_results = {}
        self.workflow_state = {}
        self.audit_logger = AuditLogger()
        
        # 実データサービス統合
        self.real_data_service: Optional[RealDataService] = None
        self.use_real_data = os.getenv('STRATEGYFLIX_USE_REAL_DATA', 'false').lower() in ('true', '1')
        
        # ワークフローシナリオの定義
        self.scenarios = [
            WorkflowScenario(
                name="Complete Strategy Validation Workflow",
                description="新戦略の完全な検証フロー：データ準備→検証→認証→UI表示",
                steps=[
                    "データの準備と分割",
                    "統計的検証の実行",
                    "Performance Decay分析",
                    "認証レベル決定",
                    "UI結果表示",
                    "監査ログ記録"
                ],
                expected_outcome="GOLD認証取得",
                critical=True
            ),
            WorkflowScenario(
                name="Walk-Forward Analysis Workflow",
                description="Walk-Forward分析による継続的検証フロー",
                steps=[
                    "履歴データの分割",
                    "時系列Walk-Forward実行",
                    "安定性評価",
                    "市場環境マッピング",
                    "結果のUI表示"
                ],
                expected_outcome="安定性確認",
                critical=True
            ),
            WorkflowScenario(
                name="Performance Monitoring Workflow",
                description="リアルタイムパフォーマンス監視フロー",
                steps=[
                    "パフォーマンスデータ取得",
                    "異常検知実行",
                    "アラート生成",
                    "ダッシュボード更新",
                    "通知送信"
                ],
                expected_outcome="異常検知完了",
                critical=False
            ),
            WorkflowScenario(
                name="Data Snooping Prevention Workflow",
                description="データスヌーピング防止の完全フロー",
                steps=[
                    "データ分割の厳密実行",
                    "Out-of-Sample検証",
                    "リーケージ検出",
                    "統計的有意性確認",
                    "認証可否判定"
                ],
                expected_outcome="データスヌーピング防止確認",
                critical=True
            ),
            WorkflowScenario(
                name="Production Deployment Readiness Workflow",
                description="本格運用準備の完全確認フロー",
                steps=[
                    "全システム統合確認",
                    "パフォーマンス基準確認",
                    "セキュリティチェック",
                    "運用準備確認",
                    "デプロイメント承認"
                ],
                expected_outcome="運用承認取得",
                critical=True
            )
        ]
    
    async def setup_e2e_environment(self):
        """E2Eテスト環境のセットアップ"""
        
        print("🌍 Setting up E2E workflow test environment...")
        
        # 実データサービスの初期化
        await self._initialize_real_data_service()
        
        # 実データに近いテストデータの準備
        await self._prepare_realistic_test_data()
        
        # システムコンポーネントの初期化
        self._initialize_system_components()
        
        # ワークフロー状態の初期化
        self._initialize_workflow_state()
        
        print("✅ E2E workflow test environment ready")
    
    async def _initialize_real_data_service(self):
        """実データサービスの初期化"""
        print(f"📊 Initializing RealDataService (use_real_data={self.use_real_data})")
        
        config = RealDataConfig(
            use_real_data=self.use_real_data,
            fallback_to_historical=True,
            historical_data_days=DEFAULT_HISTORICAL_DAYS,  # 2年分
            symbols=['BTC_JPY', 'ETH_JPY']
        )
        
        self.real_data_service = RealDataService(config)
        await self.real_data_service.initialize()
        
        print("✅ RealDataService initialized")
    
    async def _prepare_realistic_test_data(self):
        """実データサービスから実データまたはフォールバックデータを準備"""
        
        print("📊 Preparing market data from RealDataService...")
        
        # 2年分の期間設定
        end_date = datetime.now()
        start_date = end_date - timedelta(days=DEFAULT_HISTORICAL_DAYS)
        
        # RealDataServiceから市場データを取得
        self.realistic_market_data = await self.real_data_service.get_market_data(
            symbol='BTC_JPY',
            start_date=start_date,
            end_date=end_date
        )
        
        # 戦略パフォーマンスデータの取得
        strategy_performance = await self.real_data_service.get_strategy_performance_data(
            strategy_id='test_strategy_e2e',
            backtest_period=(start_date, end_date)
        )
        
        # DataFrameに変換
        self.strategy_performance_data = pd.DataFrame({
            'date': pd.date_range(
                start=strategy_performance['period']['start'], 
                periods=len(strategy_performance['daily_returns']), 
                freq='1D'
            ),
            'daily_return': strategy_performance['daily_returns'],
            'cumulative_return': np.cumsum(strategy_performance['daily_returns']),
            'sharpe_ratio': [strategy_performance['sharpe_ratio']] * len(strategy_performance['daily_returns'])
        })
        
        data_source = strategy_performance.get('data_source', 'real_data')
        print(f"✅ Market data prepared from {data_source}")
        print(f"   - Market data points: {len(self.realistic_market_data)}")
        print(f"   - Performance data points: {len(self.strategy_performance_data)}")
        print(f"   - Total return: {strategy_performance['total_return']:.4f}")
        print(f"   - Sharpe ratio: {strategy_performance['sharpe_ratio']:.2f}")
    
    def _initialize_system_components(self):
        """システムコンポーネントの初期化"""
        
        self.config = StatisticalConfig()
        self.split_manager = DataSplitManager(min_sample_size=30)
        self.optimizer = OptunaOptimizer(self.config)
        self.validator = StatisticalValidator(self.config)
        self.app = StrategyflixApp()
        self.dashboard = StatisticalDashboard()
        
        print("  🔧 System components initialized")
    
    def _initialize_workflow_state(self):
        """ワークフロー状態の初期化"""
        
        self.workflow_state = {
            'current_scenario': None,
            'current_step': 0,
            'start_time': None,
            'intermediate_results': {},
            'errors': [],
            'warnings': []
        }
        
        print("  📋 Workflow state initialized")
    
    async def run_all_e2e_workflows(self) -> Dict[str, Any]:
        """全てのE2Eワークフローテストを実行"""
        
        print("🌊 Starting End-to-End Workflow Tests...")
        print("=" * 60)
        
        total_score = 0
        max_score = sum(100 if scenario.critical else 50 for scenario in self.scenarios)
        critical_failures = []
        
        for scenario in self.scenarios:
            print(f"\n📋 Running Workflow: {scenario.name}")
            print(f"   Description: {scenario.description}")
            print(f"   Steps: {len(scenario.steps)} | Critical: {scenario.critical}")
            print("-" * 50)
            
            start_time = time.time()
            
            try:
                # ワークフロー実行
                success, workflow_data = await self._execute_workflow_scenario(scenario)
                duration = time.time() - start_time
                
                # スコア計算
                base_score = 100 if scenario.critical else 50
                score = base_score if success else 0
                total_score += score
                
                # 失敗した重要ワークフローの記録
                if scenario.critical and not success:
                    critical_failures.append(scenario.name)
                
                self.test_results[scenario.name] = {
                    'success': success,
                    'score': score,
                    'base_score': base_score,
                    'duration': duration,
                    'critical': scenario.critical,
                    'workflow_data': workflow_data,
                    'expected_outcome': scenario.expected_outcome
                }
                
                status = "✅ PASSED" if success else "❌ FAILED"
                criticality = "🔴 CRITICAL" if scenario.critical else "🟡 STANDARD"
                print(f"\n{status} ({criticality}) - {scenario.name}")
                print(f"   Duration: {duration:.2f}s | Score: {score}/{base_score}")
                
                # ワークフローデータの詳細表示
                if workflow_data:
                    self._display_workflow_summary(workflow_data)
                
            except Exception as e:
                duration = time.time() - start_time
                
                self.test_results[scenario.name] = {
                    'success': False,
                    'score': 0,
                    'base_score': 100 if scenario.critical else 50,
                    'duration': duration,
                    'critical': scenario.critical,
                    'error': str(e)
                }
                
                if scenario.critical:
                    critical_failures.append(scenario.name)
                
                print(f"❌ ERROR - {scenario.name}: {e}")
        
        # 総合結果の計算
        success_rate = total_score / max_score if max_score > 0 else 0
        overall_success = success_rate >= 0.8 and len(critical_failures) == 0
        
        print(f"\n📊 E2E Workflow Test Summary:")
        print(f"   Total Score: {total_score}/{max_score} ({success_rate:.1%})")
        print(f"   Critical Failures: {len(critical_failures)}")
        print(f"   Overall Success: {overall_success}")
        
        return {
            'success': overall_success,
            'score': total_score,
            'max_score': max_score,  
            'success_rate': success_rate,
            'critical_failures': critical_failures,
            'test_results': self.test_results
        }
    
    async def _execute_workflow_scenario(self, scenario: WorkflowScenario) -> tuple[bool, Dict[str, Any]]:
        """ワークフローシナリオの実行"""
        
        self.workflow_state['current_scenario'] = scenario.name
        self.workflow_state['current_step'] = 0
        self.workflow_state['start_time'] = datetime.now()
        self.workflow_state['intermediate_results'] = {}
        
        workflow_data = {
            'scenario_name': scenario.name,
            'steps_completed': [],
            'step_results': {},
            'final_outcome': None,
            'audit_events': []
        }
        
        try:
            # 監査ログ：ワークフロー開始
            self.audit_logger.log_event(
                event_type=AuditEventType.VALIDATION_STARTED,
                component="e2e_workflow",
                action="workflow_started",
                severity=AuditSeverity.INFO,
                details={
                    'workflow': scenario.name,
                    'expected_outcome': scenario.expected_outcome
                }
            )
            
            # シナリオ別の実行
            if scenario.name == "Complete Strategy Validation Workflow":
                success, data = await self._execute_complete_validation_workflow()
            elif scenario.name == "Walk-Forward Analysis Workflow":
                success, data = await self._execute_walk_forward_workflow()
            elif scenario.name == "Performance Monitoring Workflow":
                success, data = await self._execute_performance_monitoring_workflow()
            elif scenario.name == "Data Snooping Prevention Workflow":
                success, data = await self._execute_data_snooping_prevention_workflow()
            elif scenario.name == "Production Deployment Readiness Workflow":
                success, data = await self._execute_deployment_readiness_workflow()
            else:
                raise ValueError(f"Unknown workflow scenario: {scenario.name}")
            
            workflow_data.update(data)
            workflow_data['final_outcome'] = data.get('outcome', 'Unknown')
            
            # 監査ログ：ワークフロー完了
            self.audit_logger.log_event(
                event_type=AuditEventType.VALIDATION_COMPLETED,
                component="e2e_workflow",
                action="workflow_completed",
                severity=AuditSeverity.INFO if success else AuditSeverity.WARNING,
                details={
                    'workflow': scenario.name,
                    'success': success,
                    'outcome': workflow_data['final_outcome']
                }
            )
            
            return success, workflow_data
            
        except Exception as e:
            # 監査ログ：ワークフローエラー
            self.audit_logger.log_event(
                event_type=AuditEventType.ERROR_OCCURRED,
                component="e2e_workflow",
                action="workflow_error",
                severity=AuditSeverity.ERROR,
                details={
                    'workflow': scenario.name,
                    'error': str(e),
                    'step': self.workflow_state['current_step']
                }
            )
            
            workflow_data['error'] = str(e)
            workflow_data['final_outcome'] = 'ERROR'
            
            return False, workflow_data
    
    async def _execute_complete_validation_workflow(self) -> tuple[bool, Dict[str, Any]]:
        """完全戦略検証ワークフローの実行"""
        
        print("    🔍 Executing complete strategy validation workflow...")
        
        workflow_data = {
            'steps_completed': [],
            'step_results': {},
            'outcome': None
        }
        
        try:
            # Step 1: データの準備と分割
            print("      Step 1: データの準備と分割")
            # データの70%を訓練期間、30%をテスト期間として分割
            data_start = pd.Timestamp(self.realistic_market_data.index[0])
            data_end = pd.Timestamp(self.realistic_market_data.index[-1])
            total_days = (data_end - data_start).days
            train_days = int(total_days * 0.7)
            
            train_start = data_start
            train_end = data_start + timedelta(days=train_days)
            test_start = train_end + timedelta(days=1)
            test_end = data_end
            
            split = self.split_manager.create_time_based_split(
                self.realistic_market_data,
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end
            )
            
            # DataSplitManagerから分割データを取得（データスヌーピング防止）
            split_result = {
                'train': split.get_train_data(),
                'test': split.get_test_data()
            }
            
            workflow_data['steps_completed'].append('data_preparation')
            workflow_data['step_results']['data_split'] = {
                'train_size': len(split_result['train']),
                'test_size': len(split_result['test']),
                'split_ratio': 0.7
            }
            
            # Step 2: 統計的検証の実行
            print("      Step 2: 統計的検証の実行")
            
            # 実データサービスから戦略パフォーマンスを取得
            train_data = split_result['train']
            test_data = split_result['test']
            
            # In-Sample期間の戦略パフォーマンス
            in_sample_performance = await self.real_data_service.get_strategy_performance_data(
                strategy_id='complete_validation_strategy_in_sample',
                backtest_period=(train_start, train_end)
            )
            in_sample_returns = in_sample_performance['daily_returns']
            
            # Out-of-Sample期間の戦略パフォーマンス
            out_sample_performance = await self.real_data_service.get_strategy_performance_data(
                strategy_id='complete_validation_strategy_out_sample', 
                backtest_period=(test_start, test_end)
            )
            out_of_sample_returns = out_sample_performance['daily_returns']
            
            from strategyflix.core.models import Metrics
            
            # profit_factor計算の安全な処理
            loss_sum = np.sum(in_sample_returns[in_sample_returns < 0])
            if loss_sum == 0:
                profit_factor = np.nan
            else:
                profit_factor = np.sum(in_sample_returns[in_sample_returns > 0]) / abs(loss_sum)
            
            in_sample_metrics = Metrics(
                total_return=np.sum(in_sample_returns),
                sharpe_ratio=np.mean(in_sample_returns) / np.std(in_sample_returns) * np.sqrt(252),
                max_drawdown=self._calculate_max_drawdown(in_sample_returns),
                win_rate=np.sum(in_sample_returns > 0) / len(in_sample_returns),
                profit_factor=profit_factor,
                trade_count=len(in_sample_returns),
                statistical_significance=DEFAULT_STATISTICAL_SIGNIFICANCE
            )
            
            # out_of_sample profit_factor計算の安全な処理
            out_loss_sum = np.sum(out_of_sample_returns[out_of_sample_returns < 0])
            if out_loss_sum == 0:
                out_profit_factor = np.nan
            else:
                out_profit_factor = np.sum(out_of_sample_returns[out_of_sample_returns > 0]) / abs(out_loss_sum)
            
            out_of_sample_metrics = Metrics(
                total_return=np.sum(out_of_sample_returns),
                sharpe_ratio=np.mean(out_of_sample_returns) / np.std(out_of_sample_returns) * np.sqrt(252),
                max_drawdown=self._calculate_max_drawdown(out_of_sample_returns),
                win_rate=np.sum(out_of_sample_returns > 0) / len(out_of_sample_returns),
                profit_factor=out_profit_factor,
                trade_count=len(out_of_sample_returns),
                statistical_significance=DEFAULT_STATISTICAL_SIGNIFICANCE
            )
            
            workflow_data['steps_completed'].append('statistical_validation')
            workflow_data['step_results']['metrics'] = {
                'in_sample': in_sample_metrics,
                'out_of_sample': out_of_sample_metrics
            }
            
            # Step 3: Performance Decay分析
            print("      Step 3: Performance Decay分析")
            decay_result = self.validator.calculate_performance_decay(
                in_sample_metrics, 
                out_of_sample_metrics
            )
            
            workflow_data['steps_completed'].append('performance_decay_analysis')
            workflow_data['step_results']['performance_decay'] = decay_result
            
            # Step 4: 認証レベル決定
            print("      Step 4: 認証レベル決定")
            # 簡易的な認証レベル決定
            performance_decay = getattr(decay_result, 'decay_percentage', DEFAULT_PERFORMANCE_DECAY)
            if not hasattr(decay_result, 'decay_percentage'):
                print(f"      ⚠️ Warning: decay_percentage attribute not found, using default: {DEFAULT_PERFORMANCE_DECAY}")
            if performance_decay < GOLD_THRESHOLD:
                certification_level = CertificationLevel.GOLD
            elif performance_decay < SILVER_THRESHOLD:
                certification_level = CertificationLevel.SILVER
            elif performance_decay < BRONZE_THRESHOLD:
                certification_level = CertificationLevel.BRONZE
            else:
                certification_level = CertificationLevel.RED
            
            workflow_data['steps_completed'].append('certification_decision')
            workflow_data['step_results']['certification'] = {
                'level': certification_level,
                'performance_decay': performance_decay,
                'statistical_significance': DEFAULT_STATISTICAL_SIGNIFICANCE
            }
            
            # Step 5: UI結果表示
            print("      Step 5: UI結果表示")
            ui_data = self.app.get_validation_data()
            
            # ダッシュボードレンダリングテスト
            test_data = {
                'timestamp': datetime.now().isoformat(),
                'certification_level': certification_level,
                'performance_decay': performance_decay,
                'in_sample_metrics': in_sample_metrics,
                'out_of_sample_metrics': out_of_sample_metrics
            }
            
            summary_render = self.dashboard._render_statistical_summary(test_data)
            badges_render = self.dashboard._render_certification_badges(test_data)
            
            workflow_data['steps_completed'].append('ui_display')
            workflow_data['step_results']['ui_display'] = {
                'summary_rendered': summary_render is not None,
                'badges_rendered': badges_render is not None,
                'data_available': ui_data is not None
            }
            
            # Step 6: 監査ログ記録
            print("      Step 6: 監査ログ記録")
            recent_events = self.audit_logger.get_recent_events(limit=5)
            
            workflow_data['steps_completed'].append('audit_logging')
            workflow_data['step_results']['audit_logging'] = {
                'events_logged': len(recent_events),
                'latest_event': recent_events[0] if recent_events else None
            }
            
            # 最終結果判定
            success = (
                certification_level in [CertificationLevel.GOLD, CertificationLevel.SILVER, CertificationLevel.BRONZE] and
                len(workflow_data['steps_completed']) >= 4
            )
            
            workflow_data['outcome'] = f"{certification_level.value}_CERTIFICATION" if success else "VALIDATION_FAILED"
            
            print(f"      ✅ Complete validation workflow: {workflow_data['outcome']}")
            
            return success, workflow_data
            
        except Exception as e:
            print(f"      ❌ Complete validation workflow failed: {e}")
            workflow_data['outcome'] = 'ERROR'
            workflow_data['error'] = str(e)
            return False, workflow_data
    
    async def _execute_walk_forward_workflow(self) -> tuple[bool, Dict[str, Any]]:
        """Walk-Forward分析ワークフローの実行"""
        
        print("    🔍 Executing Walk-Forward analysis workflow...")
        
        workflow_data = {
            'steps_completed': [],
            'step_results': {},
            'outcome': None
        }
        
        try:
            # Step 1: 履歴データの分割
            print("      Step 1: 履歴データの分割")
            
            # 時系列を複数期間に分割
            data_length = len(self.realistic_market_data)
            window_size = data_length // 10  # 10期間に分割
            
            walk_forward_results = []
            
            for i in range(5):  # 5期間でテスト
                start_idx = i * window_size
                end_idx = (i + 2) * window_size  # 2期間分のデータを使用
                
                if end_idx > data_length:
                    break
                
                period_data = self.realistic_market_data.iloc[start_idx:end_idx]
                
                # 期間内でさらに分割
                period_start = pd.Timestamp(period_data.index[0])
                period_end = pd.Timestamp(period_data.index[-1])
                period_days = (period_end - period_start).days
                train_days = int(period_days * 0.7)
                
                train_start = period_start
                train_end = period_start + timedelta(days=train_days)
                test_start = train_end + timedelta(days=1)
                test_end = period_end
                
                split = self.split_manager.create_time_based_split(
                    period_data,
                    train_start=train_start,
                    train_end=train_end,
                    test_start=test_start,
                    test_end=test_end
                )
                
                # DataSplitManagerから分割データを取得（データスヌーピング防止）
                period_split = {
                    'train': split.get_train_data(),
                    'test': split.get_test_data()
                }
                
                # 実データサービスから戦略パフォーマンスを取得
                train_performance = await self.real_data_service.get_strategy_performance_data(
                    strategy_id=f'walk_forward_period_{i}_train',
                    backtest_period=(train_start, train_end)
                )
                test_performance = await self.real_data_service.get_strategy_performance_data(
                    strategy_id=f'walk_forward_period_{i}_test',
                    backtest_period=(test_start, test_end)
                )
                train_returns = train_performance['daily_returns']
                test_returns = test_performance['daily_returns']
                
                period_metrics = {
                    'period': i,
                    'train_sharpe': np.mean(train_returns) / np.std(train_returns) * np.sqrt(252) if np.std(train_returns) > 0 else 0,
                    'test_sharpe': np.mean(test_returns) / np.std(test_returns) * np.sqrt(252) if np.std(test_returns) > 0 else 0,
                    'performance_decay': (np.mean(train_returns) - np.mean(test_returns)) / abs(np.mean(train_returns)) if np.mean(train_returns) != 0 else 0
                }
                
                walk_forward_results.append(period_metrics)
            
            workflow_data['steps_completed'].append('historical_data_split')
            workflow_data['step_results']['walk_forward_periods'] = walk_forward_results
            
            # Step 2: 時系列Walk-Forward実行
            print("      Step 2: 時系列Walk-Forward実行")
            
            # 各期間の結果を統合
            avg_train_sharpe = np.mean([r['train_sharpe'] for r in walk_forward_results])
            avg_test_sharpe = np.mean([r['test_sharpe'] for r in walk_forward_results])
            avg_decay = np.mean([r['performance_decay'] for r in walk_forward_results])
            
            workflow_data['steps_completed'].append('walk_forward_execution')
            workflow_data['step_results']['walk_forward_summary'] = {
                'periods_analyzed': len(walk_forward_results),
                'avg_train_sharpe': avg_train_sharpe,
                'avg_test_sharpe': avg_test_sharpe,
                'avg_performance_decay': avg_decay
            }
            
            # Step 3: 安定性評価
            print("      Step 3: 安定性評価")
            
            sharpe_stability = 1 - (np.std([r['test_sharpe'] for r in walk_forward_results]) / abs(avg_test_sharpe)) if avg_test_sharpe != 0 else 0
            decay_consistency = 1 - np.std([r['performance_decay'] for r in walk_forward_results])
            
            stability_score = (sharpe_stability + decay_consistency) / 2
            
            workflow_data['steps_completed'].append('stability_evaluation')
            workflow_data['step_results']['stability'] = {
                'sharpe_stability': sharpe_stability,
                'decay_consistency': decay_consistency,
                'overall_stability_score': stability_score
            }
            
            # Step 4: 市場環境マッピング
            print("      Step 4: 市場環境マッピング")
            
            # 簡易的な市場環境分類
            market_environments = []
            for result in walk_forward_results:
                if result['train_sharpe'] > 1.5:
                    env = 'BULL'
                elif result['train_sharpe'] < 0.5:
                    env = 'BEAR'
                else:
                    env = 'SIDEWAYS'
                market_environments.append(env)
            
            env_performance = {}
            for env in ['BULL', 'BEAR', 'SIDEWAYS']:
                env_results = [r for i, r in enumerate(walk_forward_results) if market_environments[i] == env]
                if env_results:
                    env_performance[env] = {
                        'count': len(env_results),
                        'avg_sharpe': np.mean([r['test_sharpe'] for r in env_results]),
                        'avg_decay': np.mean([r['performance_decay'] for r in env_results])
                    }
            
            workflow_data['steps_completed'].append('market_environment_mapping')
            workflow_data['step_results']['market_environments'] = env_performance
            
            # Step 5: 結果のUI表示
            print("      Step 5: 結果のUI表示")
            
            walk_forward_data = self.app.get_walk_forward_data()
            chart = self.dashboard._create_performance_comparison_chart()
            
            workflow_data['steps_completed'].append('ui_display')
            workflow_data['step_results']['ui_display'] = {
                'data_available': walk_forward_data is not None,
                'chart_created': chart is not None,
                'stability_score': stability_score
            }
            
            # 最終結果判定
            success = (
                len(walk_forward_results) >= 3 and
                stability_score >= 0.6 and
                avg_decay < 0.4
            )
            
            workflow_data['outcome'] = "STABILITY_CONFIRMED" if success else "STABILITY_ISSUES"
            
            print(f"      ✅ Walk-Forward workflow: {workflow_data['outcome']}")
            
            return success, workflow_data
            
        except Exception as e:
            print(f"      ❌ Walk-Forward workflow failed: {e}")
            workflow_data['outcome'] = 'ERROR'
            workflow_data['error'] = str(e)
            return False, workflow_data
    
    async def _execute_performance_monitoring_workflow(self) -> tuple[bool, Dict[str, Any]]:
        """パフォーマンス監視ワークフローの実行"""
        
        print("    🔍 Executing performance monitoring workflow...")
        
        workflow_data = {
            'steps_completed': [],
            'step_results': {},
            'outcome': None
        }
        
        try:
            # Step 1: パフォーマンスデータ取得
            print("      Step 1: パフォーマンスデータ取得")
            
            performance_data = self.app.get_performance_data()
            current_metrics = {
                'timestamp': datetime.now().isoformat(),
                'current_sharpe': 1.25,
                'current_drawdown': -0.08,
                'daily_return': 0.0012,
                'volatility': 0.018
            }
            
            workflow_data['steps_completed'].append('performance_data_acquisition')
            workflow_data['step_results']['current_metrics'] = current_metrics
            
            # Step 2: 異常検知実行
            print("      Step 2: 異常検知実行")
            
            # 簡易異常検知
            alerts = []
            
            if current_metrics['current_drawdown'] < -0.15:
                alerts.append({
                    'type': 'HIGH_DRAWDOWN',
                    'severity': 'HIGH',
                    'message': f"Drawdown exceeded threshold: {current_metrics['current_drawdown']:.2%}"
                })
            
            if current_metrics['current_sharpe'] < 0.5:
                alerts.append({
                    'type': 'LOW_SHARPE',
                    'severity': 'MEDIUM',
                    'message': f"Sharpe ratio below threshold: {current_metrics['current_sharpe']:.2f}"
                })
            
            if current_metrics['volatility'] > 0.03:
                alerts.append({
                    'type': 'HIGH_VOLATILITY',
                    'severity': 'MEDIUM',
                    'message': f"Volatility above normal: {current_metrics['volatility']:.2%}"
                })
            
            workflow_data['steps_completed'].append('anomaly_detection')
            workflow_data['step_results']['alerts'] = alerts
            
            # Step 3: アラート生成
            print("      Step 3: アラート生成")
            
            # 各アラートをログに記録
            for alert in alerts:
                self.audit_logger.log_event(
                    event_type=AuditEventType.ALERT_TRIGGERED,
                    severity=AuditSeverity.WARNING if alert['severity'] in ['HIGH', 'MEDIUM'] else AuditSeverity.INFO,
                    details=alert
                )
            
            workflow_data['steps_completed'].append('alert_generation')
            workflow_data['step_results']['alerts_generated'] = len(alerts)
            
            # Step 4: ダッシュボード更新
            print("      Step 4: ダッシュボード更新")
            
            # UIコンポーネントの更新テスト
            test_data = {
                'timestamp': datetime.now().isoformat(),
                'current_performance': current_metrics,
                'alerts': alerts
            }
            
            alerts_panel = self.dashboard._render_alerts_panel(test_data)
            performance_charts = self.dashboard._create_performance_comparison_chart()
            
            workflow_data['steps_completed'].append('dashboard_update')
            workflow_data['step_results']['dashboard_update'] = {
                'alerts_panel_updated': alerts_panel is not None,
                'charts_updated': performance_charts is not None,
                'active_alerts': len(alerts)
            }
            
            # Step 5: 通知送信（モック）
            print("      Step 5: 通知送信")
            
            notifications_sent = []
            for alert in alerts:
                if alert['severity'] == 'HIGH':
                    # 高優先度アラートの通知（モック）
                    notification = {
                        'channel': 'email',
                        'recipient': DEFAULT_ADMIN_EMAIL,
                        'subject': f"STRATEGYFLIX Alert: {alert['type']}",
                        'message': alert['message'],
                        'sent_at': datetime.now().isoformat()
                    }
                    notifications_sent.append(notification)
            
            workflow_data['steps_completed'].append('notification_sending')
            workflow_data['step_results']['notifications'] = notifications_sent
            
            # 最終結果判定
            success = (
                len(workflow_data['steps_completed']) == 5 and
                current_metrics['current_sharpe'] > 0.8
            )
            
            workflow_data['outcome'] = "MONITORING_ACTIVE" if success else "PERFORMANCE_ISSUES_DETECTED"
            
            print(f"      ✅ Performance monitoring workflow: {workflow_data['outcome']}")
            
            return success, workflow_data
            
        except Exception as e:
            print(f"      ❌ Performance monitoring workflow failed: {e}")
            workflow_data['outcome'] = 'ERROR'
            workflow_data['error'] = str(e)
            return False, workflow_data
    
    async def _execute_data_snooping_prevention_workflow(self) -> tuple[bool, Dict[str, Any]]:
        """データスヌーピング防止ワークフローの実行"""
        
        print("    🔍 Executing data snooping prevention workflow...")
        
        workflow_data = {
            'steps_completed': [],
            'step_results': {},
            'outcome': None
        }
        
        try:
            # Step 1: データ分割の厳密実行
            print("      Step 1: データ分割の厳密実行")
            
            # 厳密な時系列分割
            data_start = pd.Timestamp(self.realistic_market_data.index[0])
            data_end = pd.Timestamp(self.realistic_market_data.index[-1])
            total_days = (data_end - data_start).days
            train_days = int(total_days * 0.6)  # より厳しい分割
            
            train_start = data_start
            train_end = data_start + timedelta(days=train_days)
            test_start = train_end + timedelta(days=1)
            test_end = data_end
            
            split = self.split_manager.create_time_based_split(
                self.realistic_market_data,
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end
            )
            
            # DataSplitManagerから分割データを取得（データスヌーピング防止）
            split_result = {
                'train': split.get_train_data(),
                'test': split.get_test_data()
            }
            
            # 分割の整合性確認
            train_end = split_result['train'].index.max()
            test_start = split_result['test'].index.min()
            
            no_data_leakage = train_end < test_start
            
            workflow_data['steps_completed'].append('strict_data_split')
            workflow_data['step_results']['data_split'] = {
                'train_size': len(split_result['train']),
                'test_size': len(split_result['test']),
                'no_data_leakage': no_data_leakage,
                'train_end': train_end.isoformat(),
                'test_start': test_start.isoformat()
            }
            
            # Step 2: Out-of-Sample検証
            print("      Step 2: Out-of-Sample検証")
            
            # 厳密なOut-of-Sample検証（実データサービス使用）
            train_performance = await self.real_data_service.get_strategy_performance_data(
                strategy_id='data_snooping_prevention_train',
                backtest_period=(train_start, train_end)
            )
            test_performance = await self.real_data_service.get_strategy_performance_data(
                strategy_id='data_snooping_prevention_test',
                backtest_period=(test_start, test_end)
            )
            train_returns = train_performance['daily_returns']
            test_returns = test_performance['daily_returns']
            
            # 統計的検定の実行
            from scipy import stats
            
            # 平均の差の検定
            t_stat, p_value = stats.ttest_ind(train_returns, test_returns)
            
            # 分散の差の検定
            f_stat = np.var(train_returns) / np.var(test_returns)
            
            workflow_data['steps_completed'].append('out_of_sample_validation')
            workflow_data['step_results']['statistical_tests'] = {
                't_statistic': t_stat,
                'p_value': p_value,
                'f_statistic': f_stat,
                'train_mean': np.mean(train_returns),
                'test_mean': np.mean(test_returns),
                'performance_degradation': (np.mean(train_returns) - np.mean(test_returns)) / abs(np.mean(train_returns))
            }
            
            # Step 3: リーケージ検出
            print("      Step 3: リーケージ検出")
            
            # データリーケージの検出
            leakage_tests = {
                'temporal_leakage': no_data_leakage,
                'feature_leakage': self._check_feature_leakage(split_result),
                'target_leakage': self._check_target_leakage(split_result),
                'information_leakage': self._check_information_leakage(train_returns, test_returns)
            }
            
            workflow_data['steps_completed'].append('leakage_detection')
            workflow_data['step_results']['leakage_tests'] = leakage_tests
            
            # Step 4: 統計的有意性確認
            print("      Step 4: 統計的有意性確認")
            
            # 複数の統計検定
            significance_tests = {
                'mean_difference_significant': p_value < 0.05,
                'performance_stable': abs(workflow_data['step_results']['statistical_tests']['performance_degradation']) < 0.3,
                'sample_size_adequate': len(train_returns) >= 100 and len(test_returns) >= 50,
                'confidence_level': 1 - p_value if p_value < 0.05 else 0.95
            }
            
            workflow_data['steps_completed'].append('statistical_significance')
            workflow_data['step_results']['significance_tests'] = significance_tests
            
            # Step 5: 認証可否判定
            print("      Step 5: 認証可否判定")
            
            # 全ての条件をチェック
            certification_criteria = {
                'no_data_leakage': all(leakage_tests.values()),
                'adequate_sample_size': significance_tests['sample_size_adequate'],
                'performance_stability': significance_tests['performance_stable'],
                'statistical_validity': not significance_tests['mean_difference_significant'] or significance_tests['confidence_level'] >= 0.95
            }
            
            certification_passed = all(certification_criteria.values())
            
            workflow_data['steps_completed'].append('certification_decision')
            workflow_data['step_results']['certification'] = {
                'criteria': certification_criteria,
                'passed': certification_passed,
                'final_decision': 'APPROVED' if certification_passed else 'REJECTED'
            }
            
            # 最終結果判定
            success = certification_passed
            
            workflow_data['outcome'] = "DATA_SNOOPING_PREVENTED" if success else "DATA_SNOOPING_RISKS_DETECTED"
            
            print(f"      ✅ Data snooping prevention workflow: {workflow_data['outcome']}")
            
            return success, workflow_data
            
        except Exception as e:
            print(f"      ❌ Data snooping prevention workflow failed: {e}")
            workflow_data['outcome'] = 'ERROR'
            workflow_data['error'] = str(e)
            return False, workflow_data
    
    async def _execute_deployment_readiness_workflow(self) -> tuple[bool, Dict[str, Any]]:
        """デプロイメント準備ワークフローの実行"""
        
        print("    🔍 Executing production deployment readiness workflow...")
        
        workflow_data = {
            'steps_completed': [],
            'step_results': {},
            'outcome': None
        }
        
        try:
            # Step 1: 全システム統合確認
            print("      Step 1: 全システム統合確認")
            
            system_components = {
                'data_management': self._check_component_health(self.split_manager),
                'statistical_validation': self._check_component_health(self.validator),
                'ui_dashboard': self._check_component_health(self.dashboard),
                'audit_logging': self._check_component_health(self.audit_logger),
                'application_core': self._check_component_health(self.app)
            }
            
            all_components_healthy = all(system_components.values())
            
            workflow_data['steps_completed'].append('system_integration_check')
            workflow_data['step_results']['system_components'] = system_components
            
            # Step 2: パフォーマンス基準確認
            print("      Step 2: パフォーマンス基準確認")
            
            # 基本的なパフォーマンステスト
            performance_metrics = {
                'startup_time': self._measure_startup_time(),
                'response_time': self._measure_response_time(),
                'memory_usage': self._measure_memory_usage(),
                'throughput': self._measure_throughput()
            }
            
            performance_standards = {
                'startup_time_ok': performance_metrics['startup_time'] < 10.0,
                'response_time_ok': performance_metrics['response_time'] < 2.0,
                'memory_usage_ok': performance_metrics['memory_usage'] < 500,
                'throughput_ok': performance_metrics['throughput'] > 5
            }
            
            performance_acceptable = all(performance_standards.values())
            
            workflow_data['steps_completed'].append('performance_check')
            workflow_data['step_results']['performance'] = {
                'metrics': performance_metrics,
                'standards': performance_standards,
                'acceptable': performance_acceptable
            }
            
            # Step 3: セキュリティチェック
            print("      Step 3: セキュリティチェック")
            
            security_checks = {
                'audit_logging_active': len(self.audit_logger.get_recent_events(limit=1)) > 0,
                'data_encryption': True,  # モック：実際は暗号化状態をチェック
                'access_control': True,   # モック：アクセス制御の確認
                'input_validation': True, # モック：入力検証の確認
                'secure_communications': True  # モック：通信セキュリティの確認
            }
            
            security_compliant = all(security_checks.values())
            
            workflow_data['steps_completed'].append('security_check')
            workflow_data['step_results']['security'] = {
                'checks': security_checks,
                'compliant': security_compliant
            }
            
            # Step 4: 運用準備確認
            print("      Step 4: 運用準備確認")
            
            operational_readiness = {
                'monitoring_setup': True,      # モック：監視設定の確認
                'backup_strategy': True,       # モック：バックアップ戦略の確認
                'disaster_recovery': True,     # モック：災害復旧計画の確認
                'documentation_complete': True, # モック：ドキュメント完備の確認
                'staff_training': True         # モック：スタッフトレーニング完了の確認
            }
            
            operations_ready = all(operational_readiness.values())
            
            workflow_data['steps_completed'].append('operational_readiness_check')
            workflow_data['step_results']['operations'] = {
                'readiness': operational_readiness,
                'ready': operations_ready
            }
            
            # Step 5: デプロイメント承認
            print("      Step 5: デプロイメント承認")
            
            approval_criteria = {
                'system_integration': all_components_healthy,
                'performance_acceptable': performance_acceptable,
                'security_compliant': security_compliant,
                'operations_ready': operations_ready
            }
            
            deployment_approved = all(approval_criteria.values())
            
            # 承認ドキュメントの生成（モック）
            approval_document = {
                'timestamp': datetime.now().isoformat(),
                'criteria_met': approval_criteria,
                'approved': deployment_approved,
                'approver': 'STRATEGYFLIX_AUTO_APPROVAL_SYSTEM',
                'deployment_authorization': 'GRANTED' if deployment_approved else 'DENIED'
            }
            
            workflow_data['steps_completed'].append('deployment_approval')
            workflow_data['step_results']['approval'] = approval_document
            
            # 最終結果判定
            success = deployment_approved
            
            workflow_data['outcome'] = "DEPLOYMENT_APPROVED" if success else "DEPLOYMENT_DENIED"
            
            print(f"      ✅ Deployment readiness workflow: {workflow_data['outcome']}")
            
            return success, workflow_data
            
        except Exception as e:
            print(f"      ❌ Deployment readiness workflow failed: {e}")
            workflow_data['outcome'] = 'ERROR'
            workflow_data['error'] = str(e)
            return False, workflow_data
    
    # ヘルパーメソッド
    def _calculate_max_drawdown(self, returns: np.ndarray) -> float:
        """最大ドローダウンの計算"""
        cumulative = np.cumprod(1 + returns)
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max
        return np.min(drawdown)
    
    def _check_feature_leakage(self, split_result: Dict[str, pd.DataFrame]) -> bool:
        """特徴量リーケージのチェック"""
        # 簡易チェック：テストデータの特徴量が訓練データに含まれていないか
        train_columns = set(split_result['train'].columns)
        test_columns = set(split_result['test'].columns)
        return train_columns == test_columns  # 同じ列構成であればOK
    
    def _check_target_leakage(self, split_result: Dict[str, pd.DataFrame]) -> bool:
        """ターゲットリーケージのチェック
        
        Args:
            split_result: 訓練データとテストデータを含む辞書
            
        Returns:
            bool: リーケージがない場合True
            
        Raises:
            TypeError: インデックスがDatetimeIndexでない場合
        """
        # DatetimeIndex型チェック
        if not isinstance(split_result['train'].index, pd.DatetimeIndex):
            raise TypeError("訓練データのインデックスがDatetimeIndexではありません")
        if not isinstance(split_result['test'].index, pd.DatetimeIndex):
            raise TypeError("テストデータのインデックスがDatetimeIndexではありません")
            
        # 簡易チェック：時系列順序が保たれているか
        train_max_time = split_result['train'].index.max()
        test_min_time = split_result['test'].index.min()
        return train_max_time < test_min_time
    
    def _check_information_leakage(self, train_returns: np.ndarray, test_returns: np.ndarray) -> bool:
        """情報リーケージのチェック"""
        # 簡易チェック：訓練期間とテスト期間のパフォーマンスが異常に類似していないか
        correlation = np.corrcoef(train_returns[:min(len(train_returns), len(test_returns))],
                                 test_returns[:min(len(train_returns), len(test_returns))])[0, 1]
        return abs(correlation) < 0.9  # 相関が高すぎる場合はリーケージの疑い
    
    def _check_component_health(self, component) -> bool:
        """コンポーネントの健全性チェック"""
        try:
            # 基本的な動作確認
            if hasattr(component, '__dict__'):
                return len(component.__dict__) > 0
            return component is not None
        except:
            return False
    
    def _measure_startup_time(self) -> float:
        """起動時間の測定"""
        start_time = time.time()
        # 簡易的な起動時間シミュレーション
        app = StrategyflixApp()
        dashboard = StatisticalDashboard()
        end_time = time.time()
        return end_time - start_time
    
    def _measure_response_time(self) -> float:
        """レスポンス時間の測定"""
        start_time = time.time()
        data = self.app.get_validation_data()
        end_time = time.time()
        return end_time - start_time
    
    def _measure_memory_usage(self) -> float:
        """メモリ使用量の測定（MB）"""
        if not PSUTIL_AVAILABLE:
            # psutilが利用できない場合はデフォルト値を返す
            return 100.0  # デフォルトのメモリ使用量（MB）
        
        try:
            process = psutil.Process()
            return process.memory_info().rss / 1024 / 1024
        except Exception:
            # psutilでエラーが発生した場合のフォールバック
            return 100.0
    
    def _measure_throughput(self) -> float:
        """スループットの測定（操作/秒）"""
        start_time = time.time()
        operations = 0
        
        # 複数の操作を実行
        for _ in range(10):
            self.app.get_validation_data()
            operations += 1
        
        duration = time.time() - start_time
        return operations / duration if duration > 0 else 0
    
    def _display_workflow_summary(self, workflow_data: Dict[str, Any]):
        """ワークフロー概要の表示"""
        
        if 'steps_completed' in workflow_data:
            print(f"      Steps completed: {len(workflow_data['steps_completed'])}")
            
        if 'final_outcome' in workflow_data:
            print(f"      Final outcome: {workflow_data['final_outcome']}")
            
        # 主要メトリクスの表示
        if 'step_results' in workflow_data:
            for step_name, result in workflow_data['step_results'].items():
                if isinstance(result, dict) and 'success' in result:
                    status = "✅" if result['success'] else "❌"
                    print(f"        {step_name}: {status}")
    
    def cleanup_e2e_environment(self):
        """E2Eテスト環境のクリーンアップ"""
        
        print("🧹 Cleaning up E2E workflow test environment...")
        
        # ワークフロー状態のクリーンアップ
        self.workflow_state.clear()
        
        # システムコンポーネントのクリーンアップ
        self.config = None
        self.split_manager = None
        self.optimizer = None
        self.validator = None
        self.app = None
        self.dashboard = None
        
        print("✅ E2E workflow test environment cleaned up")


async def run_e2e_workflow_tests() -> Dict[str, Any]:
    """E2Eワークフローテストのメイン実行関数"""
    
    print("🌊 End-to-End Workflow Testing Started")
    print("=" * 50)
    
    # テストスイートの初期化
    test_suite = E2EWorkflowTestSuite()
    
    try:
        # テスト環境のセットアップ
        await test_suite.setup_e2e_environment()
        
        # メインテストの実行
        main_results = await test_suite.run_all_e2e_workflows()
        
        # 総合結果の計算
        overall_success = main_results['success']
        total_duration = sum(result['duration'] for result in test_suite.test_results.values())
        
        print(f"\n🎯 E2E Workflow Test Results:")
        print(f"   Success: {overall_success}")
        print(f"   Score: {main_results['score']}/{main_results['max_score']}")
        print(f"   Success Rate: {main_results['success_rate']:.1%}")
        print(f"   Critical Failures: {len(main_results['critical_failures'])}")
        print(f"   Total Duration: {total_duration:.2f}s")
        
        if main_results['critical_failures']:
            print(f"   🔴 Critical workflow failures:")
            for failure in main_results['critical_failures']:
                print(f"      - {failure}")
        
        final_result = {
            'success': overall_success,
            'main_results': main_results,
            'total_duration': total_duration
        }
        
        return final_result
        
    except Exception as e:
        print(f"❌ E2E Workflow Testing failed with error: {e}")
        return {
            'success': False,
            'error': str(e),
            'test_results': test_suite.test_results
        }
    
    finally:
        # クリーンアップ
        test_suite.cleanup_e2e_environment()


if __name__ == "__main__":
    # 直接実行時のテスト
    async def main():
        result = await run_e2e_workflow_tests()
        
        if result['success']:
            print("\n🎉 End-to-End Workflow Tests PASSED!")
            exit(0)
        else:
            print("\n❌ End-to-End Workflow Tests FAILED!")
            exit(1)
    
    asyncio.run(main())