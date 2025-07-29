"""
設計書準拠の統計ダッシュボード

design.mdのStatisticalDashboardインターフェースに完全準拠した実装
"""

import dash
from dash import dcc, html, Input, Output, callback
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
import logging

from ..core.models import (
    Metrics, 
    ValidationResult, 
    CertificationLevel, 
    PerformanceDecay,
    StatisticalAlert,
    AlertType,
    Severity
)
from ..analysis.walk_forward import WalkForwardResult, WalkForwardAnalyzer
from ..validation.statistical_validator import StatisticalValidator
from ..data.split_manager import DataSplitManager
from ..core.config import StatisticalConfig

# ロガーを設定
logger = logging.getLogger(__name__)

# Netflix風のカラーパレット
NETFLIX_COLORS = {
    'primary': '#E50914',        # Netflix Red
    'secondary': '#221F1F',      # Dark Gray
    'accent': '#F5F5F1',         # Light Gray
    'success': '#46D369',        # Green
    'warning': '#FDB462',        # Orange
    'danger': '#E50914',         # Red
    'info': '#564D65',           # Purple
    'dark': '#000000',           # Black
    'light': '#FFFFFF',          # White
    'muted': '#757575'           # Gray
}

# 認証レベル別カラー
CERTIFICATION_COLORS = {
    CertificationLevel.GOLD: '#FFD700',
    CertificationLevel.SILVER: '#C0C0C0',
    CertificationLevel.BRONZE: '#CD7F32',
    CertificationLevel.RED: '#E50914'
}

# 再利用可能なテーブルスタイル定数
TABLE_STYLES = {
    'container': {
        'width': '100%',
        'background': f'linear-gradient(135deg, {NETFLIX_COLORS["secondary"]} 0%, rgba(0,0,0,0.8) 100%)',
        'padding': '20px',
        'border-radius': '8px',
        'box-shadow': '0 4px 8px rgba(0,0,0,0.3)'
    },
    'header': {
        'background-color': NETFLIX_COLORS['primary'],
        'color': NETFLIX_COLORS['light'],
        'padding': '10px',
        'text-align': 'center',
        'font-weight': 'bold'
    },
    'row': {
        'padding': '8px',
        'text-align': 'center',
        'border-bottom': f'1px solid {NETFLIX_COLORS["muted"]}'
    },
    'cell_metric': {'color': NETFLIX_COLORS['accent']},
    'cell_in_sample': {'color': NETFLIX_COLORS['info']},
    'cell_out_sample': {'color': NETFLIX_COLORS['primary']},
    'cell_success': {'color': NETFLIX_COLORS['success']},
    'cell_warning': {'color': NETFLIX_COLORS['warning']},
    'cell_error': {'color': NETFLIX_COLORS['danger']}
}


class StatisticalDashboard:
    """
    設計書準拠の統計ダッシュボード
    
    design.mdのインターフェースに完全準拠
    """
    
    def __init__(
        self, 
        app_name: str = "STRATEGYFLIX", 
        external_stylesheets: Optional[List[str]] = None,
        data_service: Optional[Any] = None,
        config: Optional[StatisticalConfig] = None
    ):
        self.app_name = app_name
        self.data_service = data_service
        self.config = config or StatisticalConfig()
        
        # 実データ統合コンポーネントを初期化
        if data_service:
            self.validator = StatisticalValidator(self.config)
            self.walk_forward_analyzer = None  # 必要に応じて初期化
        else:
            logger.warning("No data service provided - using fallback sample data")
            self.validator = None
            self.walk_forward_analyzer = None
        
        # Dashアプリケーションを初期化
        if external_stylesheets is None:
            external_stylesheets = [
                'https://codepen.io/chriddyp/pen/bWLwgP.css',
                'https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;700&display=swap',
                'https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css'
            ]
        
        self.app = dash.Dash(
            __name__, 
            external_stylesheets=external_stylesheets,
            suppress_callback_exceptions=True
        )
        
        # レイアウトとコールバックを設定
        self._setup_layout()
        self._setup_callbacks()
    
    def _setup_layout(self) -> None:
        """レイアウトを設定"""
        
        self.app.layout = html.Div([
            # ヘッダー
            self._create_header(),
            
            # メインコンテンツ
            html.Div([
                # サイドバー
                html.Div([
                    self._create_sidebar()
                ], className='three columns', style=self._get_sidebar_style()),
                
                # ダッシュボードコンテンツ
                html.Div([
                    dcc.Loading(
                        id="loading",
                        children=[html.Div(id="dashboard-content")],
                        type="circle",
                        color=NETFLIX_COLORS['primary']
                    )
                ], className='nine columns', style=self._get_main_content_style())
                
            ], className='row', style={'margin': '0px'}),
            
            # データストア
            dcc.Store(id='validation-data-store'),
            dcc.Store(id='walk-forward-data-store'),
            dcc.Store(id='performance-data-store'),
            
            # インターバル（自動更新用）
            dcc.Interval(
                id='interval-component',
                interval=30*1000,  # 30秒間隔
                n_intervals=0
            )
            
        ], style=self._get_app_style())
    
    def _setup_callbacks(self) -> None:
        """コールバックを設定"""
        
        @self.app.callback(
            Output('dashboard-content', 'children'),
            [Input('nav-performance', 'n_clicks'),
             Input('nav-badges', 'n_clicks'),
             Input('nav-walkforward', 'n_clicks'),
             Input('nav-alerts', 'n_clicks'),
             Input('validation-data-store', 'data'),
             Input('interval-component', 'n_intervals')]
        )
        def update_dashboard_content(performance_clicks, badges_clicks, 
                                   wf_clicks, alerts_clicks, validation_data, n_intervals):
            """ダッシュボードコンテンツを更新"""
            
            ctx = dash.callback_context
            
            if not ctx.triggered:
                # デフォルトはパフォーマンス比較
                return self._render_default_view()
            
            trigger_id = ctx.triggered[0]['prop_id'].split('.')[0]
            
            # ナビゲーション処理を辞書マッピングで簡潔化
            navigation_handlers = {
                'nav-performance': self._render_performance_view,
                'nav-badges': self._render_badges_view,
                'nav-walkforward': self._render_walkforward_view,
                'nav-alerts': self._render_alerts_view,
                'interval-component': self._render_performance_view
            }
            
            handler = navigation_handlers.get(trigger_id, self._render_default_view)
            return handler()
    
    # ===== 設計書準拠のメソッド =====
    
    def render_performance_comparison(
        self,
        in_sample: Metrics,
        out_of_sample: Metrics
    ) -> html.Div:
        """
        設計書準拠: パフォーマンス比較を描画
        
        Args:
            in_sample: In-Sampleメトリクス
            out_of_sample: Out-of-Sampleメトリクス
            
        Returns:
            html.Div: パフォーマンス比較UI
        """
        
        return html.Div([
            html.H2("In-Sample vs Out-of-Sample Performance", 
                   style=self._get_section_title_style()),
            
            # メトリクス比較テーブル
            html.Div([
                self._create_metrics_comparison_table(in_sample, out_of_sample)
            ], className='twelve columns', style={'margin-bottom': '30px'}),
            
            # パフォーマンス比較チャート
            html.Div([
                html.Div([
                    self._create_performance_comparison_chart(in_sample, out_of_sample)
                ], className='six columns'),
                
                html.Div([
                    self._create_performance_decay_gauge(in_sample, out_of_sample)
                ], className='six columns')
            ], className='row', style={'margin-bottom': '30px'}),
            
            # 統計的有意性
            html.Div([
                html.Div([
                    self._create_significance_test_results(in_sample, out_of_sample)
                ], className='six columns'),
                
                html.Div([
                    self._create_overfitting_risk_analysis(in_sample, out_of_sample)
                ], className='six columns')
            ], className='row')
        ])
    
    def render_confidence_badges(
        self,
        validation_results: List[ValidationResult]
    ) -> html.Div:
        """
        設計書準拠: 統計的確証バッジを描画
        
        Args:
            validation_results: 検証結果リスト
            
        Returns:
            html.Div: 認証バッジUI
        """
        
        if not validation_results:
            return html.Div([
                html.H2("統計的確証バッジ", style=self._get_section_title_style()),
                html.P("検証結果が利用できません", style={'color': NETFLIX_COLORS['muted']})
            ])
        
        # 最新の検証結果を使用
        latest_result = validation_results[0]
        
        return html.Div([
            html.H2("統計的確証バッジ", style=self._get_section_title_style()),
            
            # メイン認証バッジ
            html.Div([
                self._create_main_certification_badge(latest_result)
            ], className='twelve columns', style={'margin-bottom': '30px'}),
            
            # 認証基準詳細
            html.Div([
                html.Div([
                    self._create_certification_criteria_breakdown(latest_result)
                ], className='six columns'),
                
                html.Div([
                    self._create_certification_history_timeline(validation_results)
                ], className='six columns')
            ], className='row', style={'margin-bottom': '30px'}),
            
            # 認証レベル説明
            html.Div([
                self._create_certification_level_explanations()
            ], className='row')
        ])
    
    def render_walk_forward_analysis(
        self,
        wfa_results: WalkForwardResult
    ) -> html.Div:
        """
        設計書準拠: Walk-Forward分析を描画
        
        Args:
            wfa_results: Walk-Forward分析結果
            
        Returns:
            html.Div: Walk-Forward分析UI
        """
        
        if not wfa_results:
            return html.Div([
                html.H2("Walk-Forward Analysis", style=self._get_section_title_style()),
                html.P("Walk-Forward分析結果が利用できません", style={'color': NETFLIX_COLORS['muted']})
            ])
        
        return html.Div([
            html.H2("Walk-Forward Analysis", style=self._get_section_title_style()),
            
            # サマリーメトリクス
            html.Div([
                self._create_walkforward_summary_cards(wfa_results)
            ], className='twelve columns', style={'margin-bottom': '30px'}),
            
            # 時系列パフォーマンスチャート
            html.Div([
                self._create_walkforward_timeseries_chart(wfa_results)
            ], className='twelve columns', style={'margin-bottom': '30px'}),
            
            # 安定性分析
            html.Div([
                html.Div([
                    self._create_stability_analysis(wfa_results)
                ], className='six columns'),
                
                html.Div([
                    self._create_market_environment_correlation(wfa_results)
                ], className='six columns')
            ], className='row', style={'margin-bottom': '30px'}),
            
            # 期間別詳細分析
            html.Div([
                self._create_period_detailed_analysis(wfa_results)
            ], className='row')
        ])
    
    # ===== 内部実装メソッド =====
    
    def _render_default_view(self) -> html.Div:
        """デフォルトビューを描画"""
        
        # 実データまたはフォールバックデータでパフォーマンス比較を表示
        in_sample, out_sample = self._get_real_or_fallback_metrics()
        
        return self.render_performance_comparison(in_sample, out_sample)
    
    def _render_performance_view(self) -> html.Div:
        """パフォーマンスビューを描画"""
        
        in_sample, out_sample = self._get_real_or_fallback_metrics()
        
        return self.render_performance_comparison(in_sample, out_sample)
    
    def _render_badges_view(self) -> html.Div:
        """バッジビューを描画"""
        
        validation_results = self._get_real_or_fallback_validation_results()
        return self.render_confidence_badges(validation_results)
    
    def _render_walkforward_view(self) -> html.Div:
        """Walk-Forwardビューを描画"""
        
        wfa_results = self._get_real_or_fallback_walkforward_results()
        return self.render_walk_forward_analysis(wfa_results)
    
    def _render_alerts_view(self) -> html.Div:
        """アラートビューを描画"""
        
        alerts = self._get_real_or_fallback_alerts()
        return self._create_alerts_panel(alerts)
    
    def _create_sample_metrics(self, type_name: str) -> Metrics:
        """サンプルメトリクスを作成"""
        
        if type_name == "in_sample":
            return Metrics(
                total_return=0.245,
                sharpe_ratio=1.82,
                max_drawdown=0.087,
                win_rate=0.678,
                profit_factor=2.15,
                trade_count=1247,
                statistical_significance=0.992
            )
        else:  # out_sample
            return Metrics(
                total_return=0.214,
                sharpe_ratio=1.65,
                max_drawdown=0.092,
                win_rate=0.642,
                profit_factor=1.89,
                trade_count=856,
                statistical_significance=0.956
            )
    
    def _create_sample_validation_results(self) -> List[ValidationResult]:
        """サンプル検証結果を作成"""
        
        in_sample = self._create_sample_metrics("in_sample")
        out_sample = self._create_sample_metrics("out_sample")
        
        return [
            ValidationResult(
                strategy_id="BTC_MOMENTUM_V1",
                in_sample_metrics=in_sample,
                out_of_sample_metrics=out_sample,
                performance_decay=12.5,
                p_value=0.008,
                confidence_level=0.992,
                is_statistically_significant=True,
                certification_level=CertificationLevel.GOLD
            )
        ]
    
    def _create_sample_walkforward_results(self) -> WalkForwardResult:
        """サンプルWalk-Forward結果を作成"""
        
        from ..core.models import BacktestResult, DateRange
        from datetime import datetime
        
        # サンプルの期間別結果を作成
        period_results = []
        for i in range(12):
            in_sample_result = BacktestResult(
                strategy_id=f"TEST_STRATEGY_{i}",
                returns=pd.Series(np.random.normal(0.001, 0.02, 100)),
                trades=[],  # 簡略化
                metrics=self._create_sample_metrics("in_sample"),
                execution_time=1.2,
                data_period=DateRange(
                    start=datetime(2024, i+1, 1),
                    end=datetime(2024, i+1, 28)
                )
            )
            
            out_sample_result = BacktestResult(
                strategy_id=f"TEST_STRATEGY_{i}",
                returns=pd.Series(np.random.normal(0.0008, 0.025, 30)),
                trades=[],  # 簡略化
                metrics=self._create_sample_metrics("out_sample"),
                execution_time=0.8,
                data_period=DateRange(
                    start=datetime(2024, i+1, 29),
                    end=datetime(2024, i+2, 5) if i < 11 else datetime(2024, 12, 31)
                )
            )
            
            wf_result = WalkForwardResult(
                period_id=f"period_{i+1}",
                in_sample_result=in_sample_result,
                out_of_sample_result=out_sample_result,
                optimal_parameters={"param1": 0.1 + i*0.01, "param2": 2.0 + i*0.1},
                parameter_stability=np.random.uniform(0.7, 0.95),
                performance_consistency=np.random.uniform(0.6, 0.9),
                overfitting_score=np.random.uniform(0.1, 0.4)
            )
            
            period_results.append(wf_result)
        
        # WalkForwardComprehensiveResultを作成
        try:
            return WalkForwardResult(
                period_id=f"overall",
                in_sample_result=BacktestResult(
                    strategy_id="TEST_STRATEGY",
                    returns=pd.Series(np.random.normal(0.001, 0.02, 100)),
                    trades=[],
                    metrics=self._create_sample_metrics("in_sample"),
                    execution_time=1.0,
                    data_period=DateRange(
                        start=datetime(2024, 1, 1),
                        end=datetime(2024, 12, 31)
                    )
                ),
                out_of_sample_result=BacktestResult(
                    strategy_id="TEST_STRATEGY",
                    returns=pd.Series(np.random.normal(0.0008, 0.025, 30)),
                    trades=[],
                    metrics=self._create_sample_metrics("out_sample"),
                    execution_time=0.8,
                    data_period=DateRange(
                        start=datetime(2024, 1, 1),
                        end=datetime(2024, 12, 31)
                    )
                ),
                optimal_parameters={"param1": 0.1, "param2": 2.0},
                parameter_stability=0.85,
                performance_consistency=0.75,
                overfitting_score=0.2
            )
        except (TypeError, ValueError, AttributeError) as e:
            # 特定の例外のみをキャッチし、ログを記録
            logger.warning(f"WalkForwardComprehensiveResult作成中にエラーが発生: {e}")
            logger.info("フォールバック: SimpleWFResultを使用")
            
            # フォールバック: 属性を統一した構造体
            class SimpleWFResult:
                def __init__(self):
                    self.period_results = period_results
                    self.overall_stability = 0.852
                    self.average_performance_consistency = 0.789
                    # WalkForwardComprehensiveResultと一致する属性名
                    self.stability_score = 85.2
                    self.consistency_score = 78.9
                    self.market_correlation = 0.65
                    # 追加の属性を統一
                    self.strategy_id = "TEST_STRATEGY"
                    self.parameter_drift_analysis = {"drift_score": 0.23, "stability_trend": "stable"}
                    self.market_regime_correlation = {"bull": 0.85, "bear": 0.62, "sideways": 0.71}
                    self.recommendations = ["パラメータ適応性を向上", "リスク管理強化"]
            
            return SimpleWFResult()
    
    # ===== 実データ統合メソッド =====
    
    def _get_real_or_fallback_metrics(self) -> Tuple[Metrics, Metrics]:
        """実データまたはフォールバックメトリクスを取得"""
        
        if self.data_service and self.validator:
            try:
                # 実データから最新の検証結果を取得
                latest_validation = self.data_service.get_latest_validation_result()
                if latest_validation:
                    return (
                        latest_validation.in_sample_metrics,
                        latest_validation.out_of_sample_metrics
                    )
            except Exception as e:
                logger.warning(f"Failed to get real metrics data: {e}")
        
        # フォールバック: サンプルデータ
        logger.info("Using fallback sample metrics")
        return (
            self._create_sample_metrics("in_sample"),
            self._create_sample_metrics("out_sample")
        )
    
    def _get_real_or_fallback_validation_results(self) -> List[ValidationResult]:
        """実データまたはフォールバック検証結果を取得"""
        
        if self.data_service and self.validator:
            try:
                # 実データから検証結果履歴を取得
                validation_history = self.data_service.get_validation_history(limit=10)
                if validation_history:
                    return validation_history
            except Exception as e:
                logger.warning(f"Failed to get real validation results: {e}")
        
        # フォールバック: サンプルデータ
        logger.info("Using fallback sample validation results")
        return self._create_sample_validation_results()
    
    def _get_real_or_fallback_walkforward_results(self) -> Any:
        """実データまたはフォールバックWalk-Forward結果を取得"""
        
        if self.data_service and self.walk_forward_analyzer:
            try:
                # 実データから最新のWalk-Forward分析結果を取得
                latest_wfa = self.data_service.get_latest_walkforward_analysis()
                if latest_wfa:
                    return latest_wfa
            except Exception as e:
                logger.warning(f"Failed to get real walk-forward results: {e}")
        
        # フォールバック: サンプルデータ
        logger.info("Using fallback sample walk-forward results")
        return self._create_sample_walkforward_results()
    
    def _get_real_or_fallback_alerts(self) -> List[StatisticalAlert]:
        """実データまたはフォールバックアラートを取得"""
        
        if self.data_service:
            try:
                # 実データからアクティブなアラートを取得
                active_alerts = self.data_service.get_active_alerts()
                if active_alerts:
                    return active_alerts
            except Exception as e:
                logger.warning(f"Failed to get real alerts: {e}")
        
        # フォールバック: サンプルアラート
        logger.info("Using fallback sample alerts")
        return self._create_sample_alerts()
    
    def _create_sample_alerts(self) -> List[StatisticalAlert]:
        """サンプルアラートを作成"""
        
        return [
            StatisticalAlert(
                alert_type=AlertType.PERFORMANCE_DRIFT,
                severity=Severity.MEDIUM,
                message="Performance decay detected: 15.2%",
                strategy_id="BTC_MOMENTUM_V1",
                triggered_at=datetime.now(),
                metrics={"decay_rate": 0.152, "threshold": 0.15}
            ),
            StatisticalAlert(
                alert_type=AlertType.VOLATILITY_SPIKE,
                severity=Severity.LOW,
                message="Volatility increased by 8.5%",
                strategy_id="ETH_MEAN_REVERSION",
                triggered_at=datetime.now() - timedelta(hours=2),
                metrics={"volatility_change": 0.085, "current_vol": 0.23}
            )
        ]
    
    def _create_alerts_panel(self, alerts: List[StatisticalAlert]) -> html.Div:
        """アラートパネルを作成"""
        
        if not alerts:
            return html.Div([
                html.H2("アクティブアラート", style=self._get_section_title_style()),
                html.P("現在アクティブなアラートはありません", style={
                    'color': NETFLIX_COLORS['success'],
                    'text-align': 'center',
                    'font-size': '1.2rem',
                    'margin': '50px 0'
                })
            ])
        
        alert_cards = []
        for alert in alerts:
            severity_color = {
                'HIGH': NETFLIX_COLORS['danger'],
                'MEDIUM': NETFLIX_COLORS['warning'],
                'LOW': NETFLIX_COLORS['info']
            }.get(str(alert.severity), NETFLIX_COLORS['muted'])
            
            card = html.Div([
                html.Div([
                    html.H4(f"{alert.alert_type.value}", style={
                        'color': severity_color,
                        'margin': '0 0 10px 0'
                    }),
                    html.P(alert.message, style={
                        'color': NETFLIX_COLORS['light'],
                        'margin': '0 0 10px 0'
                    }),
                    html.P(f"戦略: {alert.strategy_id}", style={
                        'color': NETFLIX_COLORS['accent'],
                        'font-size': '0.9rem',
                        'margin': '0 0 5px 0'
                    }),
                    html.P(f"発生時刻: {alert.triggered_at.strftime('%Y-%m-%d %H:%M:%S')}", style={
                        'color': NETFLIX_COLORS['muted'],
                        'font-size': '0.8rem',
                        'margin': '0'
                    })
                ])
            ], className='six columns', style={
                'background': f'linear-gradient(135deg, {NETFLIX_COLORS["secondary"]} 0%, rgba(0,0,0,0.8) 100%)',
                'padding': '20px',
                'border-radius': '8px',
                'box-shadow': '0 4px 8px rgba(0,0,0,0.3)',
                'border': f'2px solid {severity_color}',
                'margin-bottom': '20px'
            })
            alert_cards.append(card)
        
        return html.Div([
            html.H2("アクティブアラート", style=self._get_section_title_style()),
            html.Div(alert_cards, className='row')
        ])
    
    def _create_metrics_comparison_table(
        self, 
        in_sample: Metrics, 
        out_of_sample: Metrics
    ) -> html.Div:
        """メトリクス比較テーブルを作成"""
        
        comparison_data = [
            {'Metric': 'Total Return', 'In-Sample': f'{in_sample.total_return:.1%}', 'Out-of-Sample': f'{out_of_sample.total_return:.1%}'},
            {'Metric': 'Sharpe Ratio', 'In-Sample': f'{in_sample.sharpe_ratio:.2f}', 'Out-of-Sample': f'{out_of_sample.sharpe_ratio:.2f}'},
            {'Metric': 'Max Drawdown', 'In-Sample': f'{in_sample.max_drawdown:.1%}', 'Out-of-Sample': f'{out_of_sample.max_drawdown:.1%}'},
            {'Metric': 'Win Rate', 'In-Sample': f'{in_sample.win_rate:.1%}', 'Out-of-Sample': f'{out_of_sample.win_rate:.1%}'},
            {'Metric': 'Profit Factor', 'In-Sample': f'{in_sample.profit_factor:.2f}', 'Out-of-Sample': f'{out_of_sample.profit_factor:.2f}'},
            {'Metric': 'Trade Count', 'In-Sample': str(in_sample.trade_count), 'Out-of-Sample': str(out_of_sample.trade_count)}
        ]
        
        return html.Table([
            html.Thead([
                html.Tr([
                    html.Th('Metric', style=TABLE_STYLES['header']),
                    html.Th('In-Sample', style=TABLE_STYLES['header']),
                    html.Th('Out-of-Sample', style=TABLE_STYLES['header'])
                ])
            ]),
            html.Tbody([
                html.Tr([
                    html.Td(row['Metric'], style={**TABLE_STYLES['row'], **TABLE_STYLES['cell_metric']}),
                    html.Td(row['In-Sample'], style={**TABLE_STYLES['row'], **TABLE_STYLES['cell_in_sample']}),
                    html.Td(row['Out-of-Sample'], style={**TABLE_STYLES['row'], **TABLE_STYLES['cell_out_sample']})
                ]) for row in comparison_data
            ])
        ], style=TABLE_STYLES['container'])
    
    def _create_performance_comparison_chart(
        self, 
        in_sample: Metrics, 
        out_sample: Metrics
    ) -> dcc.Graph:
        """パフォーマンス比較チャートを作成"""
        
        categories = ['Total Return', 'Sharpe Ratio', 'Win Rate', 'Profit Factor']
        in_sample_values = [
            in_sample.total_return * 100,  # パーセント変換
            in_sample.sharpe_ratio,
            in_sample.win_rate * 100,
            in_sample.profit_factor
        ]
        out_sample_values = [
            out_sample.total_return * 100,
            out_sample.sharpe_ratio,
            out_sample.win_rate * 100,
            out_sample.profit_factor
        ]
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            name='In-Sample',
            x=categories,
            y=in_sample_values,
            marker_color=NETFLIX_COLORS['info'],
            opacity=0.8
        ))
        
        fig.add_trace(go.Bar(
            name='Out-of-Sample',
            x=categories,
            y=out_sample_values,
            marker_color=NETFLIX_COLORS['primary'],
            opacity=0.8
        ))
        
        fig.update_layout(
            title={
                'text': 'Performance Metrics Comparison',
                'font': {'color': NETFLIX_COLORS['light'], 'size': 16}
            },
            barmode='group',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color=NETFLIX_COLORS['light']),
            xaxis=dict(gridcolor=NETFLIX_COLORS['muted']),
            yaxis=dict(gridcolor=NETFLIX_COLORS['muted']),
            legend=dict(
                font=dict(color=NETFLIX_COLORS['light']),
                bgcolor='rgba(0,0,0,0.5)'
            )
        )
        
        return dcc.Graph(figure=fig, style={'height': '400px'})
    
    def _create_performance_decay_gauge(
        self, 
        in_sample: Metrics, 
        out_sample: Metrics
    ) -> dcc.Graph:
        """Performance Decayゲージを作成"""
        
        # Performance Decayを計算
        decay_percent = ((in_sample.total_return - out_sample.total_return) / in_sample.total_return) * 100
        
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = decay_percent,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Performance Decay (%)", 'font': {'color': NETFLIX_COLORS['light']}},
            delta = {'reference': 15, 'font': {'color': NETFLIX_COLORS['light']}},
            gauge = {
                'axis': {'range': [None, 50], 'tickcolor': NETFLIX_COLORS['light']},
                'bar': {'color': NETFLIX_COLORS['warning']},
                'steps': [
                    {'range': [0, 15], 'color': 'rgba(70, 211, 105, 0.3)'},
                    {'range': [15, 30], 'color': 'rgba(253, 180, 98, 0.3)'},
                    {'range': [30, 50], 'color': 'rgba(229, 9, 20, 0.3)'}
                ],
                'threshold': {
                    'line': {'color': NETFLIX_COLORS['primary'], 'width': 4},
                    'thickness': 0.75,
                    'value': 30
                }
            }
        ))
        
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color=NETFLIX_COLORS['light'])
        )
        
        return dcc.Graph(figure=fig, style={'height': '400px'})
    
    # 残りのUIメソッドの実装継続...
    def _create_header(self) -> html.Div:
        """ヘッダーを作成"""
        
        return html.Div([
            html.Div([
                html.H1(
                    self.app_name,
                    style={
                        'color': NETFLIX_COLORS['primary'],
                        'font-family': 'Inter, Arial, sans-serif',
                        'font-weight': '700',
                        'font-size': '2.5rem',
                        'margin': '0',
                        'letter-spacing': '2px'
                    }
                ),
                html.P(
                    "統計的厳密性を保証した暗号資産自動売買システム",
                    style={
                        'color': NETFLIX_COLORS['accent'],
                        'font-family': 'Inter, Arial, sans-serif',
                        'font-size': '1.1rem',
                        'margin': '5px 0 0 0'
                    }
                )
            ], className='ten columns'),
            
            html.Div([
                html.Div(
                    id="live-status-indicator",
                    children=[
                        html.Span("●", style={'color': NETFLIX_COLORS['success'], 'font-size': '1.5rem'}),
                        html.Span(" LIVE", style={
                            'color': NETFLIX_COLORS['success'],
                            'font-weight': 'bold',
                            'margin-left': '5px'
                        })
                    ],
                    style={'text-align': 'right', 'padding': '20px 0'}
                )
            ], className='two columns')
            
        ], className='row', style={
            'background': f'linear-gradient(135deg, {NETFLIX_COLORS["secondary"]} 0%, {NETFLIX_COLORS["dark"]} 100%)',
            'padding': '20px 30px',
            'margin': '0',
            'box-shadow': '0 4px 8px rgba(0,0,0,0.3)'
        })
    
    def _create_sidebar(self) -> html.Div:
        """サイドバーを作成"""
        
        return html.Div([
            html.H3("ナビゲーション", style={
                'color': NETFLIX_COLORS['light'],
                'font-family': 'Inter, Arial, sans-serif',
                'margin-bottom': '20px'
            }),
            
            html.Ul([
                html.Li([
                    html.A("パフォーマンス比較", href="#", id="nav-performance", 
                           className="nav-link active", n_clicks=0)
                ]),
                html.Li([
                    html.A("統計的確証バッジ", href="#", id="nav-badges", 
                           className="nav-link", n_clicks=0)
                ]),
                html.Li([
                    html.A("Walk-Forward分析", href="#", id="nav-walkforward", 
                           className="nav-link", n_clicks=0)
                ]),
                html.Li([
                    html.A("アラート", href="#", id="nav-alerts", 
                           className="nav-link", n_clicks=0)
                ])
            ], style={'list-style': 'none', 'padding': '0'})
            
        ], style=self._get_nav_style())
    
    # スタイル定義メソッド
    def _get_app_style(self) -> Dict[str, str]:
        """アプリケーション全体のスタイル"""
        return {
            'fontFamily': 'Inter, Arial, sans-serif',
            'backgroundColor': NETFLIX_COLORS['dark'],
            'color': NETFLIX_COLORS['light'],
            'margin': '0',
            'padding': '0'
        }
    
    def _get_sidebar_style(self) -> Dict[str, str]:
        """サイドバーのスタイル"""
        return {
            'background': f'linear-gradient(180deg, {NETFLIX_COLORS["secondary"]} 0%, {NETFLIX_COLORS["dark"]} 100%)',
            'padding': '20px',
            'min-height': '100vh',
            'box-shadow': '2px 0 4px rgba(0,0,0,0.3)'
        }
    
    def _get_main_content_style(self) -> Dict[str, str]:
        """メインコンテンツのスタイル"""
        return {
            'padding': '20px 30px',
            'background': NETFLIX_COLORS['dark'],
            'min-height': '100vh'
        }
    
    def _get_section_title_style(self) -> Dict[str, str]:
        """セクションタイトルのスタイル"""
        return {
            'color': NETFLIX_COLORS['light'],
            'font-family': 'Inter, Arial, sans-serif',
            'font-weight': '500',
            'font-size': '1.8rem',
            'margin-bottom': '25px',
            'border-bottom': f'2px solid {NETFLIX_COLORS["primary"]}',
            'padding-bottom': '10px'
        }
    
    def _get_nav_style(self) -> Dict[str, str]:
        """ナビゲーションのスタイル"""
        return {
            'color': NETFLIX_COLORS['light']
        }
    
    # ===== 統計的分析メソッド =====
    def _create_significance_test_results(self, in_sample: Metrics, out_sample: Metrics) -> html.Div:
        """統計的有意性テスト結果を作成"""
        
        # 統計的有意性の計算（簡略化）
        significance_level = min(in_sample.statistical_significance, out_sample.statistical_significance)
        is_significant = significance_level > 0.95
        
        # カードスタイル
        card_style = {
            'background': f'linear-gradient(135deg, {NETFLIX_COLORS["secondary"]} 0%, rgba(0,0,0,0.8) 100%)',
            'padding': '20px',
            'border-radius': '8px',
            'box-shadow': '0 4px 8px rgba(0,0,0,0.3)',
            'border': f'2px solid {NETFLIX_COLORS["success"] if is_significant else NETFLIX_COLORS["warning"]}'
        }
        
        return html.Div([
            html.H4("統計的有意性テスト", style={
                'color': NETFLIX_COLORS['light'],
                'margin-bottom': '15px'
            }),
            
            # 有意性レベル表示
            html.Div([
                html.Span("有意性レベル: ", style={'color': NETFLIX_COLORS['accent']}),
                html.Span(
                    f"{significance_level:.1%}",
                    style={
                        'color': NETFLIX_COLORS['success'] if is_significant else NETFLIX_COLORS['warning'],
                        'font-weight': 'bold',
                        'font-size': '1.2rem'
                    }
                )
            ], style={'margin-bottom': '10px'}),
            
            # 判定結果
            html.Div([
                html.Span("判定: ", style={'color': NETFLIX_COLORS['accent']}),
                html.Span(
                    "統計的に有意" if is_significant else "有意性不十分",
                    style={
                        'color': NETFLIX_COLORS['success'] if is_significant else NETFLIX_COLORS['warning'],
                        'font-weight': 'bold'
                    }
                )
            ], style={'margin-bottom': '10px'}),
            
            # 信頼区間情報
            html.Div([
                html.P(f"In-Sample信頼度: {in_sample.statistical_significance:.1%}", 
                      style={'color': NETFLIX_COLORS['info'], 'margin': '5px 0'}),
                html.P(f"Out-of-Sample信頼度: {out_sample.statistical_significance:.1%}", 
                      style={'color': NETFLIX_COLORS['primary'], 'margin': '5px 0'})
            ])
            
        ], style=card_style)
    
    def _create_overfitting_risk_analysis(self, in_sample: Metrics, out_sample: Metrics) -> html.Div:
        """オーバーフィッティングリスク分析を作成"""
        
        # オーバーフィッティングスコアの計算
        performance_ratio = out_sample.sharpe_ratio / max(in_sample.sharpe_ratio, 0.1)
        overfitting_risk = max(0, 1 - performance_ratio) * 100
        
        # リスクレベルの判定
        if overfitting_risk < 15:
            risk_level = "低"
            risk_color = NETFLIX_COLORS['success']
        elif overfitting_risk < 30:
            risk_level = "中"
            risk_color = NETFLIX_COLORS['warning']
        else:
            risk_level = "高"
            risk_color = NETFLIX_COLORS['danger']
        
        return html.Div([
            html.H4("オーバーフィッティングリスク分析", style={
                'color': NETFLIX_COLORS['light'],
                'margin-bottom': '15px'
            }),
            
            # リスクメーター
            html.Div([
                html.Div([
                    html.Span(f"{overfitting_risk:.1f}%", style={
                        'font-size': '2rem',
                        'font-weight': 'bold',
                        'color': risk_color
                    }),
                    html.Br(),
                    html.Span(f"リスクレベル: {risk_level}", style={
                        'color': risk_color,
                        'font-weight': 'bold'
                    })
                ], style={'text-align': 'center', 'margin-bottom': '15px'})
            ]),
            
            # 詳細分析
            html.Div([
                html.P([
                    html.Span("パフォーマンス比率: ", style={'color': NETFLIX_COLORS['accent']}),
                    html.Span(f"{performance_ratio:.2f}", style={'color': NETFLIX_COLORS['primary']})
                ], style={'margin': '5px 0'}),
                
                html.P([
                    html.Span("In-Sample シャープレシオ: ", style={'color': NETFLIX_COLORS['accent']}),
                    html.Span(f"{in_sample.sharpe_ratio:.2f}", style={'color': NETFLIX_COLORS['info']})
                ], style={'margin': '5px 0'}),
                
                html.P([
                    html.Span("Out-of-Sample シャープレシオ: ", style={'color': NETFLIX_COLORS['accent']}),
                    html.Span(f"{out_sample.sharpe_ratio:.2f}", style={'color': NETFLIX_COLORS['primary']})
                ], style={'margin': '5px 0'})
            ])
            
        ], style={
            'background': f'linear-gradient(135deg, {NETFLIX_COLORS["secondary"]} 0%, rgba(0,0,0,0.8) 100%)',
            'padding': '20px',
            'border-radius': '8px',
            'box-shadow': '0 4px 8px rgba(0,0,0,0.3)',
            'border': f'2px solid {risk_color}'
        })
    
    def _create_main_certification_badge(self, result: ValidationResult) -> html.Div:
        """メイン認証バッジを作成"""
        # 実データを使用して認証バッジを作成
        if not result:
            return html.Div("認証情報が利用できません")
        
        badge_color = CERTIFICATION_COLORS.get(result.certification_level, NETFLIX_COLORS['muted'])
        
        return html.Div([
            html.Div([
                html.H1(result.certification_level.value.upper(), style={
                    'color': badge_color,
                    'font-size': '4rem',
                    'margin': '0',
                    'text-align': 'center',
                    'font-weight': 'bold',
                    'text-shadow': f'0 0 10px {badge_color}'
                }),
                html.P(f"信頼度: {result.confidence_level:.1%}", style={
                    'color': NETFLIX_COLORS['light'],
                    'text-align': 'center',
                    'font-size': '1.5rem',
                    'margin': '10px 0'
                }),
                html.P(f"戦略: {result.strategy_id}", style={
                    'color': NETFLIX_COLORS['accent'],
                    'text-align': 'center',
                    'font-size': '1.2rem',
                    'margin': '10px 0'
                })
            ], style={
                'background': f'radial-gradient(circle, {badge_color}20 0%, transparent 70%)',
                'padding': '40px',
                'border-radius': '50%',
                'width': '300px',
                'height': '300px',
                'margin': '0 auto',
                'display': 'flex',
                'flex-direction': 'column',
                'justify-content': 'center',
                'border': f'3px solid {badge_color}'
            })
        ], style={'text-align': 'center', 'margin': '30px 0'})
    
    def _create_certification_criteria_breakdown(self, result: ValidationResult) -> html.Div:
        """認証基準内訳を作成"""
        # 実データを使用して認証基準内訳を作成
        if not result:
            return html.Div("認証基準情報が利用できません")
        
        criteria_data = [
            {
                'criterion': '統計的有意性',
                'value': f"{result.confidence_level:.1%}",
                'status': '✓' if result.is_statistically_significant else '✗',
                'threshold': '> 95%'
            },
            {
                'criterion': 'Performance Decay',
                'value': f"{result.performance_decay:.1f}%",
                'status': '✓' if result.performance_decay < 20 else '✗',
                'threshold': '< 20%'
            },
            {
                'criterion': 'P値',
                'value': f"{result.p_value:.4f}",
                'status': '✓' if result.p_value < 0.05 else '✗',
                'threshold': '< 0.05'
            }
        ]
        
        rows = []
        for criteria in criteria_data:
            status_color = NETFLIX_COLORS['success'] if criteria['status'] == '✓' else NETFLIX_COLORS['danger']
            
            rows.append(
                html.Tr([
                    html.Td(criteria['criterion'], style={**TABLE_STYLES['row'], **TABLE_STYLES['cell_metric']}),
                    html.Td(criteria['value'], style={**TABLE_STYLES['row'], **TABLE_STYLES['cell_out_sample']}),
                    html.Td(criteria['threshold'], style={**TABLE_STYLES['row'], **TABLE_STYLES['cell_in_sample']}),
                    html.Td(criteria['status'], style={**TABLE_STYLES['row'], 'color': status_color, 'font-weight': 'bold'})
                ])
            )
        
        return html.Div([
            html.H4("認証基準詳細", style={
                'color': NETFLIX_COLORS['light'],
                'margin-bottom': '15px'
            }),
            html.Table([
                html.Thead([
                    html.Tr([
                        html.Th('基準', style=TABLE_STYLES['header']),
                        html.Th('現在値', style=TABLE_STYLES['header']),
                        html.Th('閾値', style=TABLE_STYLES['header']),
                        html.Th('判定', style=TABLE_STYLES['header'])
                    ])
                ]),
                html.Tbody(rows)
            ], style=TABLE_STYLES['container'])
        ])
    
    def _create_certification_history_timeline(self, results: List[ValidationResult]) -> html.Div:
        """認証履歴タイムラインを作成"""
        # 実データを使用して認証履歴タイムラインを作成
        if not results or len(results) <= 1:
            return html.Div("認証履歴が不足しています")
        
        timeline_items = []
        for i, result in enumerate(results[:5]):  # 最新5件を表示
            badge_color = CERTIFICATION_COLORS.get(result.certification_level, NETFLIX_COLORS['muted'])
            
            timeline_item = html.Div([
                html.Div([
                    html.H5(f"{result.certification_level.value.upper()}", style={
                        'color': badge_color,
                        'margin': '0 0 5px 0'
                    }),
                    html.P(f"信頼度: {result.confidence_level:.1%}", style={
                        'color': NETFLIX_COLORS['light'],
                        'margin': '0 0 5px 0',
                        'font-size': '0.9rem'
                    }),
                    html.P(f"Decay: {result.performance_decay:.1f}%", style={
                        'color': NETFLIX_COLORS['accent'],
                        'margin': '0',
                        'font-size': '0.8rem'
                    })
                ], style={
                    'background': f'linear-gradient(135deg, {NETFLIX_COLORS["secondary"]} 0%, rgba(0,0,0,0.8) 100%)',
                    'padding': '15px',
                    'border-radius': '8px',
                    'border-left': f'4px solid {badge_color}',
                    'margin-bottom': '10px'
                })
            ])
            timeline_items.append(timeline_item)
        
        return html.Div([
            html.H4("認証履歴", style={
                'color': NETFLIX_COLORS['light'],
                'margin-bottom': '15px'
            }),
            html.Div(timeline_items)
        ])
    
    def _create_certification_level_explanations(self) -> html.Div:
        """認証レベル説明を作成"""
        
        certification_levels = [
            {
                'level': CertificationLevel.GOLD,
                'name': 'GOLD',
                'description': '最高レベルの統計的確証',
                'criteria': ['統計的有意性 > 99%', 'Performance Decay < 10%', 'P値 < 0.01'],
                'color': CERTIFICATION_COLORS[CertificationLevel.GOLD]
            },
            {
                'level': CertificationLevel.SILVER,
                'name': 'SILVER',
                'description': '高レベルの統計的確証',
                'criteria': ['統計的有意性 > 95%', 'Performance Decay < 20%', 'P値 < 0.05'],
                'color': CERTIFICATION_COLORS[CertificationLevel.SILVER]
            },
            {
                'level': CertificationLevel.BRONZE,
                'name': 'BRONZE',
                'description': '基本的な統計的確証',
                'criteria': ['統計的有意性 > 90%', 'Performance Decay < 30%', 'P値 < 0.1'],
                'color': CERTIFICATION_COLORS[CertificationLevel.BRONZE]
            },
            {
                'level': CertificationLevel.RED,
                'name': 'RED',
                'description': '統計的確証なし',
                'criteria': ['統計的有意性 < 90%', 'Performance Decay > 30%', 'P値 > 0.1'],
                'color': CERTIFICATION_COLORS[CertificationLevel.RED]
            }
        ]
        
        cards = []
        for level_info in certification_levels:
            card = html.Div([
                html.H4(level_info['name'], style={
                    'color': level_info['color'],
                    'margin': '0 0 10px 0',
                    'font-weight': 'bold'
                }),
                html.P(level_info['description'], style={
                    'color': NETFLIX_COLORS['light'],
                    'margin': '0 0 15px 0'
                }),
                html.Ul([
                    html.Li(criterion, style={
                        'color': NETFLIX_COLORS['accent'],
                        'margin': '5px 0',
                        'font-size': '0.9rem'
                    }) for criterion in level_info['criteria']
                ], style={'margin': '0', 'padding-left': '20px'})
            ], className='three columns', style={
                'background': f'linear-gradient(135deg, {NETFLIX_COLORS["secondary"]} 0%, rgba(0,0,0,0.8) 100%)',
                'padding': '20px',
                'border-radius': '8px',
                'box-shadow': '0 4px 8px rgba(0,0,0,0.3)',
                'border': f'2px solid {level_info["color"]}',
                'margin-bottom': '20px'
            })
            cards.append(card)
        
        return html.Div([
            html.H4("認証レベル説明", style={
                'color': NETFLIX_COLORS['light'],
                'margin-bottom': '20px'
            }),
            html.Div(cards, className='row')
        ])
    
    def _create_walkforward_summary_cards(self, wfa_results) -> html.Div:
        """Walk-Forwardサマリーカードを作成"""
        
        if not wfa_results:
            return html.Div([
                html.H4("Walk-Forwardサマリー", style={
                    'color': NETFLIX_COLORS['light'],
                    'margin-bottom': '20px'
                }),
                html.P("Walk-Forward分析データが利用できません", style={
                    'color': NETFLIX_COLORS['muted'],
                    'text-align': 'center'
                })
            ])
        
        # サマリーメトリクスを取得
        try:
            stability_score = getattr(wfa_results, 'overall_stability', 0.85) * 100
            consistency_score = getattr(wfa_results, 'average_performance_consistency', 0.78) * 100
            overfitting_score = getattr(wfa_results, 'overfitting_score', 0.2) * 100
            market_correlation = getattr(wfa_results, 'market_correlation', 0.65) * 100
        except (AttributeError, TypeError):
            stability_score = 85.0
            consistency_score = 78.0
            overfitting_score = 20.0
            market_correlation = 65.0
        
        summary_metrics = [
            {
                'title': '全体安定性',
                'value': f'{stability_score:.1f}%',
                'color': NETFLIX_COLORS['success'] if stability_score > 80 else NETFLIX_COLORS['warning'] if stability_score > 60 else NETFLIX_COLORS['danger'],
                'description': 'パラメータ安定性スコア'
            },
            {
                'title': 'パフォーマンス一貫性',
                'value': f'{consistency_score:.1f}%',
                'color': NETFLIX_COLORS['success'] if consistency_score > 80 else NETFLIX_COLORS['warning'] if consistency_score > 60 else NETFLIX_COLORS['danger'],
                'description': '期間間パフォーマンス一貫性'
            },
            {
                'title': 'オーバーフィッティング',
                'value': f'{overfitting_score:.1f}%',
                'color': NETFLIX_COLORS['success'] if overfitting_score < 20 else NETFLIX_COLORS['warning'] if overfitting_score < 40 else NETFLIX_COLORS['danger'],
                'description': 'オーバーフィッティングリスク'
            },
            {
                'title': '市場相関',
                'value': f'{market_correlation:.1f}%',
                'color': NETFLIX_COLORS['success'] if market_correlation > 70 else NETFLIX_COLORS['warning'] if market_correlation > 50 else NETFLIX_COLORS['danger'],
                'description': '市場環境との相関'
            }
        ]
        
        cards = []
        for metric in summary_metrics:
            card = html.Div([
                html.H4(metric['title'], style={
                    'color': NETFLIX_COLORS['light'],
                    'margin': '0 0 10px 0',
                    'font-size': '1.2rem'
                }),
                html.H2(metric['value'], style={
                    'color': metric['color'],
                    'margin': '0 0 10px 0',
                    'font-size': '2.5rem',
                    'font-weight': 'bold'
                }),
                html.P(metric['description'], style={
                    'color': NETFLIX_COLORS['accent'],
                    'margin': '0',
                    'font-size': '0.9rem'
                })
            ], className='three columns', style={
                'background': f'linear-gradient(135deg, {NETFLIX_COLORS["secondary"]} 0%, rgba(0,0,0,0.8) 100%)',
                'padding': '20px',
                'border-radius': '8px',
                'box-shadow': '0 4px 8px rgba(0,0,0,0.3)',
                'border': f'2px solid {metric["color"]}',
                'text-align': 'center',
                'margin-bottom': '20px'
            })
            cards.append(card)
        
        return html.Div([
            html.H4("Walk-Forwardサマリー", style={
                'color': NETFLIX_COLORS['light'],
                'margin-bottom': '20px'
            }),
            html.Div(cards, className='row')
        ])
    
    def _create_walkforward_timeseries_chart(self, wfa_results) -> dcc.Graph:
        """Walk-Forward時系列チャートを作成"""
        # 実データを使用してWalk-Forward時系列チャートを作成
        if not wfa_results or not hasattr(wfa_results, 'period_results'):
            return dcc.Graph(figure=go.Figure().add_annotation(
                text="Walk-Forward時系列データが利用できません",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            ))
        
        period_results = wfa_results.period_results
        if not period_results:
            return dcc.Graph(figure=go.Figure())
        
        # 時系列データの準備
        periods = []
        oos_returns = []
        oos_sharpe = []
        
        for result in period_results:
            try:
                periods.append(result.period_id)
                oos_returns.append(result.out_of_sample_result.metrics.total_return * 100)
                oos_sharpe.append(result.out_of_sample_result.metrics.sharpe_ratio)
            except AttributeError:
                continue
        
        if not periods:
            return dcc.Graph(figure=go.Figure())
        
        fig = go.Figure()
        
        # リターンライン
        fig.add_trace(go.Scatter(
            x=periods,
            y=oos_returns,
            mode='lines+markers',
            name='Out-of-Sample Return (%)',
            line=dict(color=NETFLIX_COLORS['primary'], width=3),
            marker=dict(size=8),
            yaxis='y'
        ))
        
        # シャープレシオライン
        fig.add_trace(go.Scatter(
            x=periods,
            y=oos_sharpe,
            mode='lines+markers',
            name='Sharpe Ratio',
            line=dict(color=NETFLIX_COLORS['success'], width=3),
            marker=dict(size=8),
            yaxis='y2'
        ))
        
        fig.update_layout(
            title={
                'text': 'Walk-Forward Performance Timeline',
                'x': 0.5,
                'font': {'color': NETFLIX_COLORS['light'], 'size': 18}
            },
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color=NETFLIX_COLORS['light']),
            xaxis=dict(
                title='期間',
                gridcolor=NETFLIX_COLORS['muted'],
                tickangle=45
            ),
            yaxis=dict(
                title='Return (%)',
                side='left',
                gridcolor=NETFLIX_COLORS['muted']
            ),
            yaxis2=dict(
                title='Sharpe Ratio',
                side='right',
                overlaying='y',
                gridcolor=NETFLIX_COLORS['muted']
            ),
            legend=dict(
                font=dict(color=NETFLIX_COLORS['light']),
                bgcolor='rgba(0,0,0,0.5)'
            )
        )
        
        return dcc.Graph(figure=fig, style={'height': '500px'})
    
    def _create_stability_analysis(self, wfa_results) -> html.Div:
        """安定性分析を作成"""
        # 実データを使用して安定性分析を作成
        if not wfa_results:
            return html.Div("安定性分析データが利用できません")
        
        try:
            stability_score = getattr(wfa_results, 'overall_stability', 0.85) * 100
            consistency_score = getattr(wfa_results, 'average_performance_consistency', 0.78) * 100
        except:
            stability_score = 85.0
            consistency_score = 78.0
        
        metrics_data = [
            {
                'metric': '全体安定性',
                'value': f'{stability_score:.1f}%',
                'status': 'excellent' if stability_score > 80 else 'good' if stability_score > 60 else 'poor'
            },
            {
                'metric': 'パフォーマンス一貫性',
                'value': f'{consistency_score:.1f}%',
                'status': 'excellent' if consistency_score > 80 else 'good' if consistency_score > 60 else 'poor'
            }
        ]
        
        cards = []
        for metric in metrics_data:
            status_color = {
                'excellent': NETFLIX_COLORS['success'],
                'good': NETFLIX_COLORS['warning'],
                'poor': NETFLIX_COLORS['danger']
            }.get(metric['status'], NETFLIX_COLORS['muted'])
            
            card = html.Div([
                html.H4(metric['metric'], style={
                    'color': NETFLIX_COLORS['light'],
                    'margin': '0 0 10px 0'
                }),
                html.H2(metric['value'], style={
                    'color': status_color,
                    'margin': '0',
                    'font-size': '2.5rem'
                })
            ], className='six columns', style={
                'background': f'linear-gradient(135deg, {NETFLIX_COLORS["secondary"]} 0%, rgba(0,0,0,0.8) 100%)',
                'padding': '20px',
                'border-radius': '8px',
                'box-shadow': '0 4px 8px rgba(0,0,0,0.3)',
                'border': f'2px solid {status_color}',
                'text-align': 'center',
                'margin-bottom': '10px'
            })
            cards.append(card)
        
        return html.Div([
            html.H4("安定性分析", style={
                'color': NETFLIX_COLORS['light'],
                'margin-bottom': '20px'
            }),
            html.Div(cards, className='row')
        ])
    
    def _create_market_environment_correlation(self, wfa_results) -> dcc.Graph:
        """市場環境相関を作成"""
        # 実データを使用して市場環境相関を作成
        if not wfa_results:
            return dcc.Graph(figure=go.Figure().add_annotation(
                text="市場環境データが利用できません",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            ))
        
        # 市場環境相関データ（実データまたはサンプル）
        try:
            correlation_data = getattr(wfa_results, 'market_regime_correlation', {
                'bull': 0.85, 'bear': 0.62, 'sideways': 0.71
            })
        except:
            correlation_data = {'bull': 0.85, 'bear': 0.62, 'sideways': 0.71}
        
        regimes = list(correlation_data.keys())
        correlations = list(correlation_data.values())
        
        fig = go.Figure(data=[
            go.Bar(
                x=regimes,
                y=correlations,
                marker_color=[NETFLIX_COLORS['success'], NETFLIX_COLORS['danger'], NETFLIX_COLORS['warning']],
                text=[f'{v:.1%}' for v in correlations],
                textposition='auto'
            )
        ])
        
        fig.update_layout(
            title={
                'text': '市場環境別相関',
                'x': 0.5,
                'font': {'color': NETFLIX_COLORS['light'], 'size': 16}
            },
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color=NETFLIX_COLORS['light']),
            xaxis=dict(gridcolor=NETFLIX_COLORS['muted']),
            yaxis=dict(
                gridcolor=NETFLIX_COLORS['muted'],
                tickformat='.0%'
            )
        )
        
        return dcc.Graph(figure=fig, style={'height': '400px'})
    
    def _create_period_detailed_analysis(self, wfa_results) -> html.Div:
        """期間別詳細分析を作成"""
        
        if not wfa_results or not hasattr(wfa_results, 'period_results'):
            return html.Div("期間別データが利用できません")
        
        period_results = wfa_results.period_results
        if not period_results:
            return html.Div("期間別結果がありません")
        
        # 期間別データの処理
        table_data = []
        for i, result in enumerate(period_results[:10]):  # 最初の10期間を表示
            try:
                oos_metrics = result.out_of_sample_result.metrics
                table_data.append({
                    'period': result.period_id,
                    'return': f"{oos_metrics.total_return:.1%}",
                    'sharpe': f"{oos_metrics.sharpe_ratio:.2f}",
                    'drawdown': f"{oos_metrics.max_drawdown:.1%}",
                    'consistency': f"{result.performance_consistency * 100:.1f}%",
                    'stability': f"{result.parameter_stability * 100:.1f}%",
                    'status': 'success'
                })
            except (AttributeError, TypeError, ValueError) as e:
                # エラーをログに記録
                logger.warning(f"期間 {i+1} のデータ処理中にエラーが発生: {e}")
                table_data.append({
                    'period': f'Period_{i+1}',
                    'return': 'N/A',
                    'sharpe': 'N/A',
                    'drawdown': 'N/A',
                    'consistency': 'N/A',
                    'stability': 'N/A',
                    'status': 'error'
                })
        
        # テーブルヘッダー
        header_style = TABLE_STYLES['header']
        
        # テーブルロウスタイル
        row_style = TABLE_STYLES['row']
        
        table_rows = []
        
        # ヘッダー行
        table_rows.append(
            html.Tr([
                html.Th('期間', style=header_style),
                html.Th('リターン', style=header_style),
                html.Th('シャープレシオ', style=header_style),
                html.Th('ドローダウン', style=header_style),
                html.Th('一貫性', style=header_style),
                html.Th('安定性', style=header_style)
            ])
        )
        
        # データ行
        for row_data in table_data:
            # エラー行の場合は特別なスタイルを適用
            cell_color = TABLE_STYLES['cell_error'] if row_data['status'] == 'error' else TABLE_STYLES['cell_success']
            
            table_rows.append(
                html.Tr([
                    html.Td(row_data['period'], style={**row_style, **TABLE_STYLES['cell_metric']}),
                    html.Td(row_data['return'], style={**row_style, **cell_color}),
                    html.Td(row_data['sharpe'], style={**row_style, **TABLE_STYLES['cell_in_sample']}),
                    html.Td(row_data['drawdown'], style={**row_style, **TABLE_STYLES['cell_warning']}),
                    html.Td(row_data['consistency'], style={**row_style, **TABLE_STYLES['cell_out_sample']}),
                    html.Td(row_data['stability'], style={**row_style, **TABLE_STYLES['cell_metric']})
                ])
            )
        
        return html.Div([
            html.H4("期間別詳細分析", style={
                'color': NETFLIX_COLORS['light'],
                'margin-bottom': '20px'
            }),
            html.Table(
                table_rows,
                style=TABLE_STYLES['container']
            )
        ])
    
    def run_server(self, debug: bool = True, port: int = 8050, host: str = '127.0.0.1') -> None:
        """ダッシュボードサーバーを起動"""
        self.app.run_server(debug=debug, port=port, host=host)