"""
Netflix風統計結果表示ダッシュボード

統計検証結果を直感的でモダンなUIで表示する
Plotly Dashベースのインタラクティブダッシュボード
"""

import dash
from dash import dcc, html, Input, Output, callback
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
import json

from ..core.models import (
    Metrics, 
    ValidationResult, 
    CertificationLevel, 
    PerformanceDecay,
    StatisticalAlert
)
from ..validation.statistical_validator import StatisticalValidator
from ..analysis.walk_forward import WalkForwardAnalyzer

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


class StatisticalDashboard:
    """
    Netflix風統計結果表示ダッシュボード
    
    統計検証結果を魅力的で理解しやすいUIで表示
    """
    
    def __init__(
        self, 
        app_name: str = "STRATEGYFLIX", 
        external_stylesheets: Optional[List[str]] = None
    ):
        self.app_name = app_name
        
        # Dashアプリケーションを初期化
        if external_stylesheets is None:
            external_stylesheets = [
                'https://codepen.io/chriddyp/pen/bWLwgP.css',
                'https://fonts.googleapis.com/css2?family=Netflix+Sans:wght@300;400;500;700&display=swap'
            ]
        
        self.app = dash.Dash(
            __name__, 
            external_stylesheets=external_stylesheets,
            suppress_callback_exceptions=True
        )
        
        # カスタムCSSをアプリケーションに適用
        self._apply_custom_css()
        
        # アプリケーションレイアウトを設定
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
    
    def _create_header(self) -> html.Div:
        """ヘッダーを作成"""
        
        return html.Div([
            html.Div([
                html.H1(
                    self.app_name,
                    style={
                        'color': NETFLIX_COLORS['primary'],
                        'font-family': 'Netflix Sans, Arial, sans-serif',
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
                        'font-family': 'Netflix Sans, Arial, sans-serif',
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
                'font-family': 'Netflix Sans, Arial, sans-serif',
                'margin-bottom': '20px'
            }),
            
            html.Ul([
                html.Li([
                    html.A("統計サマリー", href="#", id="nav-summary", 
                           className="nav-link active", n_clicks=0)
                ]),
                html.Li([
                    html.A("Performance Decay", href="#", id="nav-decay", 
                           className="nav-link", n_clicks=0)
                ]),
                html.Li([
                    html.A("認証バッジ", href="#", id="nav-badges", 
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
    
    def _setup_callbacks(self) -> None:
        """コールバックを設定"""
        
        @self.app.callback(
            Output('dashboard-content', 'children'),
            [Input('nav-summary', 'n_clicks'),
             Input('nav-decay', 'n_clicks'),
             Input('nav-badges', 'n_clicks'),
             Input('nav-walkforward', 'n_clicks'),
             Input('nav-alerts', 'n_clicks'),
             Input('validation-data-store', 'data'),
             Input('interval-component', 'n_intervals')]
        )
        def update_dashboard_content(summary_clicks, decay_clicks, badges_clicks, 
                                   wf_clicks, alerts_clicks, validation_data, n_intervals):
            """ダッシュボードコンテンツを更新"""
            
            try:
                ctx = dash.callback_context
                
                if not ctx.triggered:
                    # デフォルトは統計サマリー
                    return self._render_statistical_summary(validation_data)
                
                trigger_id = ctx.triggered[0]['prop_id'].split('.')[0]
                
                if trigger_id == 'nav-summary' or trigger_id == 'interval-component':
                    return self._render_statistical_summary(validation_data)
                elif trigger_id == 'nav-decay':
                    return self._render_performance_decay(validation_data)
                elif trigger_id == 'nav-badges':
                    return self._render_certification_badges(validation_data)
                elif trigger_id == 'nav-walkforward':
                    return self._render_walk_forward_analysis(validation_data)
                elif trigger_id == 'nav-alerts':
                    return self._render_alerts_panel(validation_data)
                else:
                    return self._render_statistical_summary(validation_data)
                    
            except Exception as e:
                # エラーログを出力
                import logging
                logger = logging.getLogger(__name__)
                logger.error(f"ダッシュボードコンテンツ更新中にエラーが発生しました: {str(e)}")
                
                # フォールバックUIを返す
                return html.Div([
                    html.H2("エラーが発生しました", style={
                        'color': NETFLIX_COLORS['danger'],
                        'text-align': 'center',
                        'margin': '50px 0'
                    }),
                    html.P(f"ダッシュボードの更新中に問題が発生しました: {str(e)}", style={
                        'color': NETFLIX_COLORS['accent'],
                        'text-align': 'center',
                        'margin': '20px 0'
                    }),
                    html.Button("再読み込み", id="reload-button", style={
                        'background-color': NETFLIX_COLORS['primary'],
                        'color': NETFLIX_COLORS['light'],
                        'border': 'none',
                        'padding': '10px 20px',
                        'border-radius': '5px',
                        'cursor': 'pointer',
                        'margin': '20px auto',
                        'display': 'block'
                    })
                ])
    
    def _render_statistical_summary(self, validation_data: Optional[Dict]) -> html.Div:
        """統計サマリーダッシュボードを描画"""
        
        return html.Div([
            html.H2("統計サマリーダッシュボード", style=self._get_section_title_style()),
            
            # KPIカード行
            html.Div([
                self._create_kpi_card("総合評価", "Gold", CERTIFICATION_COLORS[CertificationLevel.GOLD]),
                self._create_kpi_card("統計的有意性", "99.2%", NETFLIX_COLORS['success']),
                self._create_kpi_card("Performance Decay", "12.5%", NETFLIX_COLORS['warning']),
                self._create_kpi_card("信頼性スコア", "A+", NETFLIX_COLORS['info'])
            ], className='row', style={'margin-bottom': '30px'}),
            
            # In-Sample vs Out-of-Sample比較
            html.Div([
                html.Div([
                    self._create_performance_comparison_chart()
                ], className='six columns'),
                
                html.Div([
                    self._create_risk_metrics_chart()
                ], className='six columns')
            ], className='row', style={'margin-bottom': '30px'}),
            
            # 統計的有意性とオーバーフィッティング危険度
            html.Div([
                html.Div([
                    self._create_significance_gauge()
                ], className='six columns'),
                
                html.Div([
                    self._create_overfitting_risk_meter()
                ], className='six columns')
            ], className='row')
        ])
    
    def _render_performance_decay(self, validation_data: Optional[Dict]) -> html.Div:
        """Performance Decay可視化を描画"""
        
        from .dashboard_components import PerformanceDecayVisualizer
        
        return html.Div([
            html.H2("Performance Decay 分析", style=self._get_section_title_style()),
            
            # Performance Decayメーター
            html.Div([
                html.Div([
                    self._create_decay_meter()
                ], className='four columns'),
                
                html.Div([
                    self._create_decay_trend_chart()
                ], className='eight columns')
            ], className='row', style={'margin-bottom': '30px'}),
            
            # 詳細比較チャート
            html.Div([
                self._create_detailed_performance_comparison()
            ], className='row', style={'margin-bottom': '30px'}),
            
            # 包括的な分析（新しいコンポーネント）
            html.Div([
                PerformanceDecayVisualizer.create_comprehensive_decay_analysis()
            ], className='row', style={'margin-bottom': '30px'}),
            
            # 原因分析
            html.Div([
                self._create_decay_cause_analysis()
            ], className='row')
        ])
    
    def _render_certification_badges(self, validation_data: Optional[Dict]) -> html.Div:
        """統計的確証バッジシステムを描画"""
        
        return html.Div([
            html.H2("統計的確証バッジ", style=self._get_section_title_style()),
            
            # バッジ表示
            html.Div([
                self._create_certification_badge_display()
            ], className='row', style={'margin-bottom': '30px'}),
            
            # 認証基準詳細
            html.Div([
                self._create_certification_criteria_table()
            ], className='row', style={'margin-bottom': '30px'}),
            
            # 認証履歴
            html.Div([
                self._create_certification_history()
            ], className='row')
        ])
    
    def _render_walk_forward_analysis(self, validation_data: Optional[Dict]) -> html.Div:
        """Walk-Forward分析結果を描画"""
        
        return html.Div([
            html.H2("Walk-Forward 分析", style=self._get_section_title_style()),
            
            # 時系列パフォーマンス
            html.Div([
                self._create_walk_forward_performance_chart()
            ], className='row', style={'margin-bottom': '30px'}),
            
            # 安定性評価
            html.Div([
                html.Div([
                    self._create_stability_metrics()
                ], className='six columns'),
                
                html.Div([
                    self._create_market_environment_mapping()
                ], className='six columns')
            ], className='row')
        ])
    
    def _render_alerts_panel(self, validation_data: Optional[Dict]) -> html.Div:
        """アラートパネルを描画"""
        
        return html.Div([
            html.H2("統計的アラート", style=self._get_section_title_style()),
            
            # アクティブアラート
            html.Div([
                self._create_active_alerts_panel()
            ], className='row', style={'margin-bottom': '30px'}),
            
            # アラート履歴
            html.Div([
                self._create_alert_history_table()
            ], className='row')
        ])
    
    def _create_kpi_card(self, title: str, value: str, color: str) -> html.Div:
        """KPIカードを作成"""
        
        return html.Div([
            html.Div([
                html.H4(title, style={
                    'color': NETFLIX_COLORS['accent'],
                    'font-size': '0.9rem',
                    'margin': '0 0 10px 0',
                    'font-weight': '400'
                }),
                html.H2(value, style={
                    'color': color,
                    'font-size': '2rem',
                    'margin': '0',
                    'font-weight': '700'
                })
            ], style={
                'background': f'linear-gradient(135deg, {NETFLIX_COLORS["secondary"]} 0%, rgba(0,0,0,0.8) 100%)',
                'padding': '20px',
                'border-radius': '8px',
                'text-align': 'center',
                'box-shadow': '0 4px 8px rgba(0,0,0,0.3)',
                'border': f'2px solid {color}',
                'min-height': '100px',
                'display': 'flex',
                'flex-direction': 'column',
                'justify-content': 'center'
            })
        ], className='three columns')
    
    def _create_performance_comparison_chart(
        self, 
        categories: Optional[List[str]] = None,
        in_sample_data: Optional[List[float]] = None,
        out_of_sample_data: Optional[List[float]] = None
    ) -> dcc.Graph:
        """In-Sample vs Out-of-Sample パフォーマンス比較チャート"""
        
        # デフォルトデータ（パラメータが提供されない場合）
        if categories is None:
            categories = ['Total Return', 'Sharpe Ratio', 'Max Drawdown', 'Win Rate', 'Profit Factor']
        if in_sample_data is None:
            in_sample_data = [0.245, 1.82, 0.087, 0.678, 2.15]
        if out_of_sample_data is None:
            out_of_sample_data = [0.214, 1.65, 0.092, 0.642, 1.89]
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            name='In-Sample',
            x=categories,
            y=in_sample_data,
            marker_color=NETFLIX_COLORS['info'],
            opacity=0.8
        ))
        
        fig.add_trace(go.Bar(
            name='Out-of-Sample',
            x=categories,
            y=out_of_sample_data,
            marker_color=NETFLIX_COLORS['primary'],
            opacity=0.8
        ))
        
        fig.update_layout(
            title={
                'text': 'In-Sample vs Out-of-Sample Performance',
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
    
    def _create_risk_metrics_chart(self) -> dcc.Graph:
        """リスクメトリクス チャート"""
        
        # レーダーチャート用データ
        metrics = ['VaR', 'Expected Shortfall', 'Volatility', 'Beta', 'Skewness', 'Kurtosis']
        strategy_values = [0.8, 0.7, 0.6, 0.9, 0.5, 0.7]
        benchmark_values = [0.6, 0.6, 0.8, 1.0, 0.6, 0.8]
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatterpolar(
            r=strategy_values,
            theta=metrics,
            fill='toself',
            name='Strategy',
            line_color=NETFLIX_COLORS['primary'],
            fillcolor='rgba(229, 9, 20, 0.3)'
        ))
        
        fig.add_trace(go.Scatterpolar(
            r=benchmark_values,
            theta=metrics,
            fill='toself',
            name='Benchmark',
            line_color=NETFLIX_COLORS['accent'],
            fillcolor='rgba(245, 245, 241, 0.1)'
        ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1],
                    color=NETFLIX_COLORS['muted']
                ),
                angularaxis=dict(color=NETFLIX_COLORS['light'])
            ),
            title={
                'text': 'Risk Metrics Comparison',
                'font': {'color': NETFLIX_COLORS['light'], 'size': 16}
            },
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color=NETFLIX_COLORS['light']),
            legend=dict(
                font=dict(color=NETFLIX_COLORS['light']),
                bgcolor='rgba(0,0,0,0.5)'
            )
        )
        
        return dcc.Graph(figure=fig, style={'height': '400px'})
    
    def _create_significance_gauge(self) -> dcc.Graph:
        """統計的有意性ゲージ"""
        
        significance_value = 99.2
        
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = significance_value,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "統計的有意性 (%)", 'font': {'color': NETFLIX_COLORS['light']}},
            delta = {'reference': 95, 'font': {'color': NETFLIX_COLORS['light']}},
            gauge = {
                'axis': {'range': [None, 100], 'tickcolor': NETFLIX_COLORS['light']},
                'bar': {'color': NETFLIX_COLORS['success']},
                'steps': [
                    {'range': [0, 90], 'color': NETFLIX_COLORS['danger']},
                    {'range': [90, 95], 'color': NETFLIX_COLORS['warning']},
                    {'range': [95, 100], 'color': NETFLIX_COLORS['success']}
                ],
                'threshold': {
                    'line': {'color': NETFLIX_COLORS['primary'], 'width': 4},
                    'thickness': 0.75,
                    'value': 95
                }
            }
        ))
        
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color=NETFLIX_COLORS['light'])
        )
        
        return dcc.Graph(figure=fig, style={'height': '300px'})
    
    def _create_overfitting_risk_meter(self) -> dcc.Graph:
        """オーバーフィッティング危険度メーター"""
        
        risk_value = 12.5
        
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = risk_value,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "オーバーフィッティング危険度 (%)", 'font': {'color': NETFLIX_COLORS['light']}},
            gauge = {
                'axis': {'range': [None, 50], 'tickcolor': NETFLIX_COLORS['light']},
                'bar': {'color': NETFLIX_COLORS['warning']},
                'steps': [
                    {'range': [0, 15], 'color': NETFLIX_COLORS['success']},
                    {'range': [15, 30], 'color': NETFLIX_COLORS['warning']},
                    {'range': [30, 50], 'color': NETFLIX_COLORS['danger']}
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
        
        return dcc.Graph(figure=fig, style={'height': '300px'})
    
    def _create_decay_meter(self) -> dcc.Graph:
        """Performance Decayメーター"""
        
        decay_value = 12.5
        
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = decay_value,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Performance Decay (%)", 'font': {'color': NETFLIX_COLORS['light']}},
            delta = {'reference': 15, 'font': {'color': NETFLIX_COLORS['light']}},
            gauge = {
                'axis': {'range': [None, 50], 'tickcolor': NETFLIX_COLORS['light']},
                'bar': {'color': NETFLIX_COLORS['warning']},
                'steps': [
                    {'range': [0, 15], 'color': NETFLIX_COLORS['success']},
                    {'range': [15, 30], 'color': NETFLIX_COLORS['warning']},
                    {'range': [30, 50], 'color': NETFLIX_COLORS['danger']}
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
        
        return dcc.Graph(figure=fig, style={'height': '300px'})
    
    def _create_decay_trend_chart(self) -> dcc.Graph:
        """Performance Decay トレンドチャート"""
        
        # サンプルデータ
        dates = pd.date_range(start='2024-01-01', end='2024-12-31', freq='M')
        decay_values = np.random.normal(12.5, 3, len(dates))
        decay_values = np.clip(decay_values, 0, 50)
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=dates,
            y=decay_values,
            mode='lines+markers',
            name='Performance Decay',
            line=dict(color=NETFLIX_COLORS['warning'], width=3),
            marker=dict(size=6, color=NETFLIX_COLORS['warning'])
        ))
        
        # 警告線を追加
        fig.add_hline(
            y=30, 
            line_dash="dash", 
            line_color=NETFLIX_COLORS['danger'],
            annotation_text="危険レベル (30%)"
        )
        
        fig.update_layout(
            title={
                'text': 'Performance Decay Trend',
                'font': {'color': NETFLIX_COLORS['light'], 'size': 16}
            },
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
        
        return dcc.Graph(figure=fig, style={'height': '300px'})
    
    def _create_detailed_performance_comparison(self) -> dcc.Graph:
        """詳細パフォーマンス比較チャート"""
        
        # サンプルデータ
        dates = pd.date_range(start='2024-01-01', end='2024-12-31', freq='D')
        
        # In-Sample期間
        in_sample_dates = dates[:200]
        in_sample_returns = np.cumsum(np.random.normal(0.001, 0.02, len(in_sample_dates)))
        
        # Out-of-Sample期間
        out_sample_dates = dates[200:]
        out_sample_returns = np.cumsum(np.random.normal(0.0008, 0.025, len(out_sample_dates)))
        out_sample_returns += in_sample_returns[-1]  # 連続性を保つ
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=in_sample_dates,
            y=in_sample_returns,
            mode='lines',
            name='In-Sample Performance',
            line=dict(color=NETFLIX_COLORS['info'], width=2)
        ))
        
        fig.add_trace(go.Scatter(
            x=out_sample_dates,
            y=out_sample_returns,
            mode='lines',
            name='Out-of-Sample Performance',
            line=dict(color=NETFLIX_COLORS['primary'], width=2)
        ))
        
        # 分割点を示す垂直線
        fig.add_vline(
            x=dates[200], 
            line_dash="dash", 
            line_color=NETFLIX_COLORS['accent'],
            annotation_text="Out-of-Sample開始"
        )
        
        fig.update_layout(
            title={
                'text': 'Detailed Performance Comparison',
                'font': {'color': NETFLIX_COLORS['light'], 'size': 18}
            },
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
    
    def _create_decay_cause_analysis(self) -> html.Div:
        """Performance Decay原因分析"""
        
        return html.Div([
            html.H3("Performance Decay 原因分析", style={
                'color': NETFLIX_COLORS['light'],
                'margin-bottom': '20px'
            }),
            
            html.Div([
                html.Div([
                    html.H4("主要因子", style={'color': NETFLIX_COLORS['accent']}),
                    html.Ul([
                        html.Li("市場環境変化: 35%", style={'color': NETFLIX_COLORS['warning']}),
                        html.Li("ボラティリティ変動: 28%", style={'color': NETFLIX_COLORS['info']}),
                        html.Li("相関構造変化: 22%", style={'color': NETFLIX_COLORS['success']}),
                        html.Li("その他要因: 15%", style={'color': NETFLIX_COLORS['muted']})
                    ])
                ], className='six columns'),
                
                html.Div([
                    html.H4("改善提案", style={'color': NETFLIX_COLORS['accent']}),
                    html.Ul([
                        html.Li("適応的パラメータ調整", style={'color': NETFLIX_COLORS['light']}),
                        html.Li("リスク管理強化", style={'color': NETFLIX_COLORS['light']}),
                        html.Li("市場レジーム検知", style={'color': NETFLIX_COLORS['light']}),
                        html.Li("ポートフォリオ分散化", style={'color': NETFLIX_COLORS['light']})
                    ])
                ], className='six columns')
            ], className='row')
        ], style={
            'background': f'linear-gradient(135deg, {NETFLIX_COLORS["secondary"]} 0%, rgba(0,0,0,0.8) 100%)',
            'padding': '20px',
            'border-radius': '8px',
            'box-shadow': '0 4px 8px rgba(0,0,0,0.3)'
        })
    
    # スタイル定義メソッド
    def _get_app_style(self) -> Dict[str, str]:
        """アプリケーション全体のスタイル"""
        return {
            'fontFamily': 'Netflix Sans, Arial, sans-serif',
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
            'font-family': 'Netflix Sans, Arial, sans-serif',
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
    
    # 残りのUI要素作成メソッド（dashboard_componentsから呼び出し）
    def _create_certification_badge_display(self) -> html.Div:
        """認証バッジ表示を作成"""
        from .dashboard_components import DashboardComponents
        return DashboardComponents.create_certification_badge_display()
    
    def _create_certification_criteria_table(self) -> html.Div:
        """認証基準テーブルを作成"""
        from .dashboard_components import DashboardComponents
        return DashboardComponents.create_certification_criteria_table()
    
    def _create_certification_history(self) -> html.Div:
        """認証履歴を作成"""
        from .dashboard_components import DashboardComponents
        return DashboardComponents.create_certification_history()
    
    def _create_walk_forward_performance_chart(self) -> dcc.Graph:
        """Walk-Forwardパフォーマンスチャートを作成"""
        from .dashboard_components import DashboardComponents
        return DashboardComponents.create_walk_forward_performance_chart()
    
    def _create_stability_metrics(self) -> html.Div:
        """安定性メトリクスを作成"""
        from .dashboard_components import DashboardComponents
        return DashboardComponents.create_stability_metrics()
    
    def _create_market_environment_mapping(self) -> dcc.Graph:
        """市場環境マッピングを作成"""
        from .dashboard_components import DashboardComponents
        return DashboardComponents.create_market_environment_mapping()
    
    def _create_active_alerts_panel(self) -> html.Div:
        """アクティブアラートパネルを作成"""
        from .dashboard_components import DashboardComponents
        return DashboardComponents.create_active_alerts_panel()
    
    def _create_alert_history_table(self) -> html.Div:
        """アラート履歴テーブルを作成"""
        from .dashboard_components import DashboardComponents
        return DashboardComponents.create_alert_history_table()
    
    def _apply_custom_css(self) -> None:
        """カスタムCSSをアプリケーションに適用"""
        self.app.index_string = f'''
        <!DOCTYPE html>
        <html>
            <head>
                {{%metas%}}
                <title>{{%title%}}</title>
                {{%favicon%}}
                {{%css%}}
                <style>
                    {CUSTOM_CSS}
                </style>
            </head>
            <body>
                {{%app_entry%}}
                <footer>
                    {{%config%}}
                    {{%scripts%}}
                    {{%renderer%}}
                </footer>
            </body>
        </html>
        '''
    
    def run_server(self, debug: bool = True, port: int = 8050, host: str = '127.0.0.1') -> None:
        """ダッシュボードサーバーを起動"""
        self.app.run_server(debug=debug, port=port, host=host)


# CSSスタイルの追加
CUSTOM_CSS = """
.nav-link {
    display: block;
    color: #F5F5F1;
    text-decoration: none;
    padding: 10px 15px;
    margin-bottom: 5px;
    border-radius: 5px;
    transition: all 0.3s ease;
}

.nav-link:hover {
    background-color: #E50914;
    color: white;
    text-decoration: none;
}

.nav-link.active {
    background-color: #E50914;
    color: white;
    font-weight: bold;
}
"""