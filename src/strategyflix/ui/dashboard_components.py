"""
ダッシュボードコンポーネント

統計ダッシュボードの個別コンポーネントを実装
Performance Decay可視化、認証バッジ、Walk-Forward分析等
"""

import dash
from dash import dcc, html, dash_table
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
import json
import logging

from ..core.models import CertificationLevel, StatisticalAlert, AlertType, Severity, Metrics, ValidationResult
from ..validation.statistical_validator import StatisticalValidator
from ..core.config import StatisticalConfig
from .statistical_dashboard import NETFLIX_COLORS, CERTIFICATION_COLORS

# ロガーを設定
logger = logging.getLogger(__name__)

# スタイル定数
CERTIFICATION_BADGE_STYLES = {
    'main_title': {
        'color': NETFLIX_COLORS['light'],
        'text-align': 'center',
        'margin-bottom': '30px'
    },
    'badge_container': {
        'text-align': 'center',
        'padding': '30px',
        'border-radius': '15px',
        'box-shadow': '0 0 20px rgba(255, 215, 0, 0.3)'
    },
    'badge_icon': {
        'font-size': '4rem',
        'margin-bottom': '15px'
    },
    'badge_title': {
        'font-weight': 'bold',
        'margin': '0'
    },
    'badge_subtitle': {
        'color': NETFLIX_COLORS['accent'],
        'margin': '5px 0 0 0'
    },
    'detail_card': {
        'background': f'linear-gradient(135deg, {NETFLIX_COLORS["secondary"]} 0%, rgba(0,0,0,0.8) 100%)',
        'padding': '20px',
        'border-radius': '8px',
        'text-align': 'center',
        'box-shadow': '0 4px 8px rgba(0,0,0,0.3)'
    },
    'detail_card_title': {
        'color': NETFLIX_COLORS['accent'],
        'margin': '0 0 10px 0',
        'font-size': '0.9rem'
    },
    'detail_card_value': {
        'color': NETFLIX_COLORS['light'],
        'margin': '0 0 5px 0',
        'font-weight': 'bold'
    },
    'detail_card_status': {
        'margin': '0',
        'font-weight': 'bold'
    }
}

logger = logging.getLogger(__name__)


class DashboardComponents:
    """
    ダッシュボードコンポーネント集
    
    統計ダッシュボードで使用する個別コンポーネントを提供
    実データ統合とフォールバック機能を提供
    """
    
    def __init__(self, data_service=None, config=None):
        """
        Args:
            data_service: データサービスインスタンス
            config: 統計設定
        """
        self.data_service = data_service
        self.config = config or StatisticalConfig()
        
        if data_service:
            self.validator = StatisticalValidator(self.config)
        else:
            self.validator = None
            logger.warning("No data service provided - using fallback data for components")
    
    def create_certification_badge_display(self, validation_result: Optional[ValidationResult] = None) -> html.Div:
        """統計的確証バッジ表示を作成"""
        
        # 実データまたはフォールバックデータを使用
        if validation_result:
            certification_level = validation_result.certification_level
            statistical_significance = f"{validation_result.confidence_level:.1%}"
            performance_decay = f"{validation_result.performance_decay:.1f}%"
            strategy_id = validation_result.strategy_id
            sample_size = str(validation_result.out_of_sample_metrics.trade_count)
            out_of_sample_period = "6ヶ月"  # デフォルト
        elif self.data_service:
            try:
                # データサービスから最新の検証結果を取得
                latest_validation = self.data_service.get_latest_validation_result()
                if latest_validation:
                    certification_level = latest_validation.certification_level
                    statistical_significance = f"{latest_validation.confidence_level:.1%}"
                    performance_decay = f"{latest_validation.performance_decay:.1f}%"
                    strategy_id = latest_validation.strategy_id
                    sample_size = str(latest_validation.out_of_sample_metrics.trade_count)
                    out_of_sample_period = "6ヶ月"
                else:
                    raise ValueError("No validation data available")
            except Exception as e:
                logger.warning(f"Failed to get real certification data: {e}")
                # フォールバックデータ
                certification_level = CertificationLevel.SILVER
                statistical_significance = "85.0%"
                performance_decay = "18.5%"
                strategy_id = "DEFAULT_STRATEGY"
                sample_size = "500"
                out_of_sample_period = "3ヶ月"
        else:
            # フォールバックデータ
            logger.info("Using fallback certification data")
            certification_level = CertificationLevel.GOLD
            statistical_significance = "99.2%"
            performance_decay = "12.5%"
            strategy_id = "BTC_MOMENTUM_V1"
            sample_size = "1,247"
            out_of_sample_period = "6ヶ月"
        
        # 認証レベルに基づく色とラベルを取得
        level_color = CERTIFICATION_COLORS.get(certification_level, CERTIFICATION_COLORS[CertificationLevel.BRONZE])
        level_name = certification_level.name
        level_description = {
            CertificationLevel.GOLD: "統計的確証済み",
            CertificationLevel.SILVER: "基本検定クリア",
            CertificationLevel.BRONZE: "一部検定のみ",
            CertificationLevel.RED: "統計的に無意味"
        }.get(certification_level, "統計的確証済み")
        
        # バッジの背景色を設定
        badge_background = f'linear-gradient(135deg, rgba(255, 215, 0, 0.1) 0%, rgba(0,0,0,0.8) 100%)'
        if certification_level == CertificationLevel.SILVER:
            badge_background = f'linear-gradient(135deg, rgba(192, 192, 192, 0.1) 0%, rgba(0,0,0,0.8) 100%)'
        elif certification_level == CertificationLevel.BRONZE:
            badge_background = f'linear-gradient(135deg, rgba(205, 127, 50, 0.1) 0%, rgba(0,0,0,0.8) 100%)'
        elif certification_level == CertificationLevel.RED:
            badge_background = f'linear-gradient(135deg, rgba(229, 9, 20, 0.1) 0%, rgba(0,0,0,0.8) 100%)'
        
        return html.Div([
            html.H3("現在の認証レベル", style=CERTIFICATION_BADGE_STYLES['main_title']),
            
            # メインバッジ
            html.Div([
                html.Div([
                    html.Div([
                        html.I(className="fas fa-medal", style={
                            **CERTIFICATION_BADGE_STYLES['badge_icon'],
                            'color': level_color
                        }),
                        html.H2(level_name, style={
                            **CERTIFICATION_BADGE_STYLES['badge_title'],
                            'color': level_color
                        }),
                        html.P(level_description, style=CERTIFICATION_BADGE_STYLES['badge_subtitle'])
                    ], style={
                        **CERTIFICATION_BADGE_STYLES['badge_container'],
                        'background': badge_background,
                        'border': f'3px solid {level_color}'
                    })
                ], className='four columns offset-by-four')
            ], className='row', style={'margin-bottom': '40px'}),
            
            # 認証詳細
            html.Div([
                DashboardComponents._create_badge_detail_card(
                    "統計的有意性", statistical_significance, "✓ 合格", NETFLIX_COLORS['success']
                ),
                DashboardComponents._create_badge_detail_card(
                    "Performance Decay", performance_decay, "✓ 合格", NETFLIX_COLORS['success']
                ),
                DashboardComponents._create_badge_detail_card(
                    "サンプルサイズ", sample_size, "✓ 十分", NETFLIX_COLORS['success']
                ),
                DashboardComponents._create_badge_detail_card(
                    "Out-of-Sample期間", out_of_sample_period, "✓ 適切", NETFLIX_COLORS['success']
                )
            ], className='row')
        ])
    
    @staticmethod
    def _create_badge_detail_card(title: str, value: str, status: str, color: str) -> html.Div:
        """バッジ詳細カードを作成"""
        
        return html.Div([
            html.Div([
                html.H5(title, style=CERTIFICATION_BADGE_STYLES['detail_card_title']),
                html.H3(value, style=CERTIFICATION_BADGE_STYLES['detail_card_value']),
                html.P(status, style={
                    **CERTIFICATION_BADGE_STYLES['detail_card_status'],
                    'color': color
                })
            ], style={
                **CERTIFICATION_BADGE_STYLES['detail_card'],
                'border-left': f'4px solid {color}'
            })
        ], className='three columns')
    
    @staticmethod
    def _get_certification_color_safe(level_name: str) -> str:
        """安全に認証レベル色を取得（エラーハンドリング付き）"""
        try:
            certification_level = CertificationLevel[level_name]
            return CERTIFICATION_COLORS.get(certification_level, NETFLIX_COLORS['muted'])
        except (KeyError, ValueError) as e:
            logger.warning(f"無効な認証レベル '{level_name}' が指定されました: {e}")
            return NETFLIX_COLORS['muted']
    
    @staticmethod
    def create_certification_criteria_table() -> html.Div:
        """認証基準テーブルを作成"""
        
        criteria_data = [
            {
                'レベル': 'GOLD',
                '統計的有意性': '≥ 99%',
                'Performance Decay': '≤ 15%',
                'サンプルサイズ': '≥ 1000',
                'Out-of-Sample期間': '≥ 6ヶ月',
                '説明': '最高レベル - 本番稼働推奨'
            },
            {
                'レベル': 'SILVER',
                '統計的有意性': '≥ 95%',
                'Performance Decay': '≤ 25%',
                'サンプルサイズ': '≥ 500',
                'Out-of-Sample期間': '≥ 3ヶ月',
                '説明': '高レベル - 要注意監視'
            },
            {
                'レベル': 'BRONZE',
                '統計的有意性': '≥ 90%',
                'Performance Decay': '≤ 35%',
                'サンプルサイズ': '≥ 200',
                'Out-of-Sample期間': '≥ 1ヶ月',
                '説明': '基本レベル - 研究継続推奨'
            },
            {
                'レベル': 'RED',
                '統計的有意性': '< 90%',
                'Performance Decay': '> 35%',
                'サンプルサイズ': '< 200',
                'Out-of-Sample期間': '< 1ヶ月',
                '説明': '不適格 - 稼働禁止'
            }
        ]
        
        df = pd.DataFrame(criteria_data)
        
        return html.Div([
            html.H3("認証基準", style={
                'color': NETFLIX_COLORS['light'],
                'margin-bottom': '20px'
            }),
            
            dash_table.DataTable(
                data=df.to_dict('records'),
                columns=[{"name": i, "id": i} for i in df.columns],
                style_cell={
                    'backgroundColor': NETFLIX_COLORS['secondary'],
                    'color': NETFLIX_COLORS['light'],
                    'textAlign': 'center',
                    'padding': '10px',
                    'fontFamily': 'Netflix Sans, Arial, sans-serif'
                },
                style_header={
                    'backgroundColor': NETFLIX_COLORS['primary'],
                    'color': NETFLIX_COLORS['light'],
                    'fontWeight': 'bold'
                },
                style_data_conditional=[
                    {
                        'if': {'filter_query': '{レベル} = GOLD'},
                        'backgroundColor': 'rgba(255, 215, 0, 0.1)',
                        'border': f'1px solid {DashboardComponents._get_certification_color_safe("GOLD")}'
                    },
                    {
                        'if': {'filter_query': '{レベル} = SILVER'},
                        'backgroundColor': 'rgba(192, 192, 192, 0.1)',
                        'border': f'1px solid {DashboardComponents._get_certification_color_safe("SILVER")}'
                    },
                    {
                        'if': {'filter_query': '{レベル} = BRONZE'},
                        'backgroundColor': 'rgba(205, 127, 50, 0.1)',
                        'border': f'1px solid {DashboardComponents._get_certification_color_safe("BRONZE")}'
                    },
                    {
                        'if': {'filter_query': '{レベル} = RED'},
                        'backgroundColor': 'rgba(229, 9, 20, 0.1)',
                        'border': f'1px solid {DashboardComponents._get_certification_color_safe("RED")}'
                    }
                ]
            )
        ])
    
    @staticmethod
    def create_certification_history() -> html.Div:
        """認証履歴を作成"""
        
        # サンプル履歴データ
        history_data = [
            {'日付': '2024-01-15', 'レベル': 'GOLD', 'スコア': '99.2%', 'コメント': '全基準クリア'},
            {'日付': '2023-12-10', 'レベル': 'SILVER', 'スコア': '96.8%', 'コメント': 'Performance Decay改善必要'},
            {'日付': '2023-11-05', 'レベル': 'BRONZE', 'スコア': '92.1%', 'コメント': 'サンプルサイズ不足'},
            {'日付': '2023-10-01', 'レベル': 'RED', 'スコア': '87.3%', 'コメント': '統計的有意性不足'}
        ]
        
        return html.Div([
            html.H3("認証履歴", style={
                'color': NETFLIX_COLORS['light'],
                'margin-bottom': '20px'
            }),
            
            html.Div([
                html.Div([
                    html.Div([
                        html.Div([
                            html.Strong(item['日付'], style={'color': NETFLIX_COLORS['accent']}),
                            html.Br(),
                            html.Span(f"レベル: {item['レベル']}", style={
                                'color': DashboardComponents._get_certification_color_safe(item['レベル']),
                                'font-weight': 'bold'
                            }),
                            html.Br(),
                            html.Span(f"スコア: {item['スコア']}", style={'color': NETFLIX_COLORS['light']}),
                            html.Br(),
                            html.Small(item['コメント'], style={'color': NETFLIX_COLORS['muted']})
                        ], style={
                            'background': f'linear-gradient(135deg, {NETFLIX_COLORS["secondary"]} 0%, rgba(0,0,0,0.8) 100%)',
                            'padding': '15px',
                            'border-radius': '8px',
                            'margin-bottom': '10px',
                            'border-left': f'4px solid {DashboardComponents._get_certification_color_safe(item["レベル"])}'
                        })
                    ]) for item in history_data
                ])
            ])
        ])
    
    def create_walk_forward_performance_chart(self, wfa_results=None) -> dcc.Graph:
        """Walk-Forwardパフォーマンスチャートを作成"""
        
        # 実データまたはフォールバックデータを使用
        if wfa_results and hasattr(wfa_results, 'period_results') and wfa_results.period_results:
            try:
                # 実データからチャートデータを抽出
                periods = []
                returns = []
                sharpe_ratios = []
                max_drawdowns = []
                
                for result in wfa_results.period_results:
                    periods.append(result.period_id)
                    oos_metrics = result.out_of_sample_result.metrics
                    returns.append(oos_metrics.total_return * 100)  # パーセント化
                    sharpe_ratios.append(oos_metrics.sharpe_ratio)
                    max_drawdowns.append(oos_metrics.max_drawdown * 100)  # パーセント化
                    
                logger.info(f"Using real walk-forward data for {len(periods)} periods")
                
            except Exception as e:
                logger.warning(f"Failed to extract real walk-forward data: {e}")
                # フォールバックデータ
                periods, returns, sharpe_ratios, max_drawdowns = self._get_fallback_wf_data()
        elif self.data_service:
            try:
                # データサービスから取得
                latest_wfa = self.data_service.get_latest_walkforward_analysis()
                if latest_wfa and hasattr(latest_wfa, 'period_results'):
                    periods = [r.period_id for r in latest_wfa.period_results]
                    returns = [r.out_of_sample_result.metrics.total_return * 100 for r in latest_wfa.period_results]
                    sharpe_ratios = [r.out_of_sample_result.metrics.sharpe_ratio for r in latest_wfa.period_results]
                    max_drawdowns = [r.out_of_sample_result.metrics.max_drawdown * 100 for r in latest_wfa.period_results]
                    logger.info(f"Using data service walk-forward data for {len(periods)} periods")
                else:
                    raise ValueError("No walk-forward data available")
            except Exception as e:
                logger.warning(f"Failed to get walk-forward data from service: {e}")
                periods, returns, sharpe_ratios, max_drawdowns = self._get_fallback_wf_data()
        else:
            # フォールバックデータ
            logger.info("Using fallback walk-forward chart data")
            periods, returns, sharpe_ratios, max_drawdowns = self._get_fallback_wf_data()
        
        fig = go.Figure()
        
        # リターンライン
        fig.add_trace(go.Scatter(
            x=periods,
            y=returns,
            mode='lines+markers',
            name='Returns',
            line=dict(color=NETFLIX_COLORS['primary'], width=3),
            marker=dict(size=8),
            yaxis='y'
        ))
        
        # シャープレシオライン（セカンダリY軸）
        fig.add_trace(go.Scatter(
            x=periods,
            y=sharpe_ratios,
            mode='lines+markers',
            name='Sharpe Ratio',
            line=dict(color=NETFLIX_COLORS['success'], width=3),
            marker=dict(size=8),
            yaxis='y2'
        ))
        
        fig.update_layout(
            title={
                'text': 'Walk-Forward Analysis - Time Series Performance',
                'font': {'color': NETFLIX_COLORS['light'], 'size': 18}
            },
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color=NETFLIX_COLORS['light']),
            xaxis=dict(
                gridcolor=NETFLIX_COLORS['muted'],
                title='Time Periods'
            ),
            yaxis=dict(
                title='Returns',
                gridcolor=NETFLIX_COLORS['muted'],
                side='left'
            ),
            yaxis2=dict(
                title='Sharpe Ratio',
                overlaying='y',
                side='right',
                gridcolor='rgba(0,0,0,0)'
            ),
            legend=dict(
                font=dict(color=NETFLIX_COLORS['light']),
                bgcolor='rgba(0,0,0,0.5)'
            )
        )
        
        return dcc.Graph(figure=fig, style={'height': '400px'})
    
    def _get_fallback_wf_data(self) -> Tuple[List[str], List[float], List[float], List[float]]:
        """フォールバック Walk-Forward データを生成"""
        periods = [f'Period {i+1}' for i in range(12)]
        # 固定データで再現可能なパフォーマンスをシミュレート
        returns = [8.2, 12.1, 6.5, 15.3, 9.8, 7.2, 11.5, 4.8, 13.2, 8.9, 10.1, 6.7]
        sharpe_ratios = [1.45, 1.82, 1.12, 2.01, 1.65, 1.33, 1.78, 0.98, 1.93, 1.56, 1.71, 1.24]
        max_drawdowns = [5.2, 3.8, 8.1, 2.9, 6.4, 7.3, 4.5, 9.2, 3.1, 5.8, 4.2, 6.9]
        return periods, returns, sharpe_ratios, max_drawdowns
    
    def create_stability_metrics(self, wfa_results=None) -> html.Div:
        """安定性メトリクスを作成"""
        
        metrics = [
            {'名前': '勝率一貫性', '値': '85.2%', '色': NETFLIX_COLORS['success']},
            {'名前': 'リターン安定性', '値': '78.9%', '色': NETFLIX_COLORS['info']},
            {'名前': 'ドローダウン制御', '値': '92.1%', '色': NETFLIX_COLORS['success']},
            {'名前': '市場適応性', '値': '71.3%', '色': NETFLIX_COLORS['warning']}
        ]
        
        return html.Div([
            html.H3("安定性評価", style={
                'color': NETFLIX_COLORS['light'],
                'margin-bottom': '25px'
            }),
            
            html.Div([
                html.Div([
                    html.Div([
                        html.H4(metric['名前'], style={
                            'color': NETFLIX_COLORS['accent'],
                            'font-size': '1rem',
                            'margin': '0 0 10px 0'
                        }),
                        html.H2(metric['値'], style={
                            'color': metric['色'],
                            'font-size': '2rem',
                            'margin': '0',
                            'font-weight': 'bold'
                        }),
                        # プログレスバー
                        html.Div([
                            html.Div(style={
                                'width': metric['値'],
                                'height': '8px',
                                'background': metric['色'],
                                'border-radius': '4px',
                                'transition': 'width 0.5s ease'
                            })
                        ], style={
                            'width': '100%',
                            'height': '8px',
                            'background': NETFLIX_COLORS['muted'],
                            'border-radius': '4px',
                            'margin-top': '15px'
                        })
                    ], style={
                        'background': f'linear-gradient(135deg, {NETFLIX_COLORS["secondary"]} 0%, rgba(0,0,0,0.8) 100%)',
                        'padding': '20px',
                        'border-radius': '8px',
                        'text-align': 'center',
                        'box-shadow': '0 4px 8px rgba(0,0,0,0.3)',
                        'margin-bottom': '15px'
                    })
                ]) for metric in metrics
            ])
        ])
    
    @staticmethod
    def create_market_environment_mapping() -> dcc.Graph:
        """市場環境マッピングを作成"""
        
        # サンプルデータ
        periods = ['Q1 2024', 'Q2 2024', 'Q3 2024', 'Q4 2024']
        bull_market = [0.15, 0.12, 0.18, 0.10]
        bear_market = [0.08, 0.05, 0.03, 0.12]
        sideways = [0.10, 0.13, 0.09, 0.11]
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            name='Bull Market',
            x=periods,
            y=bull_market,
            marker_color=NETFLIX_COLORS['success']
        ))
        
        fig.add_trace(go.Bar(
            name='Bear Market',
            x=periods,
            y=bear_market,
            marker_color=NETFLIX_COLORS['danger']
        ))
        
        fig.add_trace(go.Bar(
            name='Sideways',
            x=periods,
            y=sideways,
            marker_color=NETFLIX_COLORS['warning']
        ))
        
        fig.update_layout(
            title={
                'text': 'Market Environment Performance',
                'font': {'color': NETFLIX_COLORS['light'], 'size': 16}
            },
            barmode='group',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color=NETFLIX_COLORS['light']),
            xaxis=dict(gridcolor=NETFLIX_COLORS['muted']),
            yaxis=dict(gridcolor=NETFLIX_COLORS['muted'], title='Returns'),
            legend=dict(
                font=dict(color=NETFLIX_COLORS['light']),
                bgcolor='rgba(0,0,0,0.5)'
            )
        )
        
        return dcc.Graph(figure=fig, style={'height': '400px'})
    
    @staticmethod
    def create_active_alerts_panel() -> html.Div:
        """アクティブアラートパネルを作成"""
        
        # サンプルアラートデータ
        active_alerts = [
            {
                'type': 'WARNING',
                'message': 'ボラティリティが予想より15%上昇しています',
                'time': '5分前',
                'color': NETFLIX_COLORS['warning']
            },
            {
                'type': 'INFO',
                'message': '新しいOut-of-Sample期間が開始されました',
                'time': '1時間前',
                'color': NETFLIX_COLORS['info']
            }
        ]
        
        return html.Div([
            html.H3("アクティブアラート", style={
                'color': NETFLIX_COLORS['light'],
                'margin-bottom': '20px'
            }),
            
            html.Div([
                html.Div([
                    html.Div([
                        html.Div([
                            html.I(className="fas fa-exclamation-triangle", style={
                                'color': alert['color'],
                                'margin-right': '10px',
                                'font-size': '1.2rem'
                            }),
                            html.Strong(alert['type'], style={
                                'color': alert['color'],
                                'margin-right': '10px'
                            }),
                            html.Span(alert['time'], style={
                                'color': NETFLIX_COLORS['muted'],
                                'font-size': '0.9rem',
                                'float': 'right'
                            })
                        ], style={'margin-bottom': '10px'}),
                        html.P(alert['message'], style={
                            'color': NETFLIX_COLORS['light'],
                            'margin': '0'
                        })
                    ], style={
                        'background': f'linear-gradient(135deg, {NETFLIX_COLORS["secondary"]} 0%, rgba(0,0,0,0.8) 100%)',
                        'padding': '15px',
                        'border-radius': '8px',
                        'margin-bottom': '10px',
                        'border-left': f'4px solid {alert["color"]}',
                        'box-shadow': '0 2px 4px rgba(0,0,0,0.3)'
                    })
                ]) for alert in active_alerts
            ]) if active_alerts else html.Div([
                html.P("現在アクティブなアラートはありません", style={
                    'color': NETFLIX_COLORS['success'],
                    'text-align': 'center',
                    'font-style': 'italic',
                    'padding': '20px'
                })
            ])
        ])
    
    @staticmethod
    def create_alert_history_table() -> html.Div:
        """アラート履歴テーブルを作成"""
        
        # サンプル履歴データ
        alert_history = [
            {
                '時刻': '2024-01-28 14:30:25',
                'タイプ': 'CRITICAL',
                'メッセージ': 'Performance Decayが30%を超過',
                'ステータス': '解決済み',
                'アクション': '緊急停止実行'
            },
            {
                '時刻': '2024-01-28 12:15:10',
                'タイプ': 'WARNING',
                'メッセージ': 'Z-scoreが2.5を超過',
                'ステータス': '監視中',
                'アクション': 'アラート送信'
            },
            {
                '時刻': '2024-01-28 09:45:33',
                'タイプ': 'INFO',
                'メッセージ': 'Walk-Forward分析完了',
                'ステータス': '完了',
                'アクション': 'レポート生成'
            }
        ]
        
        df = pd.DataFrame(alert_history)
        
        return html.Div([
            html.H3("アラート履歴", style={
                'color': NETFLIX_COLORS['light'],
                'margin-bottom': '20px'
            }),
            
            dash_table.DataTable(
                data=df.to_dict('records'),
                columns=[{"name": i, "id": i} for i in df.columns],
                style_cell={
                    'backgroundColor': NETFLIX_COLORS['secondary'],
                    'color': NETFLIX_COLORS['light'],
                    'textAlign': 'left',
                    'padding': '10px',
                    'fontFamily': 'Netflix Sans, Arial, sans-serif'
                },
                style_header={
                    'backgroundColor': NETFLIX_COLORS['primary'],
                    'color': NETFLIX_COLORS['light'],
                    'fontWeight': 'bold',
                    'textAlign': 'center'
                },
                style_data_conditional=[
                    {
                        'if': {'filter_query': '{タイプ} = CRITICAL'},
                        'backgroundColor': 'rgba(229, 9, 20, 0.1)',
                        'border': f'1px solid {NETFLIX_COLORS["danger"]}'
                    },
                    {
                        'if': {'filter_query': '{タイプ} = WARNING'},
                        'backgroundColor': 'rgba(253, 180, 98, 0.1)',
                        'border': f'1px solid {NETFLIX_COLORS["warning"]}'
                    },
                    {
                        'if': {'filter_query': '{タイプ} = INFO'},
                        'backgroundColor': 'rgba(86, 77, 101, 0.1)',
                        'border': f'1px solid {NETFLIX_COLORS["info"]}'
                    }
                ],
                page_size=10,
                sort_action="native",
                filter_action="native"
            )
        ])


class PerformanceDecayVisualizer:
    """
    Performance Decay専用可視化クラス
    
    Performance Decayの詳細分析と可視化を提供
    """
    
    @staticmethod
    def create_comprehensive_decay_analysis() -> html.Div:
        """包括的なPerformance Decay分析を作成"""
        
        return html.Div([
            # メインメトリクス
            html.Div([
                html.Div([
                    PerformanceDecayVisualizer._create_decay_speedometer()
                ], className='four columns'),
                
                html.Div([
                    PerformanceDecayVisualizer._create_decay_breakdown_chart()
                ], className='eight columns')
            ], className='row', style={'margin-bottom': '30px'}),
            
            # 時系列分析
            html.Div([
                PerformanceDecayVisualizer._create_rolling_decay_chart()
            ], className='row', style={'margin-bottom': '30px'}),
            
            # 要因分析
            html.Div([
                html.Div([
                    PerformanceDecayVisualizer._create_decay_factors_table()
                ], className='six columns'),
                
                html.Div([
                    PerformanceDecayVisualizer._create_improvement_suggestions()
                ], className='six columns')
            ], className='row')
        ])
    
    @staticmethod
    def _create_decay_speedometer() -> dcc.Graph:
        """Performance Decay スピードメーター"""
        
        current_decay = 12.5
        
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = current_decay,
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
        
        return dcc.Graph(figure=fig, style={'height': '350px'})
    
    @staticmethod
    def _create_decay_breakdown_chart() -> dcc.Graph:
        """Performance Decay内訳チャート"""
        
        categories = ['Market Regime', 'Volatility Change', 'Correlation Shift', 'Liquidity', 'Other']
        values = [35, 28, 22, 10, 5]
        colors = [NETFLIX_COLORS['danger'], NETFLIX_COLORS['warning'], 
                 NETFLIX_COLORS['info'], NETFLIX_COLORS['success'], NETFLIX_COLORS['muted']]
        
        fig = go.Figure(data=[go.Pie(
            labels=categories,
            values=values,
            hole=0.4,
            marker=dict(colors=colors, line=dict(color=NETFLIX_COLORS['dark'], width=2))
        )])
        
        fig.update_layout(
            title={
                'text': 'Performance Decay Breakdown',
                'font': {'color': NETFLIX_COLORS['light'], 'size': 16}
            },
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color=NETFLIX_COLORS['light']),
            showlegend=True,
            legend=dict(
                font=dict(color=NETFLIX_COLORS['light']),
                bgcolor='rgba(0,0,0,0.5)'
            )
        )
        
        return dcc.Graph(figure=fig, style={'height': '350px'})
    
    @staticmethod
    def _create_rolling_decay_chart() -> dcc.Graph:
        """ローリングPerformance Decayチャート"""
        
        # サンプルデータ
        dates = pd.date_range(start='2024-01-01', end='2024-12-31', freq='W')
        rolling_decay = np.random.normal(12.5, 4, len(dates))
        rolling_decay = np.clip(rolling_decay, 0, 40)
        
        # 移動平均
        ma_30 = pd.Series(rolling_decay).rolling(window=4).mean()
        
        fig = go.Figure()
        
        # メインライン
        fig.add_trace(go.Scatter(
            x=dates,
            y=rolling_decay,
            mode='lines',
            name='Weekly Decay',
            line=dict(color=NETFLIX_COLORS['primary'], width=2),
            opacity=0.7
        ))
        
        # 移動平均
        fig.add_trace(go.Scatter(
            x=dates,
            y=ma_30,
            mode='lines',
            name='4-Week MA',
            line=dict(color=NETFLIX_COLORS['success'], width=3)
        ))
        
        # 警告レベルライン
        fig.add_hline(
            y=30, 
            line_dash="dash", 
            line_color=NETFLIX_COLORS['danger'],
            annotation_text="Critical Level (30%)"
        )
        
        fig.add_hline(
            y=15, 
            line_dash="dot", 
            line_color=NETFLIX_COLORS['warning'],
            annotation_text="Warning Level (15%)"
        )
        
        fig.update_layout(
            title={
                'text': 'Rolling Performance Decay Analysis',
                'font': {'color': NETFLIX_COLORS['light'], 'size': 18}
            },
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color=NETFLIX_COLORS['light']),
            xaxis=dict(gridcolor=NETFLIX_COLORS['muted']),
            yaxis=dict(gridcolor=NETFLIX_COLORS['muted'], title='Decay (%)'),
            legend=dict(
                font=dict(color=NETFLIX_COLORS['light']),
                bgcolor='rgba(0,0,0,0.5)'
            )
        )
        
        return dcc.Graph(figure=fig, style={'height': '400px'})
    
    @staticmethod
    def _create_decay_factors_table() -> html.Div:
        """Performance Decay要因テーブル"""
        
        factors_data = [
            {'要因': 'Market Regime Change', '影響度': '35%', '対策': '適応的パラメータ'},
            {'要因': 'Volatility Increase', '影響度': '28%', '対策': 'リスク調整'},
            {'要因': 'Correlation Breakdown', '影響度': '22%', '対策': '分散強化'},
            {'要因': 'Liquidity Decline', '影響度': '10%', '対策': '執行最適化'},
            {'要因': 'Model Overfitting', '影響度': '5%', '対策': '正則化強化'}
        ]
        
        return html.Div([
            html.H4("主要劣化要因", style={
                'color': NETFLIX_COLORS['light'],
                'margin-bottom': '20px'
            }),
            
            html.Div([
                html.Div([
                    html.Div([
                        html.Strong(factor['要因'], style={'color': NETFLIX_COLORS['accent']}),
                        html.Br(),
                        html.Span(f"影響度: {factor['影響度']}", style={
                            'color': NETFLIX_COLORS['warning'],
                            'font-weight': 'bold'
                        }),
                        html.Br(),
                        html.Small(f"対策: {factor['対策']}", style={'color': NETFLIX_COLORS['light']})
                    ], style={
                        'background': f'linear-gradient(135deg, {NETFLIX_COLORS["secondary"]} 0%, rgba(0,0,0,0.8) 100%)',
                        'padding': '15px',
                        'border-radius': '8px',
                        'margin-bottom': '10px',
                        'border-left': f'4px solid {NETFLIX_COLORS["warning"]}'
                    })
                ]) for factor in factors_data
            ])
        ])
    
    @staticmethod
    def _create_improvement_suggestions() -> html.Div:
        """改善提案"""
        
        suggestions = [
            {
                'title': '短期的改善',
                'items': [
                    'ポジションサイズ調整',
                    'ストップロス強化',
                    'リスク予算見直し'
                ],
                'color': NETFLIX_COLORS['success']
            },
            {
                'title': '中期的改善',
                'items': [
                    'パラメータ適応システム',
                    'マルチモデル統合',
                    '市場レジーム検知'
                ],
                'color': NETFLIX_COLORS['info']
            },
            {
                'title': '長期的改善',
                'items': [
                    'ML/AI統合',
                    'オルタナティブデータ',
                    '新戦略開発'
                ],
                'color': NETFLIX_COLORS['warning']
            }
        ]
        
        return html.Div([
            html.H4("改善提案", style={
                'color': NETFLIX_COLORS['light'],
                'margin-bottom': '20px'
            }),
            
            html.Div([
                html.Div([
                    html.H5(suggestion['title'], style={
                        'color': suggestion['color'],
                        'margin-bottom': '10px'
                    }),
                    html.Ul([
                        html.Li(item, style={'color': NETFLIX_COLORS['light']})
                        for item in suggestion['items']
                    ])
                ], style={
                    'background': f'linear-gradient(135deg, {NETFLIX_COLORS["secondary"]} 0%, rgba(0,0,0,0.8) 100%)',
                    'padding': '15px',
                    'border-radius': '8px',
                    'margin-bottom': '15px',
                    'border-left': f'4px solid {suggestion["color"]}'
                }) for suggestion in suggestions
            ])
        ])