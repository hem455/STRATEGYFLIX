"""
Netflix風統計結果表示UIのテスト

Phase 9の完全な機能テストスイート
"""

import pytest
import dash
from dash import html, dcc
import plotly.graph_objects as go
from datetime import datetime
from unittest.mock import Mock, patch, MagicMock
import pandas as pd
import numpy as np

from src.strategyflix.ui.statistical_dashboard import (
    StatisticalDashboard, 
    NETFLIX_COLORS, 
    CERTIFICATION_COLORS
)
from src.strategyflix.ui.dashboard_components import (
    DashboardComponents, 
    PerformanceDecayVisualizer
)
from src.strategyflix.ui.app import StrategyflixApp, create_app
from src.strategyflix.core.models import CertificationLevel


class TestStatisticalDashboard:
    """統計ダッシュボードテスト"""
    
    @pytest.fixture
    def dashboard(self):
        """ダッシュボードインスタンス"""
        return StatisticalDashboard(app_name="TEST_STRATEGYFLIX")
    
    def test_dashboard_initialization(self, dashboard):
        """ダッシュボード初期化テスト"""
        
        assert dashboard.app_name == "TEST_STRATEGYFLIX"
        assert isinstance(dashboard.app, dash.Dash)
        assert dashboard.app.layout is not None
    
    def test_netflix_colors_defined(self):
        """Netflixカラーパレット定義テスト"""
        
        required_colors = ['primary', 'secondary', 'accent', 'success', 'warning', 'danger']
        
        for color in required_colors:
            assert color in NETFLIX_COLORS
            assert isinstance(NETFLIX_COLORS[color], str)
            assert NETFLIX_COLORS[color].startswith('#')
    
    def test_certification_colors_defined(self):
        """認証レベルカラー定義テスト"""
        
        for level in CertificationLevel:
            assert level in CERTIFICATION_COLORS
            assert isinstance(CERTIFICATION_COLORS[level], str)
            assert CERTIFICATION_COLORS[level].startswith('#')
    
    def test_header_creation(self, dashboard):
        """ヘッダー作成テスト"""
        
        header = dashboard._create_header()
        
        assert isinstance(header, html.Div)
        assert header.className == 'row'
    
    def test_sidebar_creation(self, dashboard):
        """サイドバー作成テスト"""
        
        sidebar = dashboard._create_sidebar()
        
        assert isinstance(sidebar, html.Div)
        # ナビゲーションリンクが含まれていることを確認
        assert any('nav-summary' in str(child) for child in sidebar.children if hasattr(child, 'children'))
    
    def test_kpi_card_creation(self, dashboard):
        """KPIカード作成テスト"""
        
        card = dashboard._create_kpi_card("Test Title", "Test Value", NETFLIX_COLORS['primary'])
        
        assert isinstance(card, html.Div)
        assert card.className == 'three columns'
    
    def test_performance_comparison_chart(self, dashboard):
        """パフォーマンス比較チャート作成テスト"""
        
        chart = dashboard._create_performance_comparison_chart()
        
        assert isinstance(chart, dcc.Graph)
        assert isinstance(chart.figure, go.Figure)
        assert len(chart.figure.data) == 2  # In-Sample, Out-of-Sample
    
    def test_risk_metrics_chart(self, dashboard):
        """リスクメトリクスチャート作成テスト"""
        
        chart = dashboard._create_risk_metrics_chart()
        
        assert isinstance(chart, dcc.Graph)
        assert isinstance(chart.figure, go.Figure)
        # レーダーチャートであることを確認
        assert chart.figure.data[0].type == 'scatterpolar'
    
    def test_significance_gauge(self, dashboard):
        """統計的有意性ゲージ作成テスト"""
        
        gauge = dashboard._create_significance_gauge()
        
        assert isinstance(gauge, dcc.Graph)
        assert isinstance(gauge.figure, go.Figure)
        assert gauge.figure.data[0].type == 'indicator'
    
    def test_overfitting_risk_meter(self, dashboard):
        """オーバーフィッティング危険度メーター作成テスト"""
        
        meter = dashboard._create_overfitting_risk_meter()
        
        assert isinstance(meter, dcc.Graph)
        assert isinstance(meter.figure, go.Figure)
        assert meter.figure.data[0].type == 'indicator'
    
    def test_decay_meter(self, dashboard):
        """Performance Decayメーター作成テスト"""
        
        meter = dashboard._create_decay_meter()
        
        assert isinstance(meter, dcc.Graph)
        assert isinstance(meter.figure, go.Figure)
        assert meter.figure.data[0].type == 'indicator'
    
    def test_decay_trend_chart(self, dashboard):
        """Performance Decayトレンドチャート作成テスト"""
        
        chart = dashboard._create_decay_trend_chart()
        
        assert isinstance(chart, dcc.Graph)
        assert isinstance(chart.figure, go.Figure)
        assert chart.figure.data[0].type == 'scatter'
    
    def test_decay_cause_analysis(self, dashboard):
        """Performance Decay原因分析作成テスト"""
        
        analysis = dashboard._create_decay_cause_analysis()
        
        assert isinstance(analysis, html.Div)
        # 主要因子と改善提案が含まれていることを確認
        assert len(analysis.children) >= 2


class TestDashboardComponents:
    """ダッシュボードコンポーネントテスト"""
    
    def test_certification_badge_display(self):
        """認証バッジ表示作成テスト"""
        
        badge_display = DashboardComponents.create_certification_badge_display()
        
        assert isinstance(badge_display, html.Div)
        
        # バッジコンポーネントの構造を確認
        badge_children = badge_display.children
        
        # メインタイトルが存在することを確認
        assert len(badge_children) >= 1  # 少なくともタイトル
        
        # タイトルが正しいことを確認
        title_element = badge_children[0]
        assert isinstance(title_element, html.H3)
        assert title_element.children == "現在の認証レベル"
        
        # バッジコンテナが存在することを確認（2番目の要素）
        if len(badge_children) >= 2:
            badge_container = badge_children[1]
            assert isinstance(badge_container, html.Div)
            assert badge_container.className == 'row'
            
            # バッジコンテナ内にバッジ要素が存在することを確認
            badge_row_children = badge_container.children
            if len(badge_row_children) >= 1:
                badge_column = badge_row_children[0]
                assert isinstance(badge_column, html.Div)
                assert 'offset-by-four' in badge_column.className
                
                # バッジ内にメダルアイコン、レベル名、説明が存在することを確認
                badge_content = badge_column.children
                assert len(badge_content) == 1  # 1つのDivコンテナ
                
                # Divコンテナ内にアイコン、タイトル、説明が存在することを確認
                badge_div = badge_content[0]
                assert isinstance(badge_div, html.Div)
                
                badge_div_children = badge_div.children
                assert len(badge_div_children) >= 3  # アイコン、タイトル、説明
                
                # メダルアイコンが存在することを確認
                icon_element = badge_div_children[0]
                assert isinstance(icon_element, html.I)
                assert 'fas fa-medal' in icon_element.className
                
                # レベル名が存在することを確認
                title_element = badge_div_children[1]
                assert isinstance(title_element, html.H2)
                assert title_element.children == "GOLD"  # デフォルトはGOLD
                
                # 説明が存在することを確認
                description_element = badge_div_children[2]
                assert isinstance(description_element, html.P)
                assert description_element.children == "統計的確証済み"
        
        # 詳細カードセクションが存在することを確認（3番目の要素）
        if len(badge_children) >= 3:
            detail_section = badge_children[2]
            assert isinstance(detail_section, html.Div)
            assert detail_section.className == 'row'
            
            # 詳細カードが4つ存在することを確認（統計的有意性、Performance Decay、サンプルサイズ、Out-of-Sample期間）
            detail_cards = detail_section.children
            assert len(detail_cards) == 4
            
            # 各詳細カードが正しい構造を持っていることを確認
            for card in detail_cards:
                assert isinstance(card, html.Div)
                assert card.className == 'three columns'
                
                # カード内にタイトル、値、ステータスが存在することを確認
                card_content = card.children
                assert len(card_content) == 1  # カードコンテナ
                
                card_container = card_content[0]
                assert isinstance(card_container, html.Div)
                
                # カードコンテナ内にタイトル、値、ステータスが存在することを確認
                container_children = card_container.children
                assert len(container_children) == 3  # タイトル、値、ステータス
                
                # タイトルが存在することを確認
                assert isinstance(container_children[0], html.H5)
                # 値が存在することを確認
                assert isinstance(container_children[1], html.H3)
                # ステータスが存在することを確認
                assert isinstance(container_children[2], html.P)
    
    def test_certification_criteria_table(self):
        """認証基準テーブル作成テスト"""
        
        table = DashboardComponents.create_certification_criteria_table()
        
        assert isinstance(table, html.Div)
        # テーブルが含まれていることを確認
        table_content = str(table)
        assert 'DataTable' in table_content or 'dash_table' in table_content
    
    def test_certification_history(self):
        """認証履歴作成テスト"""
        
        history = DashboardComponents.create_certification_history()
        
        assert isinstance(history, html.Div)
        
        # 履歴コンポーネントの構造を確認
        history_children = history.children
        
        # タイトルが存在することを確認
        assert len(history_children) >= 2  # タイトル + 履歴コンテナ
        
        # タイトルが正しいことを確認
        title_element = history_children[0]
        assert isinstance(title_element, html.H3)
        assert title_element.children == "認証履歴"
        
        # 履歴コンテナが存在することを確認
        history_container = history_children[1]
        assert isinstance(history_container, html.Div)
        
        # 履歴コンテナ内に履歴項目が存在することを確認
        container_children = history_container.children
        assert len(container_children) == 1  # 履歴リストコンテナ
        
        history_list_container = container_children[0]
        assert isinstance(history_list_container, html.Div)
        
        # 履歴リスト内に履歴項目が存在することを確認
        history_items = history_list_container.children
        assert len(history_items) >= 1  # 少なくとも1つの履歴項目
        
        # 各履歴項目が正しい構造を持っていることを確認
        for item in history_items:
            assert isinstance(item, html.Div)
            
            # 履歴項目内に履歴コンテンツが存在することを確認
            item_content = item.children
            assert len(item_content) == 1  # 履歴コンテンツコンテナ
            
            content_container = item_content[0]
            assert isinstance(content_container, html.Div)
            
            # 履歴コンテンツ内に日付、レベル、スコア、コメントが存在することを確認
            content_children = content_container.children
            assert len(content_children) >= 4  # 日付、レベル、スコア、コメント
            
            # 日付が存在することを確認
            date_element = content_children[0]
            assert isinstance(date_element, html.Strong)
            
            # レベルが存在することを確認
            level_element = content_children[2]  # 1番目は改行
            assert isinstance(level_element, html.Span)
            assert 'レベル:' in level_element.children
            
            # スコアが存在することを確認
            score_element = content_children[4]  # 3番目は改行
            assert isinstance(score_element, html.Span)
            assert 'スコア:' in score_element.children
            
            # コメントが存在することを確認
            comment_element = content_children[6]  # 5番目は改行
            assert isinstance(comment_element, html.Small)
    
    def test_walk_forward_performance_chart(self):
        """Walk-Forwardパフォーマンスチャート作成テスト"""
        
        chart = DashboardComponents.create_walk_forward_performance_chart()
        
        assert isinstance(chart, dcc.Graph)
        assert isinstance(chart.figure, go.Figure)
        # 複数のトレースがあることを確認（Returns, Sharpe Ratio）
        assert len(chart.figure.data) == 2
    
    def test_stability_metrics(self):
        """安定性メトリクス作成テスト"""
        
        metrics = DashboardComponents.create_stability_metrics()
        
        assert isinstance(metrics, html.Div)
        
        # 安定性メトリクスコンポーネントの構造を確認
        metrics_children = metrics.children
        
        # タイトルが存在することを確認
        assert len(metrics_children) >= 2  # タイトル + メトリクスコンテナ
        
        # タイトルが正しいことを確認
        title_element = metrics_children[0]
        assert isinstance(title_element, html.H3)
        assert title_element.children == "安定性評価"
        
        # メトリクスコンテナが存在することを確認
        metrics_container = metrics_children[1]
        assert isinstance(metrics_container, html.Div)
        
        # メトリクスコンテナ内にメトリクス項目が存在することを確認
        container_children = metrics_container.children
        assert len(container_children) >= 1  # 少なくとも1つのメトリクス項目
        
        # 各メトリクス項目が正しい構造を持っていることを確認
        for item in container_children:
            assert isinstance(item, html.Div)
            
            # メトリクス項目内にメトリクスコンテンツが存在することを確認
            item_content = item.children
            assert len(item_content) >= 1  # メトリクスコンテンツ
            
            # メトリクスコンテンツが適切なHTML要素であることを確認
            content_element = item_content[0]
            assert isinstance(content_element, (html.Div, html.H4, html.P, html.Span))
            
            # メトリクス項目に適切なスタイルが適用されていることを確認
            if hasattr(item, 'style') and item.style:
                # スタイルが辞書形式であることを確認
                assert isinstance(item.style, dict)
    
    def test_market_environment_mapping(self):
        """市場環境マッピング作成テスト"""
        
        mapping = DashboardComponents.create_market_environment_mapping()
        
        assert isinstance(mapping, dcc.Graph)
        assert isinstance(mapping.figure, go.Figure)
        # グループ化されたバーチャートであることを確認
        assert len(mapping.figure.data) == 3  # Bull, Bear, Sideways
    
    def test_active_alerts_panel(self):
        """アクティブアラートパネル作成テスト"""
        
        panel = DashboardComponents.create_active_alerts_panel()
        
        assert isinstance(panel, html.Div)
        
        # アラートパネルコンポーネントの構造を確認
        panel_children = panel.children
        
        # タイトルが存在することを確認
        assert len(panel_children) >= 2  # タイトル + アラートコンテナ
        
        # タイトルが正しいことを確認
        title_element = panel_children[0]
        assert isinstance(title_element, html.H3)
        assert title_element.children == "アクティブアラート"
        
        # アラートコンテナが存在することを確認
        alerts_container = panel_children[1]
        assert isinstance(alerts_container, html.Div)
        
        # アラートコンテナ内にアラート項目が存在することを確認
        container_children = alerts_container.children
        assert len(container_children) >= 1  # 少なくとも1つのアラート項目またはメッセージ
        
        # アラート項目またはメッセージが正しい構造を持っていることを確認
        for item in container_children:
            assert isinstance(item, html.Div)
            
            # アラート項目内にアラートコンテンツが存在することを確認
            item_content = item.children
            assert len(item_content) >= 1  # アラートコンテンツ
            
            # アラートコンテンツが適切なHTML要素であることを確認
            content_element = item_content[0]
            assert isinstance(content_element, (html.Div, html.P, html.Span, html.H4))
            
            # アラート項目に適切なスタイルが適用されていることを確認
            if hasattr(item, 'style') and item.style:
                # スタイルが辞書形式であることを確認
                assert isinstance(item.style, dict)
    
    def test_alert_history_table(self):
        """アラート履歴テーブル作成テスト"""
        
        table = DashboardComponents.create_alert_history_table()
        
        assert isinstance(table, html.Div)
        
        # アラート履歴テーブルコンポーネントの構造を確認
        table_children = table.children
        
        # タイトルが存在することを確認
        assert len(table_children) >= 2  # タイトル + テーブルコンテナ
        
        # タイトルが正しいことを確認
        title_element = table_children[0]
        assert isinstance(title_element, html.H3)
        assert title_element.children == "アラート履歴"
        
        # テーブルコンテナが存在することを確認
        table_container = table_children[1]
        assert isinstance(table_container, html.Div)
        
        # テーブルコンテナ内にテーブルが存在することを確認
        container_children = table_container.children
        assert len(container_children) >= 1  # テーブル要素
        
        # テーブル要素が適切なHTML要素であることを確認
        table_element = container_children[0]
        assert isinstance(table_element, (html.Table, dash_table.DataTable))
        
        # テーブルが適切な属性を持っていることを確認
        if hasattr(table_element, 'style'):
            # スタイルが辞書形式であることを確認
            assert isinstance(table_element.style, dict)


class TestPerformanceDecayVisualizer:
    """Performance Decay可視化テスト"""
    
    def test_comprehensive_decay_analysis(self):
        """包括的Performance Decay分析作成テスト"""
        
        analysis = PerformanceDecayVisualizer.create_comprehensive_decay_analysis()
        
        assert isinstance(analysis, html.Div)
        # 複数のセクションが含まれていることを確認
        assert len(analysis.children) >= 3
    
    def test_decay_speedometer(self):
        """Performance Decayスピードメーター作成テスト"""
        
        speedometer = PerformanceDecayVisualizer._create_decay_speedometer()
        
        assert isinstance(speedometer, dcc.Graph)
        assert isinstance(speedometer.figure, go.Figure)
        assert speedometer.figure.data[0].type == 'indicator'
    
    def test_decay_breakdown_chart(self):
        """Performance Decay内訳チャート作成テスト"""
        
        chart = PerformanceDecayVisualizer._create_decay_breakdown_chart()
        
        assert isinstance(chart, dcc.Graph)
        assert isinstance(chart.figure, go.Figure)
        assert chart.figure.data[0].type == 'pie'
    
    def test_rolling_decay_chart(self):
        """ローリングPerformance Decayチャート作成テスト"""
        
        chart = PerformanceDecayVisualizer._create_rolling_decay_chart()
        
        assert isinstance(chart, dcc.Graph)
        assert isinstance(chart.figure, go.Figure)
        # メインラインと移動平均線があることを確認
        assert len(chart.figure.data) == 2
    
    def test_decay_factors_table(self):
        """Performance Decay要因テーブル作成テスト"""
        
        table = PerformanceDecayVisualizer._create_decay_factors_table()
        
        assert isinstance(table, html.Div)
        # 要因項目が含まれていることを確認
        table_content = str(table)
        assert 'Market Regime Change' in table_content or '市場環境変化' in table_content
    
    def test_improvement_suggestions(self):
        """改善提案作成テスト"""
        
        suggestions = PerformanceDecayVisualizer._create_improvement_suggestions()
        
        assert isinstance(suggestions, html.Div)
        # 改善提案が含まれていることを確認
        suggestions_content = str(suggestions)
        assert ('短期的改善' in suggestions_content or 
                'ポジションサイズ調整' in suggestions_content)


class TestStrategyflixApp:
    """STRATEGYFLIXアプリケーションテスト"""
    
    @pytest.fixture
    def app(self):
        """アプリケーションインスタンス"""
        return StrategyflixApp()
    
    def test_app_initialization(self, app):
        """アプリケーション初期化テスト"""
        
        assert isinstance(app.dashboard, StatisticalDashboard)
        assert app.dashboard.app_name == "STRATEGYFLIX"
        assert isinstance(app.data_providers, dict)
    
    def test_create_app_function(self):
        """create_app関数テスト"""
        
        app = create_app()
        
        assert isinstance(app, StrategyflixApp)
        assert isinstance(app.dashboard, StatisticalDashboard)
    
    def test_add_data_provider(self, app):
        """データプロバイダー追加テスト"""
        
        mock_provider = Mock()
        app.add_data_provider("test_provider", mock_provider)
        
        assert "test_provider" in app.data_providers
        assert app.data_providers["test_provider"] == mock_provider
    
    def test_get_validation_data(self, app):
        """統計検証データ取得テスト"""
        
        data = app.get_validation_data()
        
        assert isinstance(data, dict)
        assert 'timestamp' in data
        assert 'in_sample_metrics' in data
        assert 'out_of_sample_metrics' in data
        assert 'performance_decay' in data
        assert 'statistical_significance' in data
        assert 'certification_level' in data
    
    def test_get_walk_forward_data(self, app):
        """Walk-Forward分析データ取得テスト"""
        
        data = app.get_walk_forward_data()
        
        assert isinstance(data, dict)
        assert 'timestamp' in data
        assert 'periods' in data
        assert 'stability_score' in data
        assert 'consistency_score' in data
        assert 'adaptation_score' in data
    
    def test_get_performance_data(self, app):
        """パフォーマンスデータ取得テスト"""
        
        data = app.get_performance_data()
        
        assert isinstance(data, dict)
        assert 'timestamp' in data
        assert 'current_performance' in data
        assert 'risk_metrics' in data
    
    @patch('src.strategyflix.ui.app.StatisticalDashboard')
    def test_run_with_mock(self, mock_dashboard_class, app):
        """アプリケーション実行テスト（モック使用）"""
        
        mock_dashboard = Mock()
        mock_dashboard_class.return_value = mock_dashboard
        
        # run_serverメソッドをモック
        mock_dashboard.run_server = Mock()
        
        # 新しいアプリケーションインスタンスでテスト
        test_app = StrategyflixApp()
        test_app.dashboard = mock_dashboard
        
        # 実行テスト
        test_app.run(debug=False, port=8051, host='localhost')
        
        # run_serverが呼び出されたことを確認
        mock_dashboard.run_server.assert_called_once_with(
            debug=False, port=8051, host='localhost'
        )


class TestUIIntegration:
    """UI統合テスト"""
    
    @pytest.fixture
    def dashboard(self):
        """ダッシュボードインスタンス"""
        return StatisticalDashboard(app_name="INTEGRATION_TEST")
    
    def test_dashboard_layout_structure(self, dashboard):
        """ダッシュボードレイアウト構造テスト"""
        
        layout = dashboard.app.layout
        
        assert isinstance(layout, html.Div)
        # 主要コンポーネントが含まれていることを確認
        layout_children = layout.children
        assert len(layout_children) >= 3  # ヘッダー、メインコンテンツ、データストア等
    
    def test_callback_registration(self, dashboard):
        """コールバック登録テスト"""
        
        # コールバックが登録されていることを確認
        assert len(dashboard.app.callback_map) > 0
        
        # 主要コールバックの存在確認
        callback_ids = [cb['output'] for cb in dashboard.app.callback_map.values()]
        output_ids = [cb.component_id for cb in callback_ids if hasattr(cb, 'component_id')]
        
        # dashboard-contentのコールバックが存在することを確認
        assert any('dashboard-content' in str(cb) for cb in callback_ids)
    
    def test_rendering_methods_callable(self, dashboard):
        """レンダリングメソッド呼び出し可能性テスト"""
        
        test_data = {
            'timestamp': datetime.now().isoformat(),
            'test': True
        }
        
        # 各レンダリングメソッドが呼び出し可能であることを確認
        rendering_methods = [
            dashboard._render_statistical_summary,
            dashboard._render_performance_decay,
            dashboard._render_certification_badges,
            dashboard._render_walk_forward_analysis,
            dashboard._render_alerts_panel
        ]
        
        for method in rendering_methods:
            try:
                result = method(test_data)
                assert isinstance(result, html.Div)
            except Exception as e:
                pytest.fail(f"Rendering method {method.__name__} failed: {e}")
    
    def test_chart_creation_methods(self, dashboard):
        """チャート作成メソッドテスト"""
        
        chart_methods = [
            dashboard._create_performance_comparison_chart,
            dashboard._create_risk_metrics_chart,
            dashboard._create_significance_gauge,
            dashboard._create_overfitting_risk_meter,
            dashboard._create_decay_meter,
            dashboard._create_decay_trend_chart
        ]
        
        for method in chart_methods:
            try:
                result = method()
                assert isinstance(result, dcc.Graph)
                assert isinstance(result.figure, go.Figure)
            except Exception as e:
                pytest.fail(f"Chart creation method {method.__name__} failed: {e}")
    
    def test_style_methods(self, dashboard):
        """スタイルメソッドテスト"""
        
        style_methods = [
            dashboard._get_app_style,
            dashboard._get_sidebar_style,
            dashboard._get_main_content_style,
            dashboard._get_section_title_style,
            dashboard._get_nav_style
        ]
        
        for method in style_methods:
            try:
                result = method()
                assert isinstance(result, dict)
                # CSSプロパティが含まれていることを確認
                assert len(result) > 0
            except Exception as e:
                pytest.fail(f"Style method {method.__name__} failed: {e}")


class TestUIResponsiveness:
    """UIレスポンシブ性テスト"""
    
    def test_color_consistency(self):
        """カラー一貫性テスト"""
        
        # Netflix風カラーパレットの一貫性を確認
        assert NETFLIX_COLORS['primary'] == '#E50914'  # Netflix Red
        assert NETFLIX_COLORS['secondary'] == '#221F1F'  # Dark Gray
        assert NETFLIX_COLORS['dark'] == '#000000'  # Black
        
        # 認証レベルカラーの一貫性を確認
        assert CERTIFICATION_COLORS[CertificationLevel.GOLD] == '#FFD700'
        assert CERTIFICATION_COLORS[CertificationLevel.RED] == '#E50914'
    
    def test_component_modularity(self):
        """コンポーネントモジュラリティテスト"""
        
        # DashboardComponentsの各メソッドが独立して動作することを確認
        component_methods = [
            DashboardComponents.create_certification_badge_display,
            DashboardComponents.create_certification_criteria_table,
            DashboardComponents.create_walk_forward_performance_chart,
            DashboardComponents.create_stability_metrics,
            DashboardComponents.create_market_environment_mapping
        ]
        
        for method in component_methods:
            try:
                result = method()
                assert result is not None
            except Exception as e:
                pytest.fail(f"Component method {method.__name__} failed: {e}")
    
    def test_performance_decay_modularity(self):
        """Performance Decay可視化モジュラリテスト"""
        
        # PerformanceDecayVisualizerの各メソッドが独立して動作することを確認
        visualizer_methods = [
            PerformanceDecayVisualizer.create_comprehensive_decay_analysis,
            PerformanceDecayVisualizer._create_decay_speedometer,
            PerformanceDecayVisualizer._create_decay_breakdown_chart,
            PerformanceDecayVisualizer._create_rolling_decay_chart
        ]
        
        for method in visualizer_methods:
            try:
                result = method()
                assert result is not None
            except Exception as e:
                pytest.fail(f"Performance decay method {method.__name__} failed: {e}")


if __name__ == "__main__":
    # 個別テスト実行用
    pytest.main([__file__, "-v", "--tb=short"])