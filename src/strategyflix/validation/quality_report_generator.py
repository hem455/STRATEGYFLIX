"""
品質レポート生成システム

統計的品質指標の包括的報告とコンプライアンスレポート生成機能を提供
HTML、PDF、JSON形式での出力をサポート
"""

import logging
import json
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, field
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import pandas as pd
import numpy as np
from jinja2 import Template
import base64
from io import BytesIO

# PDF生成ライブラリ
try:
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.lib import colors
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from reportlab.pdfgen import canvas
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("reportlab not available - PDF generation will be disabled")

from ..core.error_handling import with_error_handling, ErrorSeverity
from .quality_manager import (
    ComprehensiveQualityMetrics, 
    ComplianceResult, 
    QualityLevel, 
    OverfittingRisk,
    ComprehensiveQualityManager
)
from .audit_logger import AuditLogger

logger = logging.getLogger(__name__)


@dataclass
class ReportConfiguration:
    """レポート設定"""
    include_charts: bool = True
    include_detailed_metrics: bool = True
    include_recommendations: bool = True
    include_compliance_details: bool = True
    chart_style: Optional[str] = None  # Noneの場合、seabornの最新テーマを使用
    color_scheme: str = "netflix"  # netflix, professional, academic
    language: str = "ja"  # ja, en


@dataclass
class QualityReport:
    """品質レポート"""
    report_id: str
    strategy_id: str
    generated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    
    # メタデータ
    report_type: str = "comprehensive_quality"
    version: str = "1.0"
    configuration: ReportConfiguration = field(default_factory=ReportConfiguration)
    
    # コンテンツ
    executive_summary: Dict[str, Any] = field(default_factory=dict)
    quality_metrics: Dict[str, Any] = field(default_factory=dict)
    compliance_results: Dict[str, Any] = field(default_factory=dict)
    risk_assessment: Dict[str, Any] = field(default_factory=dict)
    recommendations: List[str] = field(default_factory=list)
    
    # ビジュアル要素
    charts: Dict[str, str] = field(default_factory=dict)  # Base64エンコードされた画像
    tables: Dict[str, pd.DataFrame] = field(default_factory=dict)
    
    # 出力ファイル
    html_content: Optional[str] = None
    json_content: Optional[str] = None
    pdf_content: Optional[bytes] = None  # PDFバイナリデータ


class QualityReportGenerator:
    """
    品質レポート生成システム
    
    統計的品質指標とコンプライアンス結果の包括的レポートを生成
    """
    
    def __init__(self, 
                 quality_manager: ComprehensiveQualityManager,
                 audit_logger: Optional[AuditLogger] = None,
                 output_directory: Optional[str] = None):
        """
        Args:
            quality_manager: 品質管理システム
            audit_logger: 監査ログシステム
            output_directory: 出力ディレクトリ
        """
        self.quality_manager = quality_manager
        self.audit_logger = audit_logger or AuditLogger()
        self.output_directory = Path(output_directory) if output_directory else Path("reports")
        
        # 出力ディレクトリ作成
        self.output_directory.mkdir(parents=True, exist_ok=True)
        
        # テンプレート定義
        self.html_template = self._get_html_template()
        
        # カラーパレット設定
        self.color_schemes = {
            'netflix': {
                'primary': '#E50914',
                'secondary': '#221F1F', 
                'accent': '#F5F5F1',
                'success': '#46D369',
                'warning': '#FFB900',
                'danger': '#E74856'
            },
            'professional': {
                'primary': '#2E5BBA',
                'secondary': '#8B9DC3',
                'accent': '#F8F9FA',
                'success': '#198754', 
                'warning': '#FFC107',
                'danger': '#DC3545'
            }
        }
        
        logger.info(f"QualityReportGenerator initialized, output directory: {self.output_directory}")
    
    @with_error_handling(ErrorSeverity.MEDIUM)
    def generate_comprehensive_report(self,
                                    strategy_id: str,
                                    quality_metrics: ComprehensiveQualityMetrics,
                                    compliance_result: ComplianceResult,
                                    returns_data: List[pd.Series],
                                    configuration: Optional[ReportConfiguration] = None) -> QualityReport:
        """包括的品質レポートを生成"""
        
        logger.info(f"Generating comprehensive quality report for strategy: {strategy_id}")
        
        config = configuration or ReportConfiguration()
        report_id = f"QR_{strategy_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # レポート基本構造作成
        report = QualityReport(
            report_id=report_id,
            strategy_id=strategy_id,
            configuration=config
        )
        
        # エグゼクティブサマリー生成
        report.executive_summary = self._generate_executive_summary(
            quality_metrics, compliance_result
        )
        
        # 詳細メトリクス
        if config.include_detailed_metrics:
            report.quality_metrics = self._extract_quality_metrics(quality_metrics)
            report.compliance_results = self._extract_compliance_results(compliance_result)
        
        # リスク評価
        report.risk_assessment = self._generate_risk_assessment(
            quality_metrics, compliance_result
        )
        
        # 推奨事項
        if config.include_recommendations:
            report.recommendations = self._generate_detailed_recommendations(
                quality_metrics, compliance_result
            )
        
        # チャート生成
        if config.include_charts and returns_data:
            report.charts = self._generate_charts(
                quality_metrics, compliance_result, returns_data, config
            )
        
        # テーブル生成
        report.tables = self._generate_tables(quality_metrics, compliance_result)
        
        # HTML出力生成
        report.html_content = self._generate_html_report(report)
        
        # JSON出力生成
        report.json_content = self._generate_json_report(report)
        
        # PDF出力生成
        if REPORTLAB_AVAILABLE:
            report.pdf_content = self._generate_pdf_report(report)
        
        # 監査ログ記録
        self.audit_logger.log_access_event(
            resource="quality_report",
            action="generated",
            granted=True,
            reason=f"Quality report generated: {report_id}"
        )
        
        logger.info(f"Comprehensive quality report generated: {report_id}")
        return report
    
    def _generate_executive_summary(self,
                                   quality_metrics: ComprehensiveQualityMetrics,
                                   compliance_result: ComplianceResult) -> Dict[str, Any]:
        """エグゼクティブサマリーを生成"""
        
        # 品質レベルに基づく総合判定
        overall_status = "APPROVED" if (
            quality_metrics.certification_ready and 
            compliance_result.overall_compliance
        ) else "REQUIRES_ATTENTION"
        
        # 主要指標
        key_metrics = {
            'overall_quality_score': quality_metrics.quality_score,
            'quality_level': quality_metrics.overall_quality.value,
            'compliance_score': compliance_result.compliance_score,
            'overfitting_risk': quality_metrics.overfitting_risk.value,
            'statistical_significance': quality_metrics.statistical_significance,
            'certification_ready': quality_metrics.certification_ready
        }
        
        # 重要な発見事項
        key_findings = []
        
        if quality_metrics.overfitting_score > 0.7:
            key_findings.append("High overfitting risk detected - immediate review required")
        
        if quality_metrics.statistical_significance < 0.8:
            key_findings.append("Statistical significance below recommended threshold")
        
        if not compliance_result.overall_compliance:
            key_findings.append(f"Compliance violations detected: {len(compliance_result.violations)} issues")
        
        if quality_metrics.performance_consistency < 0.7:
            key_findings.append("Performance consistency concerns across different periods")
        
        return {
            'overall_status': overall_status,
            'key_metrics': key_metrics,
            'key_findings': key_findings,
            'summary_text': self._generate_summary_text(quality_metrics, compliance_result),
            'next_actions': self._generate_next_actions(quality_metrics, compliance_result)
        }
    
    def _generate_summary_text(self,
                              quality_metrics: ComprehensiveQualityMetrics,
                              compliance_result: ComplianceResult) -> str:
        """サマリーテキストを生成"""
        
        quality_desc = {
            QualityLevel.EXCELLENT: "優秀",
            QualityLevel.GOOD: "良好", 
            QualityLevel.ACCEPTABLE: "許容範囲",
            QualityLevel.POOR: "改善要",
            QualityLevel.UNACCEPTABLE: "不適格"
        }
        
        risk_desc = {
            OverfittingRisk.LOW: "低",
            OverfittingRisk.MEDIUM: "中程度",
            OverfittingRisk.HIGH: "高",
            OverfittingRisk.CRITICAL: "危険"
        }
        
        summary = f"""
        戦略 {quality_metrics.strategy_id} の品質評価結果:
        
        総合品質スコア: {quality_metrics.quality_score:.1%} ({quality_desc[quality_metrics.overall_quality]})
        コンプライアンススコア: {compliance_result.compliance_score:.1%}
        オーバーフィッティングリスク: {risk_desc[quality_metrics.overfitting_risk]}
        統計的有意性: {quality_metrics.statistical_significance:.1%}
        
        {'本戦略は認証準備が完了しています。' if quality_metrics.certification_ready else '認証前に追加の改善が必要です。'}
        """
        
        return summary.strip()
    
    def _generate_next_actions(self,
                              quality_metrics: ComprehensiveQualityMetrics,
                              compliance_result: ComplianceResult) -> List[str]:
        """次のアクション項目を生成"""
        
        actions = []
        
        if not quality_metrics.certification_ready:
            actions.append("品質基準を満たすまで戦略を改善")
        
        if not compliance_result.overall_compliance:
            actions.append("すべてのコンプライアンス違反を解決")
        
        if quality_metrics.overfitting_risk in [OverfittingRisk.HIGH, OverfittingRisk.CRITICAL]:
            actions.append("オーバーフィッティングリスクの緊急対応")
        
        if quality_metrics.statistical_significance < 0.8:
            actions.append("統計的有意性の向上（データ期間延長または戦略改善）")
        
        if not actions:
            actions.append("定期的な品質監視の継続")
        
        return actions
    
    def _extract_quality_metrics(self, quality_metrics: ComprehensiveQualityMetrics) -> Dict[str, Any]:
        """品質メトリクスを抽出"""
        
        return {
            'statistical_significance': quality_metrics.statistical_significance,
            'p_value': quality_metrics.p_value,
            'confidence_interval': quality_metrics.confidence_interval,
            'performance_consistency': quality_metrics.performance_consistency,
            'return_stability': quality_metrics.return_stability,
            'drawdown_consistency': quality_metrics.drawdown_consistency,
            'overfitting_score': quality_metrics.overfitting_score,
            'performance_decay': quality_metrics.performance_decay,
            'data_quality_score': quality_metrics.data_quality_score,
            'sample_size_adequacy': quality_metrics.sample_size_adequacy,
            'data_completeness': quality_metrics.data_completeness,
            'sharpe_stability': quality_metrics.sharpe_stability,
            'profit_factor_consistency': quality_metrics.profit_factor_consistency,
            'win_rate_stability': quality_metrics.win_rate_stability,
            'risk_adjusted_consistency': quality_metrics.risk_adjusted_consistency,
            'overall_quality': quality_metrics.overall_quality.value,
            'quality_score': quality_metrics.quality_score,
            'certification_ready': quality_metrics.certification_ready
        }
    
    def _extract_compliance_results(self, compliance_result: ComplianceResult) -> Dict[str, Any]:
        """コンプライアンス結果を抽出"""
        
        return {
            'overall_compliance': compliance_result.overall_compliance,
            'compliance_score': compliance_result.compliance_score,
            'regulatory_compliance': {
                'min_sample_size_met': compliance_result.min_sample_size_met,
                'statistical_significance_met': compliance_result.statistical_significance_met,
                'out_of_sample_validated': compliance_result.out_of_sample_validated,
                'walk_forward_completed': compliance_result.walk_forward_completed
            },
            'data_integrity': {
                'data_integrity_passed': compliance_result.data_integrity_passed,
                'no_data_snooping': compliance_result.no_data_snooping,
                'proper_split_maintained': compliance_result.proper_split_maintained
            },
            'risk_management': {
                'risk_limits_defined': compliance_result.risk_limits_defined,
                'drawdown_limits_set': compliance_result.drawdown_limits_set,
                'position_sizing_appropriate': compliance_result.position_sizing_appropriate
            },
            'audit_trail': {
                'audit_trail_complete': compliance_result.audit_trail_complete,
                'all_trials_recorded': compliance_result.all_trials_recorded,
                'parameter_changes_logged': compliance_result.parameter_changes_logged
            },
            'violations': compliance_result.violations,
            'recommendations': compliance_result.recommendations
        }
    
    def _generate_risk_assessment(self,
                                quality_metrics: ComprehensiveQualityMetrics,
                                compliance_result: ComplianceResult) -> Dict[str, Any]:
        """リスク評価を生成"""
        
        # リスクスコア計算（0-1, 高いほど危険）
        risk_factors = {
            'overfitting_risk': quality_metrics.overfitting_score,
            'performance_decay_risk': min(1.0, quality_metrics.performance_decay / 0.5),
            'statistical_insignificance_risk': 1.0 - quality_metrics.statistical_significance,
            'compliance_risk': 1.0 - compliance_result.compliance_score,
            'data_quality_risk': 1.0 - quality_metrics.data_quality_score
        }
        
        # 総合リスクスコア
        overall_risk_score = np.mean(list(risk_factors.values()))
        
        # リスクレベル判定
        if overall_risk_score >= 0.8:
            risk_level = "CRITICAL"
        elif overall_risk_score >= 0.6:
            risk_level = "HIGH"
        elif overall_risk_score >= 0.4:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"
        
        return {
            'overall_risk_score': overall_risk_score,
            'risk_level': risk_level,
            'risk_factors': risk_factors,
            'mitigation_strategies': self._generate_mitigation_strategies(risk_factors)
        }
    
    def _generate_mitigation_strategies(self, risk_factors: Dict[str, float]) -> List[str]:
        """リスク軽減戦略を生成"""
        
        strategies = []
        
        if risk_factors['overfitting_risk'] > 0.6:
            strategies.append("Out-of-Sample期間の延長とWalk-Forward分析の強化")
        
        if risk_factors['performance_decay_risk'] > 0.6:
            strategies.append("戦略パラメータの再最適化と安定性向上")
        
        if risk_factors['statistical_insignificance_risk'] > 0.6:
            strategies.append("データ期間の延長と統計的検定力の向上")
        
        if risk_factors['compliance_risk'] > 0.6:
            strategies.append("コンプライアンス違反の即座な解決")
        
        if risk_factors['data_quality_risk'] > 0.6:
            strategies.append("データ品質の改善と完整性確保")
        
        return strategies
    
    def _generate_detailed_recommendations(self,
                                         quality_metrics: ComprehensiveQualityMetrics,
                                         compliance_result: ComplianceResult) -> List[str]:
        """詳細推奨事項を生成"""
        
        recommendations = []
        
        # 品質メトリクスベースの推奨
        if quality_metrics.statistical_significance < 0.8:
            recommendations.append({
                'category': 'Statistical Significance',
                'priority': 'HIGH',
                'description': 'Improve statistical significance through extended backtesting or strategy refinement',
                'specific_actions': [
                    'Extend historical data period',
                    'Increase sample size',
                    'Review strategy parameters for statistical robustness'
                ]
            })
        
        if quality_metrics.overfitting_score > 0.6:
            recommendations.append({
                'category': 'Overfitting Risk',
                'priority': 'CRITICAL' if quality_metrics.overfitting_score > 0.8 else 'HIGH',
                'description': 'Reduce overfitting risk through model simplification and validation enhancement',
                'specific_actions': [
                    'Simplify strategy logic',
                    'Increase out-of-sample period ratio',
                    'Implement more rigorous cross-validation'
                ]
            })
        
        if quality_metrics.performance_consistency < 0.7:
            recommendations.append({
                'category': 'Performance Consistency',
                'priority': 'MEDIUM',
                'description': 'Improve strategy robustness across different market conditions',
                'specific_actions': [
                    'Analyze performance across different market regimes',
                    'Implement adaptive parameters',
                    'Test strategy during various volatility periods'
                ]
            })
        
        # コンプライアンスベースの推奨
        if not compliance_result.overall_compliance:
            recommendations.append({
                'category': 'Compliance',
                'priority': 'CRITICAL',
                'description': 'Address all compliance violations before production deployment',
                'specific_actions': compliance_result.recommendations
            })
        
        return recommendations
    
    def _generate_charts(self,
                        quality_metrics: ComprehensiveQualityMetrics,
                        compliance_result: ComplianceResult,
                        returns_data: List[pd.Series],
                        config: ReportConfiguration) -> Dict[str, str]:
        """チャートを生成"""
        
        # プロットスタイル設定
        if config.chart_style is None:
            # seabornの最新テーマを使用
            sns.set_theme(style="whitegrid")
            plt.style.use('default')
        else:
            plt.style.use(config.chart_style)
        
        colors = self.color_schemes[config.color_scheme]
        
        charts = {}
        
        # 1. 品質スコアレーダーチャート
        charts['quality_radar'] = self._create_quality_radar_chart(quality_metrics, colors)
        
        # 2. コンプライアンス状況バーチャート
        charts['compliance_bar'] = self._create_compliance_bar_chart(compliance_result, colors)
        
        # 3. リスク評価ヒートマップ
        charts['risk_heatmap'] = self._create_risk_heatmap(quality_metrics, compliance_result, colors)
        
        # 4. パフォーマンス安定性チャート
        if returns_data:
            charts['performance_stability'] = self._create_performance_stability_chart(
                returns_data, colors
            )
        
        # 5. 品質トレンドチャート（時系列データがある場合）
        if len(returns_data) > 1:
            charts['quality_trend'] = self._create_quality_trend_chart(returns_data, colors)
        
        return charts
    
    def _create_quality_radar_chart(self,
                                   quality_metrics: ComprehensiveQualityMetrics,
                                   colors: Dict[str, str]) -> str:
        """品質スコアレーダーチャート作成"""
        
        # メトリクス選択
        metrics = {
            '統計的有意性': quality_metrics.statistical_significance,
            'パフォーマンス一貫性': quality_metrics.performance_consistency,
            'データ品質': quality_metrics.data_quality_score,
            'シャープ安定性': quality_metrics.sharpe_stability,
            'リターン安定性': quality_metrics.return_stability,
            'リスク調整一貫性': quality_metrics.risk_adjusted_consistency
        }
        
        # レーダーチャート作成
        fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(projection='polar'))
        
        # 角度計算
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
        values = list(metrics.values())
        
        # プロット
        ax.plot(angles, values, 'o-', linewidth=2, color=colors['primary'])
        ax.fill(angles, values, alpha=0.25, color=colors['primary'])
        
        # ラベル設定
        ax.set_xticks(angles)
        ax.set_xticklabels(metrics.keys())
        ax.set_ylim(0, 1)
        ax.set_title('品質メトリクス総合評価', size=16, pad=20)
        
        # 基準線追加
        ax.axhline(y=0.8, color=colors['success'], linestyle='--', alpha=0.7, label='優良基準')
        ax.axhline(y=0.6, color=colors['warning'], linestyle='--', alpha=0.7, label='許容基準')
        
        plt.tight_layout()
        return self._fig_to_base64(fig)
    
    def _create_compliance_bar_chart(self,
                                    compliance_result: ComplianceResult,
                                    colors: Dict[str, str]) -> str:
        """コンプライアンス状況バーチャート作成"""
        
        # コンプライアンス項目
        compliance_items = {
            'サンプルサイズ': compliance_result.min_sample_size_met,
            '統計的有意性': compliance_result.statistical_significance_met,
            'Out-of-Sample検証': compliance_result.out_of_sample_validated,
            'Walk-Forward分析': compliance_result.walk_forward_completed,
            'データ整合性': compliance_result.data_integrity_passed,
            'データスヌーピング防止': compliance_result.no_data_snooping,
            'データ分割維持': compliance_result.proper_split_maintained,
            'リスク制限': compliance_result.risk_limits_defined,
            'ドローダウン制限': compliance_result.drawdown_limits_set,
            'ポジションサイジング': compliance_result.position_sizing_appropriate,
            '監査証跡': compliance_result.audit_trail_complete,
            '試行記録': compliance_result.all_trials_recorded,
            'パラメータログ': compliance_result.parameter_changes_logged
        }
        
        # バーチャート作成
        fig, ax = plt.subplots(figsize=(12, 8))
        
        items = list(compliance_items.keys())
        values = [1 if v else 0 for v in compliance_items.values()]
        bar_colors = [colors['success'] if v else colors['danger'] for v in compliance_items.values()]
        
        bars = ax.barh(items, values, color=bar_colors)
        
        # 設定
        ax.set_xlim(0, 1)
        ax.set_xlabel('コンプライアンス状況')
        ax.set_title('コンプライアンスチェック結果', size=16)
        
        # ラベル追加
        for bar, value in zip(bars, values):
            width = bar.get_width()
            ax.text(width/2, bar.get_y() + bar.get_height()/2, 
                   '合格' if value else '不合格',
                   ha='center', va='center', fontweight='bold')
        
        plt.tight_layout()
        return self._fig_to_base64(fig)
    
    def _create_risk_heatmap(self,
                            quality_metrics: ComprehensiveQualityMetrics,
                            compliance_result: ComplianceResult,
                            colors: Dict[str, str]) -> str:
        """リスク評価ヒートマップ作成"""
        
        # リスクマトリクス作成
        risk_data = {
            'オーバーフィッティング': quality_metrics.overfitting_score,
            'パフォーマンス劣化': min(1.0, quality_metrics.performance_decay / 0.5),
            '統計的無意味性': 1.0 - quality_metrics.statistical_significance,
            'コンプライアンス違反': 1.0 - compliance_result.compliance_score,
            'データ品質不良': 1.0 - quality_metrics.data_quality_score
        }
        
        # ヒートマップ作成
        fig, ax = plt.subplots(figsize=(10, 6))
        
        risk_matrix = np.array(list(risk_data.values())).reshape(1, -1)
        
        im = ax.imshow(risk_matrix, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=1)
        
        # ラベル設定
        ax.set_xticks(range(len(risk_data)))
        ax.set_xticklabels(risk_data.keys(), rotation=45, ha='right')
        ax.set_yticks([])
        ax.set_title('リスク評価ヒートマップ', size=16, pad=20)
        
        # カラーバー
        cbar = plt.colorbar(im)
        cbar.set_label('リスクレベル (0=低, 1=高)')
        
        # 数値表示
        for i, (key, value) in enumerate(risk_data.items()):
            ax.text(i, 0, f'{value:.2f}', ha='center', va='center', 
                   fontweight='bold', color='white' if value > 0.5 else 'black')
        
        plt.tight_layout()
        return self._fig_to_base64(fig)
    
    def _create_performance_stability_chart(self,
                                          returns_data: List[pd.Series],
                                          colors: Dict[str, str]) -> str:
        """パフォーマンス安定性チャート作成"""
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # 上段: 期間別リターン
        period_returns = [returns.sum() for returns in returns_data]
        periods = [f"Period {i+1}" for i in range(len(returns_data))]
        
        ax1.bar(periods, period_returns, color=colors['primary'], alpha=0.7)
        ax1.axhline(y=np.mean(period_returns), color=colors['secondary'], 
                   linestyle='--', label='平均リターン')
        ax1.set_ylabel('期間別リターン')
        ax1.set_title('期間別パフォーマンス安定性')
        ax1.legend()
        
        # 下段: リターン分布
        all_returns = pd.concat(returns_data)
        ax2.hist(all_returns, bins=50, alpha=0.7, color=colors['primary'], edgecolor='black')
        ax2.axvline(x=all_returns.mean(), color=colors['secondary'], 
                   linestyle='--', label='平均リターン')
        ax2.set_xlabel('日次リターン')
        ax2.set_ylabel('頻度')
        ax2.set_title('リターン分布')
        ax2.legend()
        
        plt.tight_layout()
        return self._fig_to_base64(fig)
    
    def _create_quality_trend_chart(self,
                                   returns_data: List[pd.Series],
                                   colors: Dict[str, str]) -> str:
        """品質トレンドチャート作成"""
        
        # 期間別品質メトリクス計算
        quality_trends = {
            'シャープレシオ': [],
            '最大ドローダウン': [],
            '勝率': []
        }
        
        for returns in returns_data:
            if len(returns) > 0:
                # シャープレシオ
                sharpe = returns.mean() / returns.std() if returns.std() > 0 else 0
                quality_trends['シャープレシオ'].append(sharpe)
                
                # 最大ドローダウン
                cumulative = (1 + returns).cumprod()
                rolling_max = cumulative.expanding().max()
                drawdowns = (cumulative - rolling_max) / rolling_max
                max_dd = abs(drawdowns.min())
                quality_trends['最大ドローダウン'].append(max_dd)
                
                # 勝率
                win_rate = (returns > 0).mean()
                quality_trends['勝率'].append(win_rate)
        
        # トレンドチャート作成
        fig, axes = plt.subplots(3, 1, figsize=(12, 10))
        periods = range(1, len(returns_data) + 1)
        
        for i, (metric, values) in enumerate(quality_trends.items()):
            axes[i].plot(periods, values, marker='o', color=colors['primary'], linewidth=2)
            axes[i].set_ylabel(metric)
            axes[i].set_title(f'{metric} トレンド')
            axes[i].grid(True, alpha=0.3)
        
        axes[-1].set_xlabel('期間')
        plt.tight_layout()
        return self._fig_to_base64(fig)
    
    def _generate_tables(self,
                        quality_metrics: ComprehensiveQualityMetrics,
                        compliance_result: ComplianceResult) -> Dict[str, pd.DataFrame]:
        """テーブルを生成"""
        
        tables = {}
        
        # 品質メトリクステーブル
        quality_data = {
            'メトリクス': [
                '統計的有意性', 'パフォーマンス一貫性', 'リターン安定性', 
                'ドローダウン一貫性', 'データ品質スコア', 'サンプルサイズ適切性',
                'シャープ安定性', '利益率一貫性', '勝率安定性', 'リスク調整一貫性'
            ],
            'スコア': [
                quality_metrics.statistical_significance,
                quality_metrics.performance_consistency,
                quality_metrics.return_stability,
                quality_metrics.drawdown_consistency,
                quality_metrics.data_quality_score,
                quality_metrics.sample_size_adequacy,
                quality_metrics.sharpe_stability,
                quality_metrics.profit_factor_consistency,
                quality_metrics.win_rate_stability,
                quality_metrics.risk_adjusted_consistency
            ]
        }
        
        tables['quality_metrics'] = pd.DataFrame(quality_data)
        
        # コンプライアンステーブル
        compliance_data = {
            'チェック項目': [
                'サンプルサイズ', '統計的有意性', 'Out-of-Sample検証', 'Walk-Forward分析',
                'データ整合性', 'データスヌーピング防止', 'データ分割維持',
                'リスク制限', 'ドローダウン制限', 'ポジションサイジング',
                '監査証跡', '試行記録', 'パラメータログ'
            ],
            '結果': [
                compliance_result.min_sample_size_met,
                compliance_result.statistical_significance_met,
                compliance_result.out_of_sample_validated,
                compliance_result.walk_forward_completed,
                compliance_result.data_integrity_passed,
                compliance_result.no_data_snooping,
                compliance_result.proper_split_maintained,
                compliance_result.risk_limits_defined,
                compliance_result.drawdown_limits_set,
                compliance_result.position_sizing_appropriate,
                compliance_result.audit_trail_complete,
                compliance_result.all_trials_recorded,
                compliance_result.parameter_changes_logged
            ]
        }
        
        tables['compliance_results'] = pd.DataFrame(compliance_data)
        
        return tables
    
    def _fig_to_base64(self, fig) -> str:
        """matplotlib図をBase64エンコードされた文字列に変換"""
        
        buffer = BytesIO()
        fig.savefig(buffer, format='png', dpi=300, bbox_inches='tight')
        buffer.seek(0)
        
        image_base64 = base64.b64encode(buffer.getvalue()).decode()
        plt.close(fig)
        
        return f"data:image/png;base64,{image_base64}"
    
    def _generate_html_report(self, report: QualityReport) -> str:
        """HTMLレポートを生成"""
        
        template = Template(self.html_template)
        
        return template.render(
            report=report,
            generated_at=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        )
    
    def _generate_json_report(self, report: QualityReport) -> str:
        """JSONレポートを生成"""
        
        # チャートデータは除外（サイズが大きすぎるため）
        report_dict = {
            'report_id': report.report_id,
            'strategy_id': report.strategy_id,
            'generated_at': report.generated_at.isoformat(),
            'report_type': report.report_type,
            'version': report.version,
            'executive_summary': report.executive_summary,
            'quality_metrics': report.quality_metrics,
            'compliance_results': report.compliance_results,
            'risk_assessment': report.risk_assessment,
            'recommendations': report.recommendations
        }
        
        return json.dumps(report_dict, indent=2, ensure_ascii=False)
    
    def save_report(self, report: QualityReport, formats: List[str] = None) -> Dict[str, str]:
        """レポートをファイルに保存"""
        
        formats = formats or ['html', 'json']
        saved_files = {}
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        base_filename = f"quality_report_{report.strategy_id}_{timestamp}"
        
        if 'html' in formats and report.html_content:
            html_path = self.output_directory / f"{base_filename}.html"
            with open(html_path, 'w', encoding='utf-8') as f:
                f.write(report.html_content)
            saved_files['html'] = str(html_path)
        
        if 'json' in formats and report.json_content:
            json_path = self.output_directory / f"{base_filename}.json"
            with open(json_path, 'w', encoding='utf-8') as f:
                f.write(report.json_content)
            saved_files['json'] = str(json_path)
        
        if 'pdf' in formats and report.pdf_content:
            pdf_path = self.output_directory / f"{base_filename}.pdf"
            with open(pdf_path, 'wb') as f:
                f.write(report.pdf_content)
            saved_files['pdf'] = str(pdf_path)
        
        logger.info(f"Report saved: {saved_files}")
        return saved_files
    
    def _generate_pdf_report(self, report: QualityReport) -> bytes:
        """PDFレポートを生成"""
        
        if not REPORTLAB_AVAILABLE:
            logger.warning("reportlab not available - PDF generation skipped")
            return b""
        
        try:
            # メモリバッファにPDFを生成
            buffer = BytesIO()
            doc = SimpleDocTemplate(buffer, pagesize=A4)
            
            # スタイル設定
            styles = getSampleStyleSheet()
            title_style = ParagraphStyle(
                'CustomTitle',
                parent=styles['Heading1'],
                fontSize=18,
                spaceAfter=30,
                alignment=TA_CENTER,
                textColor=colors.HexColor('#E50914')
            )
            
            heading_style = ParagraphStyle(
                'CustomHeading',
                parent=styles['Heading2'],
                fontSize=14,
                spaceAfter=12,
                spaceBefore=20,
                textColor=colors.HexColor('#E50914')
            )
            
            normal_style = styles['Normal']
            
            # ストーリー（コンテンツ）の構築
            story = []
            
            # タイトル
            story.append(Paragraph("品質保証レポート", title_style))
            story.append(Paragraph(f"戦略ID: {report.strategy_id}", normal_style))
            story.append(Paragraph(f"生成日時: {report.generated_at.strftime('%Y-%m-%d %H:%M:%S')}", normal_style))
            story.append(Spacer(1, 20))
            
            # エグゼクティブサマリー
            story.append(Paragraph("エグゼクティブサマリー", heading_style))
            
            if report.executive_summary:
                summary = report.executive_summary
                
                # ステータス
                status_text = "承認済み" if summary.get('overall_status') == 'APPROVED' else "要注意"
                story.append(Paragraph(f"総合ステータス: {status_text}", normal_style))
                
                # 主要メトリクス
                if 'key_metrics' in summary:
                    metrics = summary['key_metrics']
                    metrics_data = [
                        ['メトリクス', '値'],
                        ['総合品質スコア', f"{metrics.get('overall_quality_score', 0):.1%}"],
                        ['コンプライアンススコア', f"{metrics.get('compliance_score', 0):.1%}"],
                        ['オーバーフィッティングリスク', metrics.get('overfitting_risk', 'N/A')],
                        ['統計的有意性', f"{metrics.get('statistical_significance', 0):.1%}"]
                    ]
                    
                    metrics_table = Table(metrics_data)
                    metrics_table.setStyle(TableStyle([
                        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                        ('FONTSIZE', (0, 0), (-1, 0), 12),
                        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                        ('GRID', (0, 0), (-1, -1), 1, colors.black)
                    ]))
                    story.append(metrics_table)
                    story.append(Spacer(1, 12))
                
                # 重要な発見事項
                if 'key_findings' in summary and summary['key_findings']:
                    story.append(Paragraph("重要な発見事項:", normal_style))
                    for finding in summary['key_findings']:
                        story.append(Paragraph(f"• {finding}", normal_style))
                    story.append(Spacer(1, 12))
            
            # 品質メトリクス
            if report.quality_metrics:
                story.append(Paragraph("詳細品質メトリクス", heading_style))
                
                quality_data = [
                    ['メトリクス', '値', '評価']
                ]
                
                metrics_mapping = {
                    'statistical_significance': '統計的有意性',
                    'performance_consistency': 'パフォーマンス一貫性',
                    'overfitting_score': 'オーバーフィッティングスコア',
                    'data_quality_score': 'データ品質スコア'
                }
                
                for key, label in metrics_mapping.items():
                    value = report.quality_metrics.get(key, 0)
                    evaluation = '良好' if value > 0.7 else '要改善'
                    quality_data.append([label, f"{value:.1%}", evaluation])
                
                quality_table = Table(quality_data)
                quality_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 10),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black)
                ]))
                story.append(quality_table)
                story.append(Spacer(1, 12))
            
            # コンプライアンス結果
            if report.compliance_results:
                story.append(Paragraph("コンプライアンス結果", heading_style))
                
                compliance_score = report.compliance_results.get('compliance_score', 0)
                story.append(Paragraph(f"総合コンプライアンススコア: {compliance_score:.1%}", normal_style))
                
                violations = report.compliance_results.get('violations', [])
                if violations:
                    story.append(Paragraph("違反事項:", normal_style))
                    for violation in violations:
                        story.append(Paragraph(f"• {violation}", normal_style))
                    story.append(Spacer(1, 12))
            
            # リスク評価
            if report.risk_assessment:
                story.append(Paragraph("リスク評価", heading_style))
                
                risk_level = report.risk_assessment.get('risk_level', 'N/A')
                risk_score = report.risk_assessment.get('overall_risk_score', 0)
                
                story.append(Paragraph(f"総合リスクレベル: {risk_level}", normal_style))
                story.append(Paragraph(f"リスクスコア: {risk_score:.1%}", normal_style))
                story.append(Spacer(1, 12))
            
            # 推奨事項
            if report.recommendations:
                story.append(Paragraph("推奨事項", heading_style))
                
                for i, rec in enumerate(report.recommendations, 1):
                    if isinstance(rec, dict):
                        category = rec.get('category', 'General')
                        priority = rec.get('priority', 'MEDIUM')
                        description = rec.get('description', '')
                        
                        story.append(Paragraph(f"{i}. {category} ({priority})", normal_style))
                        story.append(Paragraph(f"   {description}", normal_style))
                        
                        actions = rec.get('specific_actions', [])
                        for action in actions:
                            story.append(Paragraph(f"   • {action}", normal_style))
                    else:
                        story.append(Paragraph(f"{i}. {rec}", normal_style))
                    
                    story.append(Spacer(1, 6))
            
            # PDF生成
            doc.build(story)
            buffer.seek(0)
            pdf_content = buffer.getvalue()
            buffer.close()
            
            logger.info("PDF report generated successfully")
            return pdf_content
            
        except Exception as e:
            logger.error(f"Error generating PDF report: {e}")
            return b""
    
    def _get_html_template(self) -> str:
        """HTMLテンプレートを取得"""
        
        return """
<!DOCTYPE html>
<html lang="ja">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>品質レポート - {{ report.strategy_id }}</title>
    <style>
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin: 0; padding: 20px; background-color: #f8f9fa; }
        .container { max-width: 1200px; margin: 0 auto; background: white; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
        .header { background: linear-gradient(135deg, #E50914, #B81D24); color: white; padding: 30px; border-radius: 8px 8px 0 0; }
        .header h1 { margin: 0; font-size: 2.5em; }
        .header .subtitle { margin: 10px 0 0 0; font-size: 1.2em; opacity: 0.9; }
        .content { padding: 30px; }
        .section { margin-bottom: 40px; }
        .section h2 { color: #E50914; border-bottom: 2px solid #E50914; padding-bottom: 10px; }
        .metric-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 20px; margin: 20px 0; }
        .metric-card { background: #f8f9fa; padding: 20px; border-radius: 8px; border-left: 4px solid #E50914; }
        .metric-value { font-size: 2em; font-weight: bold; color: #E50914; }
        .metric-label { color: #666; margin-top: 5px; }
        .status-badge { padding: 5px 15px; border-radius: 20px; color: white; font-weight: bold; display: inline-block; margin: 5px; }
        .status-approved { background-color: #28a745; }
        .status-attention { background-color: #ffc107; color: #212529; }
        .status-critical { background-color: #dc3545; }
        .chart-container { text-align: center; margin: 20px 0; }
        .chart-container img { max-width: 100%; height: auto; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }
        .recommendations { background: #e3f2fd; padding: 20px; border-radius: 8px; margin: 20px 0; }
        .recommendation { margin: 10px 0; padding: 10px; background: white; border-radius: 5px; border-left: 4px solid #2196f3; }
        .footer { text-align: center; padding: 20px; color: #666; border-top: 1px solid #eee; }
        table { width: 100%; border-collapse: collapse; margin: 20px 0; }
        th, td { padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }
        th { background-color: #f8f9fa; font-weight: bold; }
        .progress-bar { width: 100%; height: 20px; background-color: #e0e0e0; border-radius: 10px; overflow: hidden; }
        .progress-fill { height: 100%; background: linear-gradient(90deg, #ff4444, #ffaa00, #00aa00); transition: width 0.3s ease; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>品質保証レポート</h1>
            <div class="subtitle">戦略ID: {{ report.strategy_id }} | 生成日時: {{ generated_at }}</div>
        </div>
        
        <div class="content">
            <!-- エグゼクティブサマリー -->
            <div class="section">
                <h2>エグゼクティブサマリー</h2>
                <div class="status-badge status-{{ 'approved' if report.executive_summary.overall_status == 'APPROVED' else 'attention' }}">
                    {{ '承認済み' if report.executive_summary.overall_status == 'APPROVED' else '要注意' }}
                </div>
                
                <div class="metric-grid">
                    <div class="metric-card">
                        <div class="metric-value">{{ "%.1f"|format(report.executive_summary.key_metrics.overall_quality_score * 100) }}%</div>
                        <div class="metric-label">総合品質スコア</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-value">{{ "%.1f"|format(report.executive_summary.key_metrics.compliance_score * 100) }}%</div>
                        <div class="metric-label">コンプライアンススコア</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-value">{{ report.executive_summary.key_metrics.overfitting_risk.upper() }}</div>
                        <div class="metric-label">オーバーフィッティングリスク</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-value">{{ "%.1f"|format(report.executive_summary.key_metrics.statistical_significance * 100) }}%</div>
                        <div class="metric-label">統計的有意性</div>
                    </div>
                </div>
                
                {% if report.executive_summary.key_findings %}
                <h3>重要な発見事項</h3>
                <ul>
                    {% for finding in report.executive_summary.key_findings %}
                    <li>{{ finding }}</li>
                    {% endfor %}
                </ul>
                {% endif %}
                
                <div class="recommendations">
                    <h3>次のアクション</h3>
                    <ul>
                        {% for action in report.executive_summary.next_actions %}
                        <li>{{ action }}</li>
                        {% endfor %}
                    </ul>
                </div>
            </div>
            
            <!-- チャート表示 -->
            {% if report.charts %}
            <div class="section">
                <h2>視覚的分析</h2>
                {% for chart_name, chart_data in report.charts.items() %}
                <div class="chart-container">
                    <img src="{{ chart_data }}" alt="{{ chart_name }}">
                </div>
                {% endfor %}
            </div>
            {% endif %}
            
            <!-- 詳細メトリクス -->
            {% if report.quality_metrics %}
            <div class="section">
                <h2>詳細品質メトリクス</h2>
                <table>
                    <tr><th>メトリクス</th><th>値</th><th>評価</th></tr>
                    <tr><td>統計的有意性</td><td>{{ "%.1f"|format(report.quality_metrics.statistical_significance * 100) }}%</td><td>{{ '良好' if report.quality_metrics.statistical_significance > 0.8 else '要改善' }}</td></tr>
                    <tr><td>パフォーマンス一貫性</td><td>{{ "%.1f"|format(report.quality_metrics.performance_consistency * 100) }}%</td><td>{{ '良好' if report.quality_metrics.performance_consistency > 0.7 else '要改善' }}</td></tr>
                    <tr><td>オーバーフィッティングスコア</td><td>{{ "%.1f"|format(report.quality_metrics.overfitting_score * 100) }}%</td><td>{{ '要注意' if report.quality_metrics.overfitting_score > 0.6 else '良好' }}</td></tr>
                    <tr><td>データ品質スコア</td><td>{{ "%.1f"|format(report.quality_metrics.data_quality_score * 100) }}%</td><td>{{ '良好' if report.quality_metrics.data_quality_score > 0.8 else '要改善' }}</td></tr>
                </table>
            </div>
            {% endif %}
            
            <!-- コンプライアンス結果 -->
            {% if report.compliance_results %}
            <div class="section">
                <h2>コンプライアンス結果</h2>
                <p>総合コンプライアンススコア: <strong>{{ "%.1f"|format(report.compliance_results.compliance_score * 100) }}%</strong></p>
                
                {% if report.compliance_results.violations %}
                <h3>違反事項</h3>
                <ul>
                    {% for violation in report.compliance_results.violations %}
                    <li class="status-critical" style="color: white; margin: 5px 0; padding: 10px; border-radius: 5px;">{{ violation }}</li>
                    {% endfor %}
                </ul>
                {% endif %}
            </div>
            {% endif %}
            
            <!-- リスク評価 -->
            {% if report.risk_assessment %}
            <div class="section">
                <h2>リスク評価</h2>
                <div class="metric-card">
                    <div class="metric-value status-{{ 'critical' if report.risk_assessment.risk_level == 'CRITICAL' else ('attention' if report.risk_assessment.risk_level in ['HIGH', 'MEDIUM'] else 'approved') }}">
                        {{ report.risk_assessment.risk_level }}
                    </div>
                    <div class="metric-label">総合リスクレベル</div>
                </div>
            </div>
            {% endif %}
            
            <!-- 推奨事項 -->
            {% if report.recommendations %}
            <div class="section">
                <h2>詳細推奨事項</h2>
                {% for rec in report.recommendations %}
                <div class="recommendation">
                    <h4>{{ rec.category }} ({{ rec.priority }})</h4>
                    <p>{{ rec.description }}</p>
                    {% if rec.specific_actions %}
                    <ul>
                        {% for action in rec.specific_actions %}
                        <li>{{ action }}</li>
                        {% endfor %}
                    </ul>
                    {% endif %}
                </div>
                {% endfor %}
            </div>
            {% endif %}
        </div>
        
        <div class="footer">
            <p>STRATEGYFLIX Quality Assurance System | Generated at {{ generated_at }}</p>
        </div>
    </div>
</body>
</html>
        """