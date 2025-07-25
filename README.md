# STRATEGYFLIX

Netflix風UIを持つ暗号資産自動売買システム - 統計的厳密性を重視したクオンツシステム

## 概要

STRATEGYFLIXは、Jesse + vectorbtのハイブリッド構成に統計的厳密性（Out-of-Sample検証）を完全統合し、データスヌーピングを根絶して真の実力のみを測定する本格的なクオンツシステムです。

## 主な特徴

- **統計的厳密性**: Out-of-Sample検証によるデータスヌーピング防止
- **Netflix風UI**: 直感的で美しい統計結果表示
- **ハイブリッド構成**: vectorbt（研究）+ Jesse（実運用）
- **リアルタイム監視**: 統計的異常検知とフェイルセーフ
- **GMOコイン対応**: WebSocket APIによるリアルタイム取引

## アーキテクチャ

```
┌─────────────────────────────────────────────────────────────┐
│                    Presentation Layer                        │
├─────────────────────────────────────────────────────────────┤
│                    Application Layer                         │
├─────────────────────────────────────────────────────────────┤
│  Research Engine  │              │    Trading Engine         │
│  - vectorbt       │              │    - Jesse                │
│  - Optuna         │              │    - Risk Management      │
│  - Out-of-Sample  │              │    - Statistical Monitor  │
├─────────────────────────────────────────────────────────────┤
│                        Data Layer                            │
│  - Data Split Manager                                        │
│  - Redis Cache                                               │
│  - PostgreSQL                                                │
└─────────────────────────────────────────────────────────────┘
```

## インストール

```bash
# 依存関係のインストール
poetry install

# 環境変数の設定
cp config/.env.example .env
# .envファイルを編集

# データベースの初期化
python -m strategyflix.data.setup_db
```

## 使用方法

### 研究フェーズ

1. データの準備と分割
2. vectorbtによる高速バックテスト
3. Optunaによるパラメータ最適化
4. Out-of-Sample検証
5. 統計的有意性検定

### 実運用フェーズ

1. 統計的確証済み戦略の選択
2. Jesseエンジンへのデプロイ
3. リアルタイム監視と異常検知
4. パフォーマンス監視

## プロジェクト構造

```
src/strategyflix/
├── core/           # コアモデルと設定
├── data/           # データ管理（分割、時系列）
├── research/       # 研究エンジン（vectorbt、Optuna）
├── trading/        # 実運用エンジン（Jesse、監視）
├── ui/             # Netflix風UI
└── api/            # REST API
```

## ライセンス

MIT License