# Requirements Document

## Introduction

STRATEGYFLIXは、Netflix風UIを持つ暗号資産自動売買システムです。Jesse + vectorbtのハイブリッド構成に統計的厳密性（Out-of-Sample検証）を完全統合し、データスヌーピングを根絶して真の実力のみを測定する本格的なクオンツシステムを構築します。研究フェーズでは統計的に厳密な検証を行い、実運用フェーズでは統計的確証済み戦略のみを稼働させることで、高い信頼性を実現します。

## Requirements

### Requirement 1: 統計的厳密性を保証するデータ分割システム

**User Story:** As a クオンツ研究者, I want データの訓練期間とテスト期間を厳密に分離できるシステム, so that データスヌーピングを完全に防止し、真の戦略性能を測定できる

#### Acceptance Criteria

1. WHEN ユーザーがデータ分割点を設定する THEN システム SHALL 訓練期間とテスト期間を厳密に分離する
2. WHEN 分割点が一度設定される THEN システム SHALL その分割点の変更を禁止する
3. WHEN Out-of-Sample検証が実行される THEN システム SHALL テスト期間データを最適化に一切使用しない
4. WHEN 複数の分割パターンが選択される THEN システム SHALL Walk-Forward、Hold-Out、Time Series Splitを提供する
5. IF テスト期間の結果が検証完了前に確認される THEN システム SHALL アクセスを禁止する

### Requirement 2: Out-of-Sample検証エンジン

**User Story:** As a システム開発者, I want 未知データでの戦略性能を厳密に検証できる機能, so that オーバーフィッティングを検出し、実運用での性能劣化を防げる

#### Acceptance Criteria

1. WHEN Out-of-Sample検証が実行される THEN システム SHALL パラメータを固定してテスト期間で性能を測定する
2. WHEN In-Sample性能とOut-of-Sample性能が比較される THEN システム SHALL Performance Decay率を計算する
3. IF Performance Decayが30%を超える THEN システム SHALL 警告を表示する
4. IF Performance Decayが50%を超える THEN システム SHALL 本番移行を禁止する
5. WHEN 統計的有意性検定が実行される THEN システム SHALL t検定とWilcoxon検定でp値を計算する
6. IF p値が0.05以上である THEN システム SHALL 統計的に無意味として警告する

### Requirement 3: Walk-Forward分析システム

**User Story:** As a 戦略検証者, I want 複数の時期での戦略の安定性を確認できる機能, so that 市場環境変化への適応性を評価できる

#### Acceptance Criteria

1. WHEN Walk-Forward分析が実行される THEN システム SHALL 複数の時期でローリング検証を実行する
2. WHEN 各期間の性能が計算される THEN システム SHALL 時期別パフォーマンスを記録する
3. WHEN 一貫性スコアが計算される THEN システム SHALL 全期間での勝率安定性を評価する
4. WHEN 市場環境との相関が分析される THEN システム SHALL 各期間の市場状況をマッピングする
5. IF 任意の期間で負のリターンが発生する THEN システム SHALL 安定性警告を表示する

### Requirement 4: Netflix風統計結果表示UI

**User Story:** As a システムユーザー, I want 統計検証結果を直感的に理解できるUI, so that 戦略の信頼性を素早く判断できる

#### Acceptance Criteria

1. WHEN 統計サマリーダッシュボードが表示される THEN システム SHALL In-Sample vs Out-of-Sample性能を並列表示する
2. WHEN 信頼性スコアが表示される THEN システム SHALL 統計的有意性を%で表示する
3. WHEN オーバーフィッティング危険度が表示される THEN システム SHALL 色分けで警告レベルを示す
4. WHEN Performance Decay可視化が表示される THEN システム SHALL 劣化度メーターと比較チャートを提供する
5. WHEN 統計的確証バッジが表示される THEN システム SHALL Gold/Silver/Bronze/Red認証レベルを表示する

### Requirement 5: vectorbt研究エンジン統合

**User Story:** As a 戦略研究者, I want 高速並列バックテストと最適化機能, so that 効率的に戦略を開発・検証できる

#### Acceptance Criteria

1. WHEN バックテストが実行される THEN システム SHALL vectorbtで超高速並列処理を実行する
2. WHEN パラメータ最適化が実行される THEN システム SHALL Optunaでベイズ最適化を実行する
3. WHEN 最適化が実行される THEN システム SHALL In-Sample期間のみでパラメータを調整する
4. WHEN 複数戦略が同時検証される THEN システム SHALL Bonferroni補正を適用する
5. IF サンプルサイズが不十分である THEN システム SHALL 最低30回以上の取引を要求する

### Requirement 6: Jesse実運用エンジン統合

**User Story:** As a トレーダー, I want 統計的確証済み戦略のみで自動売買を実行できる機能, so that 高い信頼性で利益を追求できる

#### Acceptance Criteria

1. WHEN 戦略が本番移行される THEN システム SHALL 統計的確証レベル95%以上を要求する
2. WHEN 実運用が開始される THEN システム SHALL Jesseエンジンで取引を実行する
3. WHEN リアルタイム監視が実行される THEN システム SHALL 統計的逸脱を検知する
4. WHEN Performance Driftが検出される THEN システム SHALL Out-of-Sample期待値からの乖離を監視する
5. IF 有意な性能低下が検出される THEN システム SHALL 自動警告と再検証トリガーを実行する

### Requirement 7: GMOコイン WebSocket API統合

**User Story:** As a システム運用者, I want リアルタイム市場データと取引執行機能, so that 遅延なく戦略を実行できる

#### Acceptance Criteria

1. WHEN WebSocket接続が確立される THEN システム SHALL GMOコインAPIに接続する
2. WHEN 市場データが受信される THEN システム SHALL リアルタイムで価格情報を更新する
3. WHEN 取引注文が実行される THEN システム SHALL WebSocket経由で注文を送信する
4. IF API接続が切断される THEN システム SHALL 自動再接続を試行する
5. IF API異常が検出される THEN システム SHALL 緊急停止を実行する

### Requirement 8: 統計的異常検知とフェイルセーフ

**User Story:** As a リスク管理者, I want 統計的異常を検知して自動的にシステムを保護する機能, so that 予期せぬ損失を防げる

#### Acceptance Criteria

1. WHEN Z-score監視が実行される THEN システム SHALL 日次リターンの統計的外れ値を検知する
2. WHEN ボラティリティ監視が実行される THEN システム SHALL GARCH予測値からの逸脱を検知する
3. WHEN 相関破綻が検知される THEN システム SHALL 過去パターンとの統計的乖離を検知する
4. IF ドローダウンが設定値を超える THEN システム SHALL 緊急停止を実行する
5. IF 信頼区間から大幅に逸脱する THEN システム SHALL 統計的緊急停止を実行する

### Requirement 9: データ管理とパフォーマンス分析

**User Story:** As a データアナリスト, I want 時系列データの効率的な管理と詳細な分析機能, so that 戦略の深い洞察を得られる

#### Acceptance Criteria

1. WHEN 時系列データが保存される THEN システム SHALL Redis/SQLModelで効率的に管理する
2. WHEN パフォーマンス分析が実行される THEN システム SHALL pyfolioで詳細分析を提供する
3. WHEN 統計分析が実行される THEN システム SHALL scipy/statsmodelsで統計検定を実行する
4. WHEN ベンチマーク比較が実行される THEN システム SHALL Buy&Hold戦略との統計的優位性を確認する
5. WHEN ロバスト性確認が実行される THEN システム SHALL ブートストラップとMonte Carlo検証を実行する

### Requirement 10: 品質保証と監査機能

**User Story:** As a コンプライアンス担当者, I want 全ての検証プロセスを記録・監査できる機能, so that システムの透明性と信頼性を保証できる

#### Acceptance Criteria

1. WHEN 検証履歴が記録される THEN システム SHALL 全ての試行を記録してp-hacking防止を実現する
2. WHEN 監査ログが生成される THEN システム SHALL データ分割、最適化、検証の全プロセスを記録する
3. WHEN 品質レポートが生成される THEN システム SHALL 統計的品質指標を包括的に報告する
4. IF 不正な操作が検出される THEN システム SHALL アクセス制限と警告を実行する
5. WHEN コンプライアンスチェックが実行される THEN システム SHALL 規制要件への準拠を確認する