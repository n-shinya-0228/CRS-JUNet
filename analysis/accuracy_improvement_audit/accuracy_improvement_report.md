# SJNet3 PointNet 精度改善調査
2026-12-11 JST。対象は従来8chとE.1a～g、関連するC・D系。**E.1gの設定・プロセス、学習モデル、元データ、cache、後輩の実験は一切変更していない。新規学習・GPU評価も行っていない。** 比率は特記のない限り%、差はパーセントポイント。epochは0始まり。

## 結論
同じseq08のBEV指標で、8ch **52.4235 (epoch61)**、24chの最高はBasic5のc **51.1758 (16)**。Proposed9のeは**50.8204 (14)**、gは完了epoch22までで**49.4427 (14)**。一方、同一期間0～22のbestでは8ch **50.59**に対しc **51.18**。過去の最高値だけでは、チャネル構成が優劣の原因とは言えない。

![同一epochでのValidationとE.1gの動的・固定Loss](comparison.png)

|優先する判断|根拠の種類|得られた結果|
|---|---|---|
|過学習対策を一律に強めない|保存ログ、全検証4,071枚|gのepoch10→22でtrain固定係数Loss .395→.310、valは.913→1.094。係数を下げた総Lossだけでは見落とす|
|PointNetは外す前に公平な比較をする|同じ8枚のCPU介入|c/e/f/gの全てでPointNetゼロ化によりmIoUが5.46～13.07ポイント低下。これは**依存**の測定で、同条件8chからの学習との差ではない|
|CP量をクラス単位で見る|全完了epochのログ＋160実スキャン|gのMotorcyclistは原点数の8.51倍、教師セル標本208→1,887。286ドナーIDを累積平均283.8回使用。全体の貼付件数だけでは見えない|
|入力Dropoutには利点とリスクの両方|実スキャン・CPU Loss分解|有効セル消去5.17%。元Bicycleは遠距離で占有中央値1.5セル。別の12枚で消去セルは有効GTの4.91%だが主Focalの8.02%。害を示唆するが精度への因果効果は未確定|

## 13の質問への回答
1. **8chの52.4%の条件**：hand7+mask、SJNet3、特徴マップCP（Parser既定.75、貼付試行2～3）、AdamW .005、LR .003→.00002、3+97、bs3、EMA .99、内部.3、入力scan.5×cell.1。augmented trainと異なりvalはCP/Dropout OFF、KNNなし。8chの当時の全ファイルhashは不明。19クラスのBEV評価であり公式の点mIoUではない。
2. **Basic CPの51.1758%の条件**：E.1c、frozen16＋hand7＋mask、Gated_Local3、train-onlyの5クラスから均等抽選、p=.5、最大3、簡易高さでrawに追加後再生成。1epoch平均28,685物体。LR .002→.00001、5+65、bs3、auxはbest時に.30/.15/.10。E.1a OFFよりbestで+1.487ポイント。ただし単一seed。
3. **現在の差の原因候補**：LRと学習期間、補助教師が弱まるタイミング、クラス別のCP分布・形状反復、旧cacheとraw train教師の差。gは10より前からfと差があり、現在の観測だけでどれかに帰因できない。部分再計算は保存済み同値性試験PASSで、直ちに精度劣化の原因とする証拠はない。
4. **入力セルDropout**：希少クラスの消去確率そのものが高いわけではない。絶対セル数が少ない遠方・細い物体は情報を全て失いやすく、Focal・Lovász・auxはなお教師あり。弱めるなら .5×.05 単独から。Boundaryは消去セルを除外している。
5. **PointNetの寄与**：既存重みの**認識に使用されている**。gで正常42.12→ゼロ34.44、手設計ゼロ24.76（同じ8枚）。全sequenceでの効果量・訓練からPointNetなしの優劣は未確定。
6. **Gate/Local3**：g観測セルgate平均.386、分散.075、Local3後のpointノルム6.11→gate後2.44。全部を遮断していない。C.2はC.1bより+0.366ポイント、C.3/C.4は超えない。「動作し特徴を使っている」は支持、「現在の融合が最適」は未証明。
7. **モデル内部.3**：encoder主残差枝8回、decoder4回。実forwardで確認。8ch・c・eの好成績でも同じで、.4に一律強化する証拠はない。まず.3を維持。
8. **WD強化**：直ちには不要。同じ.005でもLR差で実効縮小が大きく違う。共通レシピ復元後も主Focalと汎化差が悪ければ、drop固定でWD .01だけ試す。
9. **CP量は過剰か**：全クラス一様な過剰とは言えないがMotorcyclist・Bicyclistなどは候補。Truckはむしろ採用率36.7%、gでcの約3分の1の成功数。実際の教師セル増・成功ID・自然物体の頻度で判断する。
10. **pか上限か**：まずp=.50→.25、上限3を維持して無加工scanの比率を増やす。推定28,292→14,146物体/epoch。上限2だけでは約19,048で異なる処置。同じ総量でも多くのscanに分散するか、1枚に集中するかが違う。
11. **aux早期減衰**：新標準にはまだ採らない。g−fの同一epoch平均は0～9で−0.275、15～22で−0.625ポイント。減衰完了のepoch25以降は未観測。既存runを変えず、30/35/40で固定Loss・終盤平均と群別指標を再評価することを提案。
12. **次のbaseline**：eの24ch、LR .002/.00001、warmup5+cos65、最大70、bs3、AdamW WD .005、EMA .99、drop現行、p=.5×3 Proposed9、aux50～60・aux8固定、ES min30/patience12、gの同値cacheと復旧AMP。これは複数条件を戻す基準復元で、個別改善の実証とは別。
13. **優先順位**：①基準復元E.1h、②そこからCP確率だけを下げるE.1l、③同一条件のhand7＋maskでscratch学習するE.1n。②は改善候補、③は研究上の対照。卒論のNo CP / Basic10 / Minority9 / Proposed9の4手法比較とは混ぜない。

## 成果物と再現性
- [過去実験の条件・評価定義](historical_experiment_comparison.md) / [best比較CSV](historical_experiment_comparison.csv) / [全epoch・19クラス・Loss・LR](epoch_metrics.csv)。
- [入力セルDropout調査](input_cell_dropout_audit.md) / [PointNetとGated Fusion](pointnet_feature_audit.md) / [内部DropoutとWD](regularization_audit.md)。
- [CP量・反復・候補別予測](copy_paste_amount_audit.md) / [ドナー使用率](donor_usage_analysis.csv) / [クラス別教師セル・点・物体](class_population_summary.csv)。
- [E.1g進捗とAMP（観測時刻・batchを明記）](e1g_progress_review.md) / [次の実験設計・時間・容量](next_experiment_plan.md) / [根拠パス・コード行・SHA256・checkpoint参照](source_evidence.json)。
- 内部判定を明記したCPU専用ツール：[特徴無効化・gate・混同行列](evaluate_features.py)、[実スキャン測定](sample_cells.py)、[Loss分解](partition_loss.py)。入力は読み取り専用、出力は本ディレクトリのみ。モデルや特徴ファイルの複製なし。

**未判定の範囲**：4,071枚×多条件のチェックポイント再評価はGPU競合のため実施せず、独立CPU標本と全量評価コマンドを用意した。推定したCP量は実測IoUではない。単一seedのbestや反復して選んだseq08は、独立テストの統計的優位を示さない。旧runで記録されなかったLoss内訳・8chの当時のcache全体hash・静的物体の真の個体数は復元できない。

