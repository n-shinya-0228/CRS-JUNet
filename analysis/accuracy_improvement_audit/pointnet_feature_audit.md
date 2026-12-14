# 凍結PointNet、融合、入力を無効化した実測

## 結論
4個の既存best EMAを同じ8枚で評価し、PointNet16chをゼロにすると**すべて**mIoUが低下した。「学習済みモデルがその特徴に依存する」は支持される。「同じ条件で8chから学習するより高精度」は未検証。gate平均や訓練履歴だけから後者を結論しない。

## 既存アブレーション
全て16次元encoderを固定。下記C/E系はscratchのseg、D系は推論操作か別の学習。C.*は保存TensorBoardのval値、クラス別丸めあり。D系は評価結果ファイル。[設定・各variantの19クラス](pointnet_lineage.csv) と [E系](historical_experiment_comparison.csv)。

|系統|主な比較条件|最良mIoU %（epoch）|判断材料|
|---|---|---|---|
|C|単純concat、CP .75のrun、LR .003 3+97、bs3|50.7468 (25)|特徴レベルCP。別のOFF runと混ぜない|
|C OFF bs2 / bs3|同じ単純concat、max100|48.0712 (24) / 49.6850 (54)|bs2は途中まで。E.0の検査では特徴貼付はraw再生成と同値でなく、以後はrawへ|
|C.1|separate stem＋gate、CP OFF、.003 3+67、ES|49.7326 (23)|concat bs3と日程も異なる|
|C.1b|同じgate、.002 5+65、bs3、ES|50.4596 (9)|LR等を見直した比較元|
|C.2|C.1b＋PointNet側Local3残差|50.8253 (18)|+0.366 pp。E系共通の構造を選ぶ根拠、単一seed|
|C.3 / C.4|C.2残差×学習scalar α / α_global＋1×1(point_base)のセル別α、同じLR|50.5478 (9) / 50.1631 (12)|C.2を超えず。適応ゲートそのものを否定はしない|
|D.1 / D.1b|C.2重み固定、Local3残差αのみ.4～1.6|50.8627 (α=1.2)|α1の再測定50.8256、改善は約.037 pp。PointNet16ch自体のscale実験とは別|
|D.2|予測クラスでHard / 確率でSoft、二段推論|50.9595 / 50.9705|1.2基準50.8625。小差に対して追加forwardのコスト。08でαを選んだ探索値|
|D.4|D.2b soft teacher、CP OFF、.0001・max20、実効bs3|50.9691 (0)|初期がbest、FTの上積みなし|
|D.5|共有二段soft αをscratch、CP OFF、.002 5+65|49.6358 (12, stage2)|状態interrupted。完走時の上限とは扱わない|
|E.1a～g|C.2を共通にraw CP・LR・aux等を比較|最高c 51.1758|CPなしaの49.6890は8ch対照ではない|

記録がない「不採用の意思決定」は推定していない。Dの小幅な推論最適化を改めて繰り返す優先度は低い。

## エンコーダと特徴
実使用は point_encoder_runs/best_point_encoder.pth、SHA256 98d3ebe4c120b1cc44b3e830cece8d2f4fd3f2401a40a1fb558e811bea161e97。best_point_pretrain_full.pth の encoder stateと全テンソル完全一致。full ckptのepoch6、単独val mIoU 17.5477%、acc 67.6385%、small 3.0179%。セグモデル全体の精度とは別。事前学習スクリプトは raw点＋保存BEV教師、占有セルを分類する一時head、CE・ignore0、AdamW、ラベル設定のtrain 00–07/09/10、valid 08。現在のスクリプトはsubset・balance設定も可能だが**元ckptに実行引数や抽出scanリストはなく、当時のcap、boost、実使用件数やseedは不明**。後日の重み探索・balanced samplingの結果をこのckptに転記しない。

1. 水平0<ρ<51.2で512×512セルへ割当。各点の入力は x/51.2, y/51.2, clip後の(z−1)/5, remission[0,1], セル中心からのΔρ/Δbin, Δθ/Δbin, clip(z−セル平均z,±5)/5 の7値。
2. 点MLP Linear 7→32→64、各段BatchNorm1d＋ReLU。同セルのchannel別amax→cell MLP 64→32→16、間にReLU、最後は線形。空セルのPointNet16は0。事前学習時BNは訓練モード、E系はeval/no_gradで固定統計、optimizerに入れない。Local3はこのencoderではなく**下流**の別ブロック。
3. 元train 160スキャン4,527,442観測セルでraw cacheの前正規化FP16を読み、実装の正規化後に測定。特徴L2平均はhand .735、point 5.067。16chの標準偏差 .625～2.105で、この標本で定数化したチャネルなし。hand対pointの最大|Pearson r|=.759 (max z対入力ch14、負)、point間最大.843 (ch13対22、符号はCSV)。一部の冗長性はあるが、相関は識別力の有無を意味しない。全グリッドの約9割の空セルを混ぜて分散を薄めない。全セル統計を使う場合、空セルは正規化されたhandの高さ−.2、他のhand・pointとmaskは0と区別。
4. [各chの平均・標準偏差・最小・最大・ゼロ率とノルム](feature_distributions.csv) は全体・クラス別・距離帯・密度（1/2～4/5点以上）。[全253組の相関](feature_correlations.csv)。

## Gate実測
h=ReLU(IN(conv1(hand7)))、p=ReLU(IN(conv1(point16)))、l=p+ReLU(IN(RingConv3(p)))。g=sigmoid(conv1([h,l])) はセル・16ch別。f=ReLU(IN(RingConv3([h,l×g]))) は48ch。s0=f×(1+tanh(stem_mask(mask)))。方位はcircular、skipに別のhard maskは掛けない。gate bias初期0、学習後のgateが.5である必要はない。

g best EMAの正常入力・226,124観測セル×16値で平均.3863、分散.07546、<.05 が8.57%、>.95 が2.56%。平均セルL2はhand stem 3.44、point stem 4.77、Local3後6.11、ゲート後2.44、融合後mask前9.55。全開・全閉の一律飽和ではない。各層でチャンネル数が異なるためノルムの絶対値だけで重要度は比較しない。[クラス別・距離別・密度別gate/norm](g8_eval_gates.csv) と [20-bin histogram・混同行列](g8_eval.json)。c/e/fにも同じ出力あり。

## EMA入力無効化（CPUのみ）
seq08全4,071枚のうち、両端を含む等間隔の**同じ8枚**。CPU FP32、同じ保存正規化・mask、dropout/CP OFF、ignore0、混同行列規約・argmaxの高さ補正は通常入力と同一。手設計を消す条件でも**後処理には元の高さ**を使用。各条件は同じチェックポイント、勾配なし。8枚のGTにはmotorcyclistがなく、全19の平均に0として含む。正式best値や全sequenceの精度の推定精度は保証しない。

|best|A:通常|B:PointNetゼロ|B−A (pp)|A→BのCP9|A→BのSmall7|
|---|---:|---:|---:|---:|---:|
|c epoch16|47.183|34.109|−13.074|26.99→11.98|28.88→14.51|
|e epoch14|43.061|35.710|−7.351|24.34→13.59|27.56→15.98|
|f epoch34|41.296|35.837|−5.459|19.13→14.78|22.62→17.53|
|g epoch14|42.120|34.436|−7.684|22.06→12.00|26.13→14.90|

gのC(handゼロ)=24.756%、D(同scanの観測セル間のみ16次元ベクトルを固定seedシャッフル)=31.910%。座標と特徴の対応に依存する証拠でもあるが、どちらも分布外入力。Eの入力倍率1/.75/.5/.25/0は42.1203/42.1203/42.1205/42.1199/34.4359%。bias無し1×1直後のInstanceNormが正の一様倍率をほぼ相殺するため、.25まで効かないことは「PointNet不要」の根拠にならない。各[条件の19クラス・Accuracy](g8_eval_metrics.csv)、同名の c8/e8/f8 の表、各 *_eval.json に生20×20混同行列（行pred、列GT）・Checkpoint epoch・更新時刻・IDを保存。

### 全量評価を実施する場合（今回は未実施）
リポジトリ直下で以下。GPUは一切開かず、出力は本調査フォルダの新しいtagのみ。各run c/e/f/gで同じ条件を適用可能。通常と倍率1、Bと倍率0は同一なので二重計算しない。
```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ionice -c3 nice -n 15 .venv/bin/python -B analysis/accuracy_improvement_audit/evaluate_features.py --run E1g --scans 0 --tag g_full_v1
```
gの8枚×8 forward（人工drop診断1回を含む）は569秒、A/Bのみの他runは8枚135～145秒。線形概算でCPU1スレッド、A/B全量約19～21時間/run、7条件全量約70時間/run。モデル＋中間テンソルに数GiBのRAMを見込み、GPU不要、チェックポイント複製・特徴キャッシュ不要。実行中のbestが更新される場合はJSONのepoch/mtimeを必ず照合。正式な同条件再学習は別途承認後とする。

