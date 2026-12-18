## 11月27日版の評価方法と参考比較

100 epoch、Scratch、AdamW lr 0.001 / wd 0.01、Cosine最小0.00002、CE＋球面CE×0.3、CPなし。best_valの通常modelを使用。保存済みmetricsには混同行列・予測がなく、Precision・Recall・セル数のため再推論。元のtrainer.py:116–132,157–158と同じBEV argmax。7→2、8→3の規則・閾値・逆正規化・KNNは存在せず、ON再現性や遷移数は対象外。

dataset.py:76–104でラベル下位16bitをdata_cfg.yamlのlearning_mapで変換。projection.py:14–92で半径0.1m刻み、方位512分割、最大z点の教師。最大/平均z（ch0/1）は (clip(z,-5,15)-1)/5、他は最大反射強度・点数・z/x/y幅。球面は64×512、+3〜−23度、距離・xyz・反射強度とマスク。FP32、eval、推論専用、BS2、4 workers、拡張・キャッシュなし。混同行列は行GT、列予測、0含む。分母ゼロのPrecision/RecallはN/A。

|参考モデル OFF|mIoU %|Small7 %|CP9 %|CP5 %|
|---|---:|---:|---:|---:|
|Handcrafted 8ch Step4.5_v2|54.3047|43.3713|44.9826|45.9071|
|Hybrid 24ch E.1e|53.1551|43.7244|44.9919|45.3864|
|自宅 PointNet-only 17ch E-PN.1e|50.91|未確認|未確認|未確認|

H.0 group_metrics.csv のDと自宅申告値。研究室側は同じ08・51.2m極座標BEVだが、H.0のIgnore処理、単一BEVと球面融合、CP・学習条件・best選択が異なる。自宅の範囲や評価器詳細は未照合。厳密なアブレーションではない。
