# モデル内部のDropoutとAdamW
**結論：.3を維持し、強化を最初の実験にしない。** gでは汎化ギャップが拡大しているが、8ch・c・eにも同じ12箇所の.3がある。単一seedの差から最適値は決まらない。

|適用部位|実forward回数/scan batch|どこに効くか|
|---|---:|---|
|encoder enc1～4|8|各ResStageのBasicBlock 2個。主残差分岐の2番目のIN＋活性の後、次の畳み込みの前。shortcutそのものにはかけない|
|decoder up4,up3,up2|3|skip注意・結合・window attention後、conv1→Dropout2d→conv2|
|decoder up1|1|skip融合後、同じくconv1とconv2の間|
|hand/point stem、PointNet gate、Local3、mask gate|0|直接のdropなし。Local3は24chモデルのみに存在|
|主seg・boundary・aux2/4/8 heads|0|head入力は上流のdropの影響を受ける|
|計|12|各サンプルでチャネル単位の面ごとの消去。入力セルDropoutとは異なる|

8ch・c・e・gそれぞれ、checkpointのparameter名と照合した実装上でforward hookを使い、上記12モジュールが各1回呼ばれることを確認（[source_evidence.json](source_evidence.json) の checkpoints.dropout_calls）。evalでのhookは経路確認であり、**validationでは消去0回**。train時のみそれぞれ p=.3。DropPathの既定0。元の学習やモデルをtrainモードに切り替えていない。

## Weight Decayの実効範囲
- 全8実験のbest checkpointでAdamWのgroupは1、WD=.005、β=(.9,.999)、ε=1e−8。segモデルのConv/Linear重み、bias、affine InstanceNorm・LayerNormのscale/bias、学習に使うGate・Local3も同一group。segモデルにBatchNorm層は確認されず、PointNetエンコーダのBatchNormはencoder全体ごとoptimizer外、eval/no_grad。EMA重みも別。
- groupに登録されても勾配がNoneならAdamWは更新もdecayもしない。8ch/c/e/gで gate_scale と未使用のbottleneck swa.* 計33テンソルは、forwardにもベスト時のoptim.stateにもない。decoder内のswaは実行されるので混同しない。8ch 28,864,506パラメータ、Local3 28,876,586（+12,080、encoderを除く）。
- gradient updateと独立な乗数は1−lr_t×wd。epoch0～22のLR実測和は8ch .06171、c/e .03860、f/g .01982。各epoch 6,376回すべてgradあり・スキップなしと仮定した**減衰項だけ**の残存倍率は約.140/.292/.532。実際の重みノルムや過学習度を表す値ではない。LR復元自体がdecayの効果を変える。

|候補（内部drop,WD）|期待・判断|変更箇所／コスト|
|---|---|---|
|基準 (.3,.005)|8ch・c・eの好成績と両立。比較基準|不要|
|A (.4,.005)|部位を問わず12箇所で情報を失う。特に細い形状の復元を阻害し得る|モデル生成の実引数。現行生成器はdrop=.3を明示しており、YAMLのみでは不十分。1 run|
|B (.3,.01)|再現した共通LRでも主Focalと汎化差が一貫して悪化する場合に単独で先に試す|AdamWのWDのみ。norm/biasまで2倍になる。1 run|
|C (.4,.01)|A/Bの判別不能。単独効果が出た後の相互作用確認以外は低優先|2要因、最初には施行しない|
|部位別drop|encoderは.3固定、decoder後段だけを小幅変更する比較なら局所化可能。逆にdecoderの細部を消す懸念もある|stage引数の分離、1 run|
|Norm/bias除外|パラメータ名＋型で重複なくgroup分離し、gate biasの規則も事前決定。WD倍増とは別実験|optimizer group・resume互換性、1 run|
|Gate/Local3のみ|飽和・分岐崩壊の測定結果が出た場合のみ。分岐にdropを入れるとfusion比較自体が変わる|融合分岐のみ、優先度低|

候補の採否は同じLR・seed・期間・入力・CPに揃え、best19、Small7、CP9、固定係数val lossと主Focalを並べる。正則化2要因をまとめて「過学習対策」としない。

