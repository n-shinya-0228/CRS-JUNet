# H.0a 高さ補正の事前調査
2026-12-14 JST。対象は**当時のValidation**。保存記録と経路から、対象11経路とも最終予測は条件A相当と判断した。以下はすべて既存記録で、今回のA再現やOFF改善を示すものではない。家PCの17chの差を研究室の推定改善幅には用いない。

## 参照値（単位 %）
|評価経路|重み参照|epoch|mIoU|2 bicycle|3 motorcycle|7 bicyclist|8 motorcyclist|
|---|---|---:|---:|---:|---:|---:|---:|
|8ch|8ch|61|52.4235|29.8000|49.6000|46.5000|0.7000|
|C.2|C.2|18|50.8253|20.3000|37.0000|47.1000|0.0000|
|E.1a|E.1a|8|49.6890|25.8798|39.0866|44.1671|0.0000|
|E.1c|E.1c|16|51.1758|30.2116|47.9975|50.3354|0.0000|
|E.1e|E.1e|14|50.8204|31.4670|42.4271|50.4398|5.2357|
|E.1g|E.1g|28|49.4951|25.9510|38.4094|51.0936|0.7299|
|E.1f|E.1f|34|50.2430|24.3619|45.4753|49.7179|2.2582|
|E.1b|E.1b|15|49.9935|21.8308|40.3299|48.9345|0.0000|
|E.1d|E.1d|7|49.6409|27.1978|39.9543|46.8955|0.0000|
|D2_Hard|C.2|18|50.9595|20.2935|37.0217|47.0974|0.0000|
|D2_Soft|C.2|18|50.9705|20.3665|37.0186|47.0984|0.0000|

8ch/C.2のクラス値はログ上の小数3桁（割合）からの換算で表示桁以下の精度はない。全19クラス・Accuracy・SHA256・実パス・保存設定は [manifest](checkpoint_manifest.json) の evaluations → checkpoint_ref → checkpoints に記載。対象9ファイルは読み取りの前後でinode、サイズ、更新時刻が変化せず、CPU mmapでmodelとmodel_emaの全テンソル一致を確認。E.1系は各bestの保存履歴とrun履歴の最高値が一致。E.1gは旧調査のepoch14ではなく**epoch28**。再開用latestや群別bestは使わない。

## 何の高さを補正しているか
- prepare_bev2.py:12,46,65–93 はコメントのPolar3ではなく **laserscan_Polar4** をimport。lib/utils/laserscan_Polar4.py:78–112,114–195 で入力点のxyzから水平距離0<ρ<51.2 m、全方位の512×512セルに分け、セルの最大zをindex 0、平均zを1へ格納。センサ原点基準のz（m）で、地面からの高さ、物体全体の高さ、平均zではない。坂・センサ姿勢・どの点が同じセルに入るかで判定が変わり得る。
- Validationは保存済みSemanticKitti/sequences/08/polar_512_prlb/*.ptから読む。000000.ptのproj_tensor=[7,512,512] FP16、mask_t=[1,512,512] uint8、labels_t=[512,512] int16をCPUで確認。教師は保存済みlearning ID、再投影しない。元cache生成時の全ソース履歴は不明。
- 8chはgit c873d608:lib/dataset/SemanticKitti_Polar9.py:25–40,331–349,371–372,433 と lib/trainer.py:713。24chは lib/dataset/SemanticKitti_PointNet.py:439–496,553–565、lib/dataset/Parser_PointNet.py:8–39。hand7の後ろにpointnet_16chの16特徴を結合、最後にmaskを連結。高さは**どちらも0始まりch0**。8chのmaskは7、24chでは23。E.1gで部分再生成するのはtrainであり、Validationは元cache。
- float32化後 h=(clip(max_z,−5,15)−1)/5。モデルの主logitsのargmax後、同じ入力から z=h×5+1 を復元。**z<−0.8 m** なら予測7だけ2、8だけ3へ。等号なし。FP16保存・FP32演算による丸めを保つため、正規化空間での閾値比較や元点群からの再計算に置換しない。低い点しか入らないライダーのセルが乗り物側に移る可能性がある一方、ライダーの誤検出を抑える可能性もある。
- maskはモデル入力で、補正条件に追加のmask積はない。空セルがraw高さ0ならh=−.2、復元値0で対象外。教師・Loss・logitsは補正しない。集計はlib/utils/ioueval.py:25–78の全体混同行列（行予測・列GT）の0行と0列を除外、1～19を等重み平均、union 0はIoU 0。KNN・点への逆投影・追加高さフィルタはValidationになし。公式点単位mIoUではない。

## 判定根拠と確度
1. 8ch SJNet3：logs/SJNet3_step4.5_v2/log.txt:2138–2170 でepoch61とlib.trainer:validate:730。used_filesのTrainer表記と違うため、当時のGit c873d608と現行が一致するlib/trainer.py:678–730を優先。EMA選択、argmax、ch0逆変換、2規則、addBatchの順。保存は:463–474。CPの有無は推論後処理と別。KNN設定trueでもvalidateから未使用。起動時ツリーの完全な固定情報はなく、実行経路はログと歴史版による高確度の復元。現行には当時のSemanticKitti_Polar9.pyがないので、現行のlib.trainerを無条件にimportしない。
2. C.2：log_pointnet/SJNet3_PointNet_stepC2_local3_gated_lr2e3_bs3/used_files.txt と log.txt:1436–1510（当時validate:1012）。log_pointnet/SJNet3_PointNet_stepE0c_database_training_setup/historical_trainer_PointNet_Gated_StableLR.py:1035–1129 と c2_recipe_audit.md、D.1 α=1の再現記録で裏付け。保存の歴史版は後の拡張を含み当日ソースと行番号が異なる。KNN設定trueだが実行なし。Local3はp+local(p)で暗黙α=1。D.2のα=1.2とは異なる。
3. E.1a～g：全実験のcheckpoint identity.codeの共通Trainerハッシュが現行lib/trainer/trainer_PointNet_RawCopyPaste_E1.pyに一致。:84–93,196–199,248–267で固定Validation loader、EMA、FP32、original_predictionsを経由して評価。cのBasic Trainer、d→e→fの派生は同じvalidate、gはtrain_pointnet_e1g.py:88–99でsuper().validate()のLoss集計を拡張。evaluate_pointnet_fixed_alpha_sensitivity.py:82–88が2規則。e/f/gのsourceにも同一helper、a～dはhelperの当日版そのものは未固定だがGit fffb7cc7と現行のSHA256一致。KNN設定false。全モデルはSJNet3_PointNet_Gated_Local3でα=1相当、学習時CPが違ってもvalはOFF。
4. D.2：log_pointnet/SJNet3_PointNet_stepD2_class_fixed_alpha/metadata.json・verification.json・results.json、evaluate_pointnet_class_fixed_alpha.py:148–183,245–283。metadataの旧logs/配下C.2と現log_pointnet/のbestのファイルSHA256が一致。評価script・D.1 helperも保存hashと一致。別checkpointはない。lib/models/SJNet3_PointNet_Gated_Local3_ClassAlpha.py:19–67でStage 1（α=1.2）の**未補正logits**からHard=argmax IDの表引き、Soft=20クラスsoftmax(T=1)とα表の内積。未観測は両者1.2。GTなし。同じ入力・重みで各Stage 2を実行し、最終argmaxだけに補正。Stage 1のBaseline報告も補正済みだがその予測をα決定には使わない。観測セル限定の分布診断は公式混同行列とは別。α表はmanifest.D2のID順。
5. Test・個別推論：モデルforward自体はlogitsを返し、補正は呼出側にある。独立スクリプトinfer_bev_512_8ch.py:39–54,73–96,114–151はPolar3の生点投影、modelキー、argmax後にこの高さ補正なしで点へ逆投影、範囲内ID0にXY最近傍1点（上限1m）補完→raw ID変換。**Aの再現器ではない**。これが対象8chの正式Testで使われたか、各Hybridの外部Testで何を実行したかは不明。D.2は08での推論実験でTestではない。

## 比較の制約と次の判断
共通の設計はseq08、bs3、4,071枚/1,357batch、EMA eval・AMPなしFP32、matmul high（カーネルまで完全同一とは限らない）。D.2の保存manifestと現行8,142ファイルのパス・サイズ・mtime_nsに差なし。E系のvalidation manifest hashとも一致。ファイル内容の全ビット同一や旧8ch実行時の全scan一覧までは保証できない。8chの件数は分割・loaderからの復元。各実験で**当時のAを先に照合**し、同一重み・同一logits内の差を主結果にする。構造、入力、学習時教師、CP、best選択時期、実行環境が異なる。Aで選んだbestに対する後処理の効果であって、Dでの再選択・再学習・家PCとの公平なモデル間比較ではない。

[4条件と検証ゲート](evaluation_plan.json)。Bは7のみ補正、Cは8のみ補正。除去効果は7→2がC−A、8→3がB−A。全解除D−Aとこれらの和が一致するかも確認する。変更は2/3/7/8だけなので、残る15クラスのIoUが動けば実装・データ・推論経路の差を疑う。
