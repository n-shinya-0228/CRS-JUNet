# 研究B C.2-PNOnly 実装・照合報告（2026-11-19）

正式学習は確認待ち。最終構成はユーザー指定の **C.2のmask処理**。17ch、固定 Local3 α=1、CP OFF、batch 3でscratchからの動作確認を完了した。

## 出典と復元範囲

家PCの `logs/SJNet3_PointNet_stepC2_local3_gated_lr2e3_bs3/` は欠落している。`best_val.path`、`arch_cfg.yaml`、`log.txt`、`used_files.txt` の当時の実ファイルを直接照合した項目はない。家PCの古い追跡参照を更新し、研究室D.2メモに記載された履歴コミットを取得した。チェックアウトはhomedeskのまま。

| 出典 | 確認内容 |
|---|---|
| `396385a5:train_pointnet_hybrid_gated_local3.py` | C.2のentry point、Trainer import、configチェック |
| 同コミット `lib/trainer/trainer_PointNet_Gated_StableLR.py` | 実行経路、初期化、loss、optimizer、LR、EMA、学習・検証、保存・停止。Trainer blobは `afb95b6b` |
| `config/arch/sjnet_pointnet_gated_local3_stablelr.yaml`、`config/labels/semantic-kitti.yaml` | 履歴版arch blob `9b5ec27a`、label blob `1ace008c` |
| `lib/models/SJNet3_PointNet_Gated_Local3.py`、`SJNet3_PointNet_Gated.py`、`SJNet3_PointNet.py` | C.2と親クラスの全経路。最後の共通モデルは家PCと同一blob |
| `lib/dataset/SemanticKitti_PointNet.py`、`Parser_PointNet.py`、`lib/utils/ioueval.py`、`lib/losses/` | C.2のDataset、Loader、評価と損失。Local3/gate診断は履歴版Trainerのvalidation batch 0用 |
| `396385a5:memo/stepC2_local3.md` | 当時の構成、hard maskなし、seeded scratch、CP OFF、LR、batch数、パラメータ数、GPU preflight |
| `396385a5:memo/stepD1_fixed_alpha_sensitivity.md` | 当時のC.2 best epoch 18、mIoU 0.508252934833837、EMAと保存modelの一致、α=1再評価 |
| `3142b59e:memo/copy_paste_off_experiments_summary.md` | 研究室側での実ログ・checkpoint確認結果、entry/Trainer名、C.2とD.2bの成績 |
| 同コミット `evaluate_pointnet_class_fixed_alpha.py`、`lib/models/SJNet3_PointNet_Gated_Local3_ClassAlpha.py` | D.2のraw logits、20クラスのテーブル、観測外α、2回のforward |
| `396385a5:config/arch/sjnet_pointnet_gated_local3_spatial_alpha_stablelr.yaml` | C.2 epoch 18のクラス別結果を転記した参照表。クラスにより3桁または6桁に丸められている |

実験日のTrainerと履歴版のbyte単位の同一性、実ログに出た各epochのLR、実行環境とcacheの全ファイル同一性は未確認。正式起動時は元runがあればその保存YAML、元runがない家PCでは `config/references/c2_396385a5/` に同梱した研究室の履歴YAMLを使い、学習条件・モデル設定・データ設定・ラベル定義を照合する。参照元を正式ログに記録する。

## 入力経路とパラメータ

```text
C.2 Hybrid (24ch)
HC7 -> 1x1 stem -> hand16 -------------------------------+
PN16 -> 1x1 stem -> base16 -> Local3 -> point16          |
gate16 = sigmoid(conv1x1(concat(hand16, point16)))       |
concat(hand16, point16 * gate16) -> RingConv32->48 ------+-> s0
s0 * (1 + tanh(stem_mask(mask1))) -> JunNet trunk -> 5 heads

C.2-PNOnly (17ch)
PN16 -> 1x1 stem -> base16 -> Local3 -> point16 -> RingConv16->48 -> s0
s0 * (1 + tanh(stem_mask(mask1))) -> 同じJunNet trunk -> 5 heads
```

両者ともpoint stemは1×1 Conv、affine InstanceNorm、ReLU。Local3は
`base + ReLU(InstanceNorm(RingConv3x3(base)))`、角度軸circular・半径軸zero padding。
学習と通常検証でα=1、1回forward。C.2で空セルが0なのはDatasetの生PN入力。InstanceNormと近傍畳み込みの後には空セルでも値が生じる。ユーザーの優先順位に従い、学習・推論でhard maskを追加しない。

| モジュール | C.2 | PNOnly | パラメータ差 |
|---|---:|---:|---:|
| hand_stem（7→16） | 144 | 0 | −144 |
| point_stem（16→16） | 288 | 288 | 0 |
| point_context（16→16） | 2,336 | 2,336 | 0 |
| point_gate（32→16） | 528 | 0 | −528 |
| stem_feat（RingConv+IN、出力48） | 13,920 | 7,008 | −6,912 |
| 総数 | **28,876,586** | **28,869,002** | **−7,584** |

gateは両branchを必要とする。HC経路、gate、concatを除去し、仮のHC特徴は生成しない。mask stem、encoder、decoder、ASPP、attention、LKA、skip、全headの実装と形状を維持。モデルの違いには入力処理経路とパラメータ数が含まれる。

## 学習条件

実装前の基準は上記の履歴版と研究室のpreflight記録。実装後、arch全体のtrain/dataset/post、modelの識別子と入力幅以外の設定、およびlabel mappingを機械比較した。表の一致は**履歴版に対する照合**を表す。

| 項目 | 研究室C.2 | PNOnly |
|---|---|---|
| 入力、出力 | HC7 + PN16 + mask、20クラス | PN16 + mask、20クラス |
| 初期化・seed | segmentation scratch、torch=0、NumPy=0 | 同じ。PointNetは既存16ch cacheを読む |
| optimizer | AdamW単一group、betas=(0.9,0.999)、eps=1e−8、wd=0.005 | 一致 |
| batch・解像度・dropout | 3、512×512、0.3 | 一致 |
| LR | max 0.002、実初期0.0002、min 0.00001 | 一致 |
| warmup / cosine | LambdaLRで5 epoch、係数0.1+0.9·e/5。epoch 5からCosineAnnealingLR、T_max=65 | 履歴の同じ関数 |
| scheduler.step | train_epoch直後、validation前、1回/epoch | 一致 |
| 期間・early stop | 最大70、patience 12、min_delta 0.001、最初の停止可能epochは0始まり30 | 一致 |
| loss | weighted Focal γ=1、ignore=0。Lovász 0.50、mask平均の境界BCE 0.20 | 一致 |
| aux・paste | aux2/4/8 = 0.30/0.15/0.10。2/4はepoch 50–60で線形に0。paste 0 | 一致 |
| class weights | contentをlearning IDへ集約し正規化、1/(p+0.01)、上限20、ignoreを0 | 一致 |
| AMP・clip | train CUDA BF16 autocast + GradScaler、unscale後clip norm 5、val FP32 | 一致 |
| EMA | decay 0.99、各optimizer step後更新、validationにEMA使用 | 一致 |
| augment | azimuth roll、確率0.5のflip、確率0.5でセル10%drop、同じRNG消費順 | 一致 |
| Copy-Paste・PolarMix | OFF。train.copy_paste_prob=0 | PNOnly Datasetに貼り付け操作なし |
| loaders | workers 4、pin、persistent、prefetch 4。train shuffle/drop_last、val逐次/端数保持 | 一致 |
| split | train 00–07,09,10（19,130）、val 08（4,071） | 件数・設定一致 |
| 評価 | 累積混同行列、ignore=0。max_z < −0.8で予測7→2、8→3 | 一致。高さは評価専用tuple slot 8 |
| 記録 | accuracy、overall/class IoU、loss | 加えてIDs 2,3,6,7,8,18,19の単純平均 |
| checkpoint | overall val mIoUの厳密な更新でbest、毎epoch latest、ES判定は独立 | 一致。bestはEMAと生の重みを区別 |

### LR照合

復元C.2のschedulerを実行し、PNOnlyの実epochループでtrain_epochに渡ったoptimizerのLRと70点すべて完全一致した。比較テストはミニバッチとcheckpoint書き込みを置換した。過去の生ログにおける各epochの実到達と表示値は未確認。early stoppingは実学習時に有効。

| epoch | C.2 使用予定LR | PNOnly 使用LR |
|---:|---:|---:|
| 0 | 0.000200000000 | 0.000200000000 |
| 1 | 0.000560000000 | 0.000560000000 |
| 4 | 0.001640000000 | 0.001640000000 |
| 5 | 0.002000000000 | 0.002000000000 |
| 10 | 0.001971087108 | 0.001971087108 |
| 18 | 0.001809971909 | 0.001809971909 |
| 30 | 0.001357831863 | 0.001357831863 |
| 50 | 0.000439775577 | 0.000439775577 |
| 69 | 0.000011161934 | 0.000011161934 |

## 検証結果

専用unit 7件と既存Datasetの7件、計14件成功。実C.2のモデルを履歴から構築してmodule名・parameter shape・数、同じ重みでのLocal3出力、共通trunkのforwardを照合した。両mask条件の検討後、確定版はC.2方式だけを実装。Softの2回forwardと元のlookup実装に対する出力一致もテストした。

RTX 5070、最終版batch 3実データの学習3バッチ（9 scans）とseq 08のEMA検証1バッチ（3 scans）が成功。全headの形状と有限性、更新時の勾配の有限性、Local3・encoder・classifierの非ゼロ勾配を確認した。モデル入力 [3,17,512,512]、PN/Local3 [3,16,512,512]、maskとboundary [3,1,512,512]、logits/aux2/4/8 は各 [3,20,512,512]。Datasetのラベルは [512,512]。00と08の各先頭scanでcacheとPolar maskの占有セル不一致は0。

| batch | loss | Local3 grad norm | encoder grad norm | head grad norm | paste sum | mask外Local3最大絶対値 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4.999204 | .855525 | .013404 | .709279 | 0 | 20.5 |
| 2 | 5.205176 | .813097 | .011581 | .746006 | 0 | 15.125 |
| 3 | 4.968391 | .910351 | .011255 | .782918 | 0 | 18.0 |

PyTorch CUDAのpeak allocated **11.668 GiB**、peak reserved **12.656 GiB**。OOMなし。reservedはアロケータの予約量であり物理VRAMの常駐量とは区別される。最終smokeのvalidation lossは5.341617。全4,071フレームの性能値は正式学習後に測定する。

実測詳細は `logs/C2_PNOnly_smoke_final_bs3_20261119/smoke.json`。開発中は `logs/C2_PNOnly_smoke_hard_bs3_20261119/` と `logs/C2_PNOnly_smoke_c2_bs3_20261119/` でも各3バッチを実行。全試験合計は9学習バッチ。いずれも使い捨てのscratch初期化で、正式用checkpointは作成していない。

## 成績・評価方法

| Method | HC7 | PN16 | Local3 | Soft α | validation mIoU |
|---|---|---|---|---|---:|
| C.2 Hybrid | 有 | 有 | 有 | 無 | 50.8253% |
| D.2b Hybrid | 有 | 有 | 有 | 有 | 50.9705% |
| C.2-PNOnly | 無 | 有 | 有 | 無 | 正式学習後 |
| C.2-PNOnly + Soft | 無 | 有 | 有 | 有 | 同じbest EMAで評価後 |

学習・通常検証はα=1。追加評価はPNOnlyのbest EMAから同じ1モデルを使い、stage 1をα=1.2で実行する。研究室D.2の `build_alpha_maps` と同一の20クラス表で、生logitsのsoftmaxを重みとしてαを加重平均する。未観測セルはα=1.2。stage 2にαマップを渡し、最終予測へ高さ補正を適用する。
`results.json` に両方式の全クラスIoU、small mIoU、loss、accuracy、4手法のmIoU表、各クラスのSoft差およびC.2参照との差を出力する。C.2のクラス別参照は当時の丸め精度による。D.2bのHybrid成績は同じC.2 best EMAでの追加推論。

## コマンドとGit

正式学習はユーザーの確認後、下記コマンドで実行する。既定の元runがない家PCでも履歴YAMLで照合できる。元runを明示する場合は `--reference-run /path/to/original/run` を指定する。その場合は指定先の2ファイルが必須。既存出力先を上書きしない。

```bash
uv run python train_pointnet_c2_pnonly.py --dataset SemanticKitti \
  --log logs/SJNet3_C2_PointNetOnly_CP0
```

正式学習後の評価：

```bash
uv run python eval_c2_pointnetonly_soft.py --dataset SemanticKitti \
  --checkpoint logs/SJNet3_C2_PointNetOnly_CP0/best_val.path \
  --output logs/SJNet3_C2_PointNetOnly_CP0_soft_eval
```

テストの参照コミットがないcheckoutでは、`git fetch --no-tags origin 396385a5051d3358b9d4c471268ca8be4e09ff3d` と `git fetch origin lab_desk` で研究室履歴を取得できる。

```bash
.venv/bin/python -B -m unittest -v tests.test_c2_pointnetonly tests.test_pointnet_only.PointNetOnlyDatasetTests
```

家PCでの起動修正後は、履歴YAMLの一致、参照元の選択と不一致時の停止、元runのない正式CLIからTrainerを呼ぶ経路を加え、計17件のテストに成功した。CLIテストはTrainerをモックして実行した。

新規ファイルは次の9件。実験ログはGitの管理外。

```text
C2_PNOnly_REPORT.md
config/arch/sjnet_c2_pointnetonly.yaml
config/references/c2_396385a5/sjnet_pointnet_gated_local3_stablelr.yaml
config/references/c2_396385a5/semantic-kitti.yaml
eval_c2_pointnetonly_soft.py
lib/models/SJNet3_C2_PointNetOnly.py
lib/trainer/trainer_C2_PointNetOnly.py
tests/test_c2_pointnetonly.py
train_pointnet_c2_pnonly.py
```
