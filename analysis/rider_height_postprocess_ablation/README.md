# H.0b 高さ補正アブレーション
リポジトリ直下から使用する。H.0bで実行したのはCPUテストのみ。GPUコマンドは次工程用で、実行前に他の学習とGPUの空きを確認する。

```bash
# CPU tests
env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B analysis/rider_height_postprocess_ablation/test_cpu.py

# GPU smoke: first batch only
.venv/bin/python -Bu analysis/rider_height_postprocess_ablation/evaluate.py --device cuda --smoke --resume

# Full validation: 9 checkpoints, 11 routes
.venv/bin/python -Bu analysis/rider_height_postprocess_ablation/evaluate.py --device cuda --resume
```

単独指定例は末尾に `--models 8ch C.2 D2_Hard D2_Soft` を追加。省略時はH.0aの全経路。CPUでも利用できるが全量は高コスト。--smoke は先頭3枚で配線と集計のみを検査し、過去の全量スコアとは比較しない。

## 条件
- 08の固定キャッシュ、4,071枚、bs3、順序固定、EMA・eval・inference_mode、FP32（matmul high）、CP・拡張・AMP・KNNなし。元の観測マスクはモデルに渡し、Validation混同行列への追加マスクはなし。8chは旧Datasetの読み出しと既存normalize_handcraftedを組み合わせる。Hybridは既存SemanticKitti_PointNetとbev_collate_fn。
- 1回の主logitsからargmaxを1回だけ取り、独立コピーに変換。ch0×5+1 < −0.8 mのとき、A=7→2と8→3、B=7→2、C=8→3、D=変換なし。丸めを含め旧処理を維持する。B−Aは8の補正解除、C−Aは7の補正解除。D−Aが同じ重みに対する全解除差。
- C.2はα=1、D.2は共通の未補正Stage 1（α=1.2）から既存build_alpha_mapsでHard/Softを作り、Stage 2を各1回実行。未観測は1.2。Stage 1のAは独立した再現確認用で、割当には使用しない。C.2を含めた3経路で計4 forward/batch。単段モデルは1 forward/batch。
- H.0aのcheckpoint_manifest.jsonとevaluation_plan.jsonを参照。モデルごとにSHA256とepochを確認、保存設定がある場合は照合、strictロード。キャッシュはH.0a同様に2種ともファイル名・サイズ・mtime_nsを照合するため、8ch単独でも両キャッシュの存在が前提。内容のハッシュ検査ではない。

## 保存と判定
結果はこのディレクトリ内の `results/<identity digest>/<route>.json` へ一時ファイル経由で保存。設定・コード・参照資料・重み・実行環境・smoke範囲が変わると別の保存先になる。--resume は同じ識別子・checksum・完了件数の検証後に完了経路をスキップ。中断された経路は先頭から再計算する。reviewや破損結果は自動で上書きしない。同一条件のプロセスは同時に起動しない。

- `conditions.A～D` にmiou, accuracy, CP5, CP9, Small7（0～1）、classes（19クラスのIoU、precision、recall、TP/FP/FN）、confusion_pred_by_gt（行=予測、列=GT、0含む）、差分*_pp（ポイント）。クラス群はevaluation_config.jsonのIDを等重みで平均。既存iouEval通り0行・0列除外、分母0のprecision/recallは0。各バッチで更新、全スキャンのlogitsや予測は保存しない。
- rewritesは実際に変換したセルのGT別件数と変換前後の正解・失ったTP・除いたFP・新たなFP。ignoredだけはGT0を別記。source_fp_removedには別クラスへの誤りのままのケースも含む。target_heightの分母はGT 2,3,7,8別に予測0を除いたセル。分母0なら割合null。距離別集計は任意項目のため今回は含まない。
- 全量はAと履歴の差をchecksに記録。mIoU/Accuracy絶対差≤0.0001、クラス別≤0.0001（8ch/C.2の丸め済みクラスのみ≤0.00050001）。D.2はStage 1と最終Aを別々に照合し、混同行列L1差も記録。閾値超過はstatus=reviewで保存後に停止。結果を解釈する前に精度設定・クラス別支持数・旧実装の差を確認する。Aで選ばれたbestでの事後比較であり、Dで再選択したbestや公式点評価ではない。
