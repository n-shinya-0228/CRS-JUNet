# Cドライブと研究データの容量調査（2026-12-18 JST）

**推奨：展開済み予測4組のみを次回の承認候補にする。今回の削除・移動・圧縮なし。** 研究用重みは全体mIoUで選別しない。

|領域|総GiB|使用GiB|空きGiB|
|---|---:|---:|---:|
|Windows C: NTFS|463.98|446.15|17.83|
|Ubuntu /dev/sdd ext4|1006.85|316.73|638.90|

Win32_LogicalDiskではC:のみ。WSLの予約領域等があるため使用＋利用可能は総量と異なる。ext4.vhdxは約331.82 GiB（詳細はwsl_compaction_plan.md）。WSLの空きはC:の空きではない。
リポジトリ /home/ns/CRS-JUNet は300.97 GiB。directory_sizes.csvはルートを除き上位30件以降も掲載（30 MiB超と主要階層）。large_files.csvは割当上位30。各パスはリポジトリ相対。st_blocks×512、リンク先は追跡せずハードリンクはデバイス＋inodeで初出のみに計上、現行キャッシュ優先。親子は合算不可。リポジトリ内走査エラー0。

## 主な消費元（GiB、内訳を含む）

- SemanticKitti 182.04。velodyne約79.04、labels 10.66、multiframe_1past 58.42、pointnet_16ch 19.13、polar_512_prlb 7.21、polar_512_8ch 7.21。元データ保護。00〜10のマルチフレーム23,201件は元スキャン・ラベルの名前集合、poses行数と対応。prepare_multiframe_cache.py:94–105にランダム抽出。SemanticKitti_Polar_cp2.pyは現在2past指定。1pastは現行E.1i/jで使わないが将来用途未確定。
- logs 51.87（E.1g約37.5、E.1f約4.02）、log_pointnet 12.17、log_old 3.59。既存checkpoint_inventory 155件のパス全件現存、現在の割当総計約28.75（各フォルダと重複）。重みの再ロードなし。旧latestもSmall7/CP9選択epochや再開状態を残せるため一律保持。
- output 37.25のうち同名提出用ZIP計約0.59は保持。展開分は過去73.32に対して現在36.66。各ZIPの非ディレクトリ全件で相対パスの集合・重複なし・サイズ・展開CRC・実ファイルとの全バイト一致・単一リンクを確認。対象のGit追跡なし。モデル間の同一性は仮定しない。
  output/SJNet3/SJNet3.zip 20351 9799687720 PASS
  output/SJNet3_step4.5/SJNet3_step4.5.zip 20351 9799687720 PASS
  output/CRS_JUNet/CRS_JUNet.zip 20351 9799687720 PASS
  output/SJNet3_step4.5_v2/SJNet3_step4.5_v2.zip 20351 9799687720 PASS
- .venv 10.21、.git 3.13。DB旧0.302、e0c 0.328、e1e追加0.029。point_encoder_runs約0.0003、tuning約0.005、balanced_sampling約0.004。hirobe 0.026、spherical_bev_fusion 0.003。E.1h/i/j smoke各約0.53、E.1g checks計1.28。実験証跡を優先。
- 外部は ~/.cache/uv 14.96（うち約10.14が複数リンク。単一リンク約4.83でも再取得未確認で除外）、~/.vscode-server 7.02、~/.codex 0.32、/usr 2.31、/var 1.07、/tmp 0.001未満。一部システム領域は権限外。ホーム直下のpip/conda大型キャッシュは確認されず。別走査間で.venvとの共有があるため総量に加算しない。

## 保護と研究上の用途

- E.1i results=interrupted、Epoch12 / next_batch4093。E.1j cancelled、未起動。tmuxなし、関連プロセスなし、GPU使用率0%。後輩はWORK_STATUSで全4071件再評価と一致を確認。E.1i verificationのGPU欄は準備時の値で、後続smoke_pass.jsonはPASS。
- E.1j verificationの57件をSHA256照合、一致。E.1i/jともE.1gの logs/SJNet3_PointNet_stepE1g_partial_regen_aux_decay/cache_generations/20261209_155154/0d916e87e03940e349eca17b4184a28fba0492b58e8334bcb92346228cebcaa9 を使用。specのキー再計算一致。19,130件のうち旧feature_cacheと5,347 inode（8.93 GiB）共有、現行全体34.36 GiB。旧側の同名ファイルを消しても共有部分は空かない。別キー99fb38…は約0.002 GiBで保留。全レコードCRC再検査はしていない。
- Train 00〜07/09/10、生点・ラベル、Frozen PointNet、e0c＋e1eのDBを保護。Validation 08はCachedValidationが polar_512_prlb と pointnet_16ch を参照。両実験の検証・ログ・Coverage・再開状態・待機制御、先行runの設定やsourceも保持。明細はprotected_files.csv。
- 高さOFF再評価、Small7/CP9/CP5比較、8ch・C系列・E.1a〜i、CPなし/Basic/提案、後輩11月27日版と比較するためBest一式・履歴・解析結果保持。自宅17ch原本の所在は未確認。公式提出ZIPは保護。Aは展開物のみで元の提出データを復元可能。公式点評価とBEVを混同しない。

## E.1i再開からE.1j比較終了まで

E.1i実測best各約0.426 GiB×3、latest 0.430、初期0.108。E.1iは既存分を置換、E.1jは新規約1.82＋付随ファイル。最大級の一時保存1本約0.44（直列実行）。E.1i donor_usage_by_epochは約7 MiB、E.1h終了時約19 MiB。両runの追加ログ・CP・Coverage・履歴・metadata等に0.2 GiB、成長・保存重複に0.5 GiB程度を見て追加ピーク約3 GiB。通常の固定名保存・追加バックアップなし想定。既存自動起動ガードはWSL/C双方6 GiB以上。運用上は双方10 GiB以上、Windows更新等も考慮しC:は20 GiB以上推奨。現状17.83はガード超だが余裕を再開前にも再確認。

## logs・log_old・log_pointnet の内訳

3フォルダ合計 **67.63 GiB**。直下64フォルダには学習以外に検証・診断・再開前の保存物もある。独立した学習64回という意味ではない。

|保存先|容量 GiB|直下件数|best_valあり|latestあり|主な内容|
|---|---:|---:|---:|---:|---|
|logs|51.87|15|10|9|従来比較モデル、E.1c〜j、特徴キャッシュと事前検証|
|log_old|3.59|14|14|0|従来Polar・SJNet系の旧実験。7件はbest_val.pathのみ|
|log_pointnet|12.17|35|13|10|PointNet導入からC・D系列、Raw CP検証とE.1a/b|

- **logs**：最大のE.1gには現行キャッシュ34.36 GiBが含まれる。過去ログとして一括整理しない。E.1e/fのpreflight直下のlatestは検証用。E.1iは中断中、E.1jは正式学習前。
- **log_old**：重みだけの実験は元の履歴や設定が同じ場所にない。旧モデル比較用に保持。SJNet3とSJNetl3、Step2とstep2は別名であり重複とは判断しない。
- **log_pointnet**：D.1/D.2は新規学習の重みではなくα評価結果。再評価にはC.2のBestも残す。E.0bのoffline_example内のptは入力特徴でモデル数に含めない。

以下は容量順。重み欄と上の件数は各実験直下のファイル名による確認（V=best_val、S=best_small7、P=best_cp9、L=latest、初期=epoch0_random_init、いずれも.path）。下位の検証・退避重みは別記。Lだけで再開可能とは判定しない。TBはTensorBoardイベント、履歴はtraining_history.json、結果はresults.json。記録欄は主な例で、空欄相当の「なし」は対象名なし。微小な容量は0.001 GiB未満と表記。

### `logs/`

|直下フォルダ|GiB|用途|重み|主な記録|
|---|---:|---|---|---|
|`SJNet3_PointNet_stepE1g_partial_regen_aux_decay`|37.494|部分再計算・補助Loss減衰|P・S・V・初期・L・下位3件|TB、IoU、Coverage、結果、source、学習ログ、履歴、検証、設定、used_files.txt|
|`SJNet3_PointNet_stepE1f_raw_cp_100epochs_coverage`|4.024|Coverage・停止時退避あり|P・S・V・初期・L・下位5件|TB、IoU、Coverage、結果、source、学習ログ、履歴、設定、used_files.txt|
|`SJNet3_PointNet_stepE1h_optimized_baseline`|2.371|高さ補正OFF基準|P・S・V・初期・L・下位2件|TB、作業記録、IoU、Coverage、結果、source、学習ログ、履歴、検証、設定、used_files.txt|
|`SJNet3_PointNet_stepE1i_optimized_regularization`|2.363|正則化変更・再開対象|P・S・V・初期・L・下位2件|TB、作業記録、IoU、Coverage、結果、source、学習ログ、履歴、検証、設定、used_files.txt|
|`SJNet3_PointNet_stepE1c_raw_cp_basic3`|1.043|Basic CP 最大3|V・初期・L|TB、IoU、結果、学習ログ、履歴、設定、used_files.txt|
|`SJNet3_PointNet_stepE1e_raw_cp_paper3_9class`|0.965|論文条件CP 9クラス|V・初期・L|TB、IoU、結果、source、学習ログ、履歴、設定、used_files.txt|
|`SJNet3_PointNet_stepE1d_raw_cp_paper3`|0.965|論文条件CP 最大3|V・初期・L|TB、IoU、結果、source、学習ログ、履歴、設定、used_files.txt|
|`SJNet3_PointNet_stepE1j_cp_restore`|0.534|CP確率復元・待機解除|下位2件|作業記録、source、検証、設定、gpu_smoke_report.md、used_files.txt|
|`SJNet3_PointNet_stepE1e_raw_cp_paper3_9class_preflight`|0.431|論文条件CP 9クラス・事前検査|L|検証|
|`SJNet3_PointNet_stepE1f_raw_cp_100epochs_coverage_preflight`|0.425|Coverage・停止時退避あり・事前検査|L|検証|
|`SJNet3_PointNet_stepE1c_raw_cp_basic3_preflight`|0.425|Basic CP 最大3・事前検査|下位1件|検証|
|`SJNet3_48`|0.314|従来実験|V|TB、ログ、設定、used_files.txt|
|`SJNet3_step4.5_v2`|0.314|従来実験|V|TB、ログ、設定、used_files.txt|
|`Im_100_train`|0.191|従来実験|V|TB、ログ、設定|
|`SJNet3_PointNet_stepE1d_raw_cp_paper3_preflight`|0.005|論文条件CP 最大3・事前検査|なし|検証|

### `log_old/`

|直下フォルダ|GiB|用途|重み|主な記録|
|---|---:|---|---|---|
|`SJNet3_step4.5`|0.313|旧モデル|V|TB、ログ、設定、used_files.txt|
|`SJNet3_step4.5_resume`|0.313|旧モデル・再開分|V|TB、ログ、設定、used_files.txt|
|`SJNetl3_step3.5_offcp_ft`|0.309|旧モデル・CPなし微調整|V|TB、ログ、設定、used_files.txt|
|`SJNetl3_step4.5_v2`|0.309|旧モデル|V|TB、ログ、設定、used_files.txt|
|`SJNetl3_step3.5`|0.309|旧モデル|V|TB、ログ、設定、used_files.txt|
|`SJNetl3_step4.5`|0.309|旧モデル|V|TB、ログ、設定、used_files.txt|
|`SJNetl3_Step2`|0.309|旧モデル|V|なし|
|`SJNetl3_step2`|0.309|旧モデル|V|なし|
|`SJNetl3_step1.5`|0.309|旧モデル|V|なし|
|`Polar_256_8ch`|0.177|旧モデル|V|なし|
|`SJNetl2`|0.166|旧モデル|V|なし|
|`SJNet3`|0.156|旧モデル|V|なし|
|`SJNetl`|0.152|旧モデル|V|なし|
|`SJNetl3`|0.152|旧モデル|V|TB、ログ、設定、used_files.txt|

### `log_pointnet/`

|直下フォルダ|GiB|用途|重み|主な記録|
|---|---:|---|---|---|
|`SJNet3_PointNet_stepD5_shared_soft_alpha_scratch_cp0`|1.485|共有重み二段推論|V・初期・L・下位1件|学習ログ、履歴、設定、error.json|
|`SJNet3_PointNet_stepD4_soft_teacher_student_cp0_lr1e4`|1.070|Teacher–Student|V・epoch0_baseline.path・inference_package.path・L|結果、学習ログ、履歴、設定|
|`SJNet3_PointNet_stepE1b_raw_cp_on`|0.971|高度Raw CP|V・初期・L|IoU、結果、学習ログ、履歴、設定、used_files.txt|
|`SJNet3_PointNet_stepE1a_raw_matched_cp0`|0.971|Raw CPなし|V・初期・L|IoU、結果、学習ログ、履歴、設定、used_files.txt|
|`SJNet3_PointNet_stepE0c_database_training_setup`|0.905|DB・学習準備|下位2件|検証|
|`SJNet3_PointNet_stepC4_local3_spatial_alpha_gated_lr2e3_bs3`|0.843|空間別α|V・L|TB、ログ、設定、used_files.txt|
|`SJNet3_PointNet_stepC3_local3_alpha_gated_lr2e3_bs3`|0.843|Local3・α拡張|V・L|TB、ログ、設定、used_files.txt|
|`SJNet3_PointNet_stepC2_local3_gated_lr2e3_bs3`|0.843|Local3・α評価の元|V・L|TB、ログ、設定、used_files.txt|
|`SJNet3_PointNet_stepC1b_gated_lr2e3_bs3`|0.842|Gated学習条件調整|V・L|TB、ログ、設定、used_files.txt|
|`SJNet3_PointNet_stepC1_gated70_bs3`|0.842|Gated融合|V・L|TB、ログ、設定、used_files.txt|
|`SJNet3_PointNet_stepC_offcp_bs3`|0.735|初期Hybrid|V・L|TB、ログ、設定、used_files.txt|
|`SJNet3_PointNet_stepE0b_raw_copy_paste_integrity`|0.351|Raw CP診断|なし|検証、feature_consistency.json|
|`SJNet3_PointNet_stepC_offcp_bs3_before_resume_20260916_173743`|0.314|初期Hybrid・再開前退避|V|TB、ログ、設定、used_files.txt|
|`SJNet3_PointNet_stepC_offcp_bs2`|0.314|初期Hybrid|V|TB、ログ、設定、used_files.txt|
|`SJNet3_PointNet_stepC`|0.314|従来実験|V|TB、ログ、設定、used_files.txt|
|`SJNet3_PointNet_stepE0b_raw_copy_paste_cpu_reference_diagnostic`|0.238|Raw CP診断|なし|検証、feature_consistency.json|
|`SJNet3_PointNet_stepE0b_raw_copy_paste_atomic_sum_diagnostic`|0.112|Raw CP診断|なし|検証、feature_consistency.json|
|`SJNet3_PointNet_stepE0b_raw_copy_paste_probe2`|0.084|Raw CP診断|なし|検証、feature_consistency.json|
|`SJNet3_PointNet_stepE0b_raw_copy_paste_probe`|0.063|Raw CP診断|なし|検証、feature_consistency.json|
|`SJNet3_PointNet_stepD2_class_fixed_alpha`|0.011|クラス別α Hard/Soft|なし|ログ、結果、検証、設定、per_class_iou.csv|
|`SJNet3_PointNet_stepE0_copy_paste_integrity`|0.006|CP整合性|なし|検証、feature_consistency.json|
|`SJNet3_PointNet_stepE0_copy_paste_integrity_run1`|0.006|CP整合性|なし|検証、feature_consistency.json|
|`SJNet3_PointNet_stepD1b_high_alpha_sensitivity`|0.002|高α感度|なし|ログ、結果、検証、設定、per_class_iou.csv|
|`SJNet3_PointNet_stepD1_fixed_alpha_sensitivity`|0.002|固定α感度|なし|ログ、結果、設定、per_class_iou.csv|
|`SJNet3_PointNet_stepD4_soft_teacher_student_cp0_lr1e4_preflight_benchmark_20261019`|0.001|Teacher–Student・事前検査|なし|学習ログ、設定|
|`SJNet3_PointNet_stepE0_copy_paste_integrity_initial_probe`|0.001|CP整合性|なし|feature_consistency.json|
|`StepD1_preflight_20261014`|0.001|固定α感度・事前検査|なし|ログ、結果、設定|
|`StepC4_preflight_20261012`|&lt;0.001|空間別α・事前検査|なし|protected_files.sha256、trainer_StableLR_before_C4.py|
|`StepC3_preflight_20261009`|&lt;0.001|Local3・α拡張・事前検査|なし|trainer_StableLR_before_C3.py、protected_files.sha256|
|`StepC2_preflight_20261007`|&lt;0.001|Local3・α評価の元・事前検査|なし|protected_files_before.sha256、trainer_StableLR_before_C2.py|
|`SJNet3_PointNet_stepE0_copy_paste_integrity_unit_probe`|&lt;0.001|CP整合性|なし|dataset_pipeline_audit.md、execution_log.txt|
|`SJNet3_PointNet_stepD4_soft_teacher_student_cp0_lr1e4_preflight_devicefix_20261019`|&lt;0.001|Teacher–Student・事前検査|なし|学習ログ、error.json|
|`StepC1b_preflight_20261005`|&lt;0.001|Gated学習条件調整・事前検査|なし|report.json、protected_files.sha256|
|`SJNet3_PointNet_stepD4_soft_teacher_student_cp0_lr1e4_preflight_uncapped_20261019`|&lt;0.001|Teacher–Student・事前検査|なし|学習ログ|
|`SJNet3_PointNet_stepD2_setup_checks_20261019`|&lt;0.001|クラス別α Hard/Soft・事前検査|なし|検証|
