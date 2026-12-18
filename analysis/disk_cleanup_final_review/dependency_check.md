# 依存確認（2026-12-18 JST）

## 追跡した経路

前回の disk_cleanup_audit の容量表・候補・保護表・プランと checkpoint_inventory の実験、設定、履歴、再利用、重み台帳を基準にした。logs、log_old、log_pointnet、hirobe の保存済みPython、YAML、used_files、現行コードとH.0経路を照合。キーワード検索だけでなく、次の生成・読込分岐を確認した。未保存の実行引数、別PC、外部プログラム、全過去版の再実行までは保証しない。

|経路|入力と判断根拠|
|---|---|
|E.1i/j|training_config.yaml間の差はCP 0.25/0.50。verificationの入力ハッシュを現物照合。train_pointnet_e1h.py:52–63,101–106,153でE.1gの検証済み生成先・spec・complete・元スキャンの情報を照合して再利用。iの再開は正式latest、jのScratchはsmoke_passの検証情報であり他実験のlatestはロードしない。|
|Raw CP・特徴|lib/dataset/SemanticKitti_PointNet_RawCopyPaste_E1.py:27–45は学習系列velodyneからread_train_scanで点群・ラベルを取得。CP用DBはe0cとe1e_new4。lib/utils/partial_regen_e1g.py:49–71の再生成入力もraw・labels・encoder・mapping。generate_point_features.py:568はvelodyneを列挙。1pastを読む分岐なし。|
|Validation・C/D/E|lib/trainer/trainer_PointNet_RawCopyPaste_E1.py:22,89はCachedValidation、lib/dataset/Parser_PointNet.py:6→SemanticKitti_PointNet.py:37,65はpolar_512_prlbとpointnet_16ch。analysis/rider_height_postprocess_ablation/evaluate.py:149–191も08の同じ入力を使用。D.1/2・D.4教師はC.2 Bestを保護。D.5はScratch。旧スクリプトには移設前のlogs指定あり、現物はlog_pointnet。|
|8ch|H.0のHandOnlyは08/polar_512_prlbを直接読込。SemanticKitti_step4_5.pyの近傍ラベルも同フォルダ。旧Parser.pyのPolar9参照ファイルは現行lib/datasetに見当たらず、全旧学習の復元可能性は未確定。1pastの利用根拠とはしない。|
|後輩|11月27日版provenance/spherical_bev_fusion/dataset.py:16,76–104はvelodyneとlabelsを読む。学習時のみ拡張。再評価は完了済み。|
|提出・評価|infer_bev_512_8ch.py:43,56–62,150は指定重み＋velodyneが入力、sequences/XX/predictionsが出力。infer.pyも出力先を作成する。4組を入力とする固定参照は未検出。evaluate_iou.py、evaluate_biou.pyや可視化で展開先を引数指定する場合は再展開が必要。全モデルの提出動作自体は未検証。|

## 1pastを個別承認にする理由

00〜10計23,201件。各系列でnpzと.bin/.labelのstem集合、元ファイル非空、点数対応（binバイト数=labelの4倍）、poses.txtの12列/行と行数を確認。各件数はmanifest参照。元の全点の内容一致や姿勢精度までは未検証。lib/dataset/SemanticKitti_Polar_cp2.py:56–57,142–164は2past指定で存在時に読込、なければ生点から計算。Pola_cp1も過去2枚。prepare_multiframe_cache.py:32–40,78–125の生成数指定は変更可能だが既定2、1past用には1が必要。過去点の30%をnp.random.choiceで抽出するため当時の抽出点は復元保証なし。旧1past実験を再現するなら保持。11以降は候補外。

## 重みの参照・証跡

- train_pointnet_e1g.py:22–37はE.1f退避セットの設定・source・AMP復旧ファイルと正式metadataを照合する。B034は退避latest単体だけ。通常版と同一SHAでも通常版が将来更新されれば停止時の複製を失う。保管を優先。
- verify_pointnet_e1e.py:27–29,109,175はcompare_pointnet_paper_e1d.pyのNAMES（E.1a〜d）からlatestをハッシュする。B029〜032を外すと当時の保護確認はそのまま実行できない。通常のE.1i/j学習の入力とは別。
- D.5 trainerのresume_smoke、verify_raw_copy_paste_e0c.py:256–265、verify_basic_raw_copy_paste_e1c.py:168、verify_pointnet_e1e.py:169、verify_pointnet_e1f.py:111、verify_pointnet_e1g.py:176,189の保存/再ロードは検証内。正式resumeは各runのlatestを使用し、検証JSON等は必ず残す。E.1gのchecks内の失敗・途中分を含め検証現物の再利用予定は未確定。
- 現行世代：logs/SJNet3_PointNet_stepE1g_partial_regen_aux_decay/cache_generations/20261209_155154/0d916e87e03940e349eca17b4184a28fba0492b58e8334bcb92346228cebcaa9。旧feature_cacheと5,347件の共有あり（前回照合）。両方とも全体を保護。i/jのWORK_STATUS上の稼働・waitingは過去の記録。最新results、auto_launch_state、後輩の引継ぎ、プロセス確認を優先。
