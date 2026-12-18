# H.0d 結果集計 暫定

2026-12-14T14:13:31+09:00。10/11 経路合格。合格: 8ch, E.1a, E.1c, E.1e, E.1g, E.1f, E.1b, E.1d, D2_Hard, D2_Soft。未完・要確認: C.2。
正式ログとJSONから混同行列・遷移・各指標・A再現を検算。RIDER_HEIGHT_POSTPROCESS_REPORT.md、6 CSV、confusion_matrices/ を出力。
再集計はリポジトリ直下から python3 -B analysis/rider_height_postprocess_ablation/summarize_h0d.py 。tmux h0d_summary の --wait は正式結果確定ごと・H.0c終了時に集計（runs/h0c_20261214/summary.log）。追加推論なし。
次工程：H.0c終了後に再集計し、checkpoint_reproduction.csv の未完・reviewを確認。既存の評価・学習設定は未変更。

# H.0c 実データSmoke合格・正式評価開始

2026-12-14 12:40:31 JST 開始。tmux h0c_20261214、起動PID 8984、初回E.1e PID 8986。
E.1e best EMA epoch 14、3/4071、入力 (3,24,512,512)、初回バッチ正常、PyTorch peak allocated 10507.6 MiB。全量の再現性・効果量はまだ未確定。

- 学習プロセスなし。RTX 5060 Ti 16311 MiB、正式開始直前1044 MiB使用・GPU 0%。WSL空き650 GiB、C空き36 GiB。
- evaluate.py にSmoke時の旧補正関数・iouEval照合と初回バッチ診断を追加。CPU再検査10/10合格（12.357秒）、9 checkpoint SHA・epoch・strict load、4071件のキャッシュ照合済み。
- runs/h0c_20261214/smoke.log：08/000000～000002、全11経路とD.2中間出力でeval・有限値・出力(3,20,512,512)、同じlogitsから高さch0×5+1、閾値厳密に−0.8未満。A予測・混同行列一致、全条件のセル変換・集計検算合格。最大10219.5 MiB。再実行で11件全てReused。limit=3と正式limit=0は別の識別子。
- launch_h0c.py がE.1e → E.1c → E.1a → 8ch → C.2 → E.1g（best epoch 28）→ E.1f → E.1b → E.1d → D2_Hard/Soft（Stage 1共用）を順次実行。runs/h0c_20261214/full.log にコマンド・PID・SHA・進捗・エラー・結果パスを追記。設定 evaluation_config.json、台帳 checkpoint_manifest.json、結果 results/<識別子>/<経路>.json。
- AのmIoU・Accuracy・各IoUは原則0.01ポイント以内。8ch/C.2の丸め済みクラス別のみ小数3桁の半単位＋数値余裕（0.050001ポイント）。review/HOLDは保留して独立経路を続行。D.2はStage 1も確認。終了後に各JSONのchecks/statusを確認する。

リポジトリ直下の実行コマンド。中断時はセッション・子プロセス終了とGPU空きを確認し、最後の行だけ再実行。--resumeで一致する完了済み結果をスキップ、未完のモデルは先頭から。reviewは要調査。

```bash
.venv/bin/python -Bu analysis/rider_height_postprocess_ablation/launch_h0c.py smoke
tmux new-session -d -s h0c_20261214 -c /home/ns/CRS-JUNet ".venv/bin/python -Bu analysis/rider_height_postprocess_ablation/launch_h0c.py full"
```

# H.0b 実装・CPUテスト完了

2026-12-14 JST。次工程は承認後のGPU smoke。正式な条件Aの再現・B/C/Dの効果量は未確認。GPUを使った計算・新規学習・学習停止・キャッシュ生成なし。

- 新規 evaluate.py、evaluation_config.json、test_cpu.py、cpu_tests.txt、README.md。WORK_STATUS.mdはこの節を追加。H.0aの台帳・計画・報告は変更なし。
- 9件のbest EMA、11経路。最終logits共用で4条件、D.2は未補正の共通Stage 1から分岐。20×20の生混同行列と低いセルの集計から書換えを検算し、既存iouEvalで評価。識別子＋checksum付き経路別保存、完了分を再利用可能。
- CPU 10/10 PASS（cpu_tests.txt）。全9ファイルのSHA256・epoch・モデルstrict load、全scanのcacheメタデータ・順序、08の3枚で8chとHybridのhand/mask/GT/paste一致。旧補正関数との一致、閾値・独立性、Ignore・各群・変更件数、再利用拒否、D.2 forward回数と保存混同行列の再集計を検証。
- 実EMAを使ったCPU経路テストは08/000000の半径方向先頭64行×512列、8ch/C.2/E.1g/D.2。全量の精度推定ではない。現時点で追加の高負荷監査が必要な矛盾なし。旧8ch当日環境の完全再現とGPU数値差は次工程でAを照合して判断。reviewなら当該結果は保留し、解消しない経路差はAstra High監査へ。
- リポジトリ直下で使用するコマンド（GPUの2件は未実行）：

```bash
# CPU tests
env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B analysis/rider_height_postprocess_ablation/test_cpu.py

# GPU smoke: first batch only
.venv/bin/python -Bu analysis/rider_height_postprocess_ablation/evaluate.py --device cuda --smoke --resume

# Full validation: 9 checkpoints, 11 routes
.venv/bin/python -Bu analysis/rider_height_postprocess_ablation/evaluate.py --device cuda --resume
```

---

# H.0a 引き継ぎ
2026-12-14 JST。事前調査完了。**評価コード未実装、補正ON再現・OFF比較は未実行**。追加指示までここで終了。

## 開始時
- /home/ns/CRS-JUNet、lab_desk、6e01e6463e6c13a9381eafacfddadee569a65b01。開始時 git status --short --branch は追跡・未追跡の変更なし。
- ホスト側で学習中のPython/torchrun該当なし。RTX 5060 Ti 0%、1,003/16,311 MiB。WSL空き650 GiB、Windows C:空き36 GiB（df -h）。GPUは状態照会のみ。
- logs/SJNet3_PointNet_stepE1g_partial_regen_aux_decay/results.json は interrupted、epoch54 next_batch3338。完了検証epoch53は48.7611%、bestはepoch28の49.4951%。停止、再開、学習、データ変更なし。
- 既存 analysis/accuracy_improvement_audit の8ch・C.2集計、ソース証跡を利用。E系は最新の保存履歴・bestを確認。読取日時はcheckpoint_manifest.json内のJST ISO形式（各ファイル個別）。9件のファイルハッシュを新規算出。書込み中のファイルなし。CPUで設定・重みの同一性とcacheメタデータのみを確認、モデルのforwardなし。

## 次工程 H.0b（要指示）
1. [調査報告](historical_evaluation_audit.md)、[重み台帳](checkpoint_manifest.json)、[評価計画](evaluation_plan.json) を参照。実行前に再度プロセス・容量・ハッシュを照合。旧8chは欠落Dataset依存を避け、歴史版のcache読込・正規化・順序を検証する。既存コードへ書き戻さない。
2. 9 checkpoint / 11経路 / 4条件。通常モデルは各batchの同じlogitsを4条件で共有。C.2とD.2は同じ重みだが別のα経路。D.2 Hard/Softはraw Stage 1を共有し、最終予測のみ操作。8ch単独Testスクリプトの点補完を流用しない。
3. まずAを照合。mIoU絶対差≤0.0001（0.01ポイント）は既存D.1を参考とした判定案。他指標とscan集合も照合し、差異があれば原因調査まで当該経路の結論を保留。B/C/Dの改善幅は現状不明。
4. 次工程でも既存runやcacheとは別の出力先を使用。今ある4ファイルは調査記録であり評価結果ではない。
