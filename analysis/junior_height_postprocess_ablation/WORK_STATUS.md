# 2026-12-18 JST 後輩モデル評価

最終状態：完了（4,071件、66.86秒、60.96件/秒、ピーク913 MiB）。19クラス・mIoU・Accuracy完全一致。終了後GPU使用599 MiB、空き15452 MiB、使用率0%。E.1i停止・E.1j解除を維持。

CPU PASS: snapshot・通常重みstrict・履歴一致、実08の先頭、GT0無視/予測0のFN。保存値OFF %: mIoU 45.8697、Small7 29.3433、CP9 28.6429、CP5 26.7741、Accuracy 89.9518。ONは存在しない。
13:55頃 独立tmux junior_height_off PID 1149606、20スキャン時点16.6 scans/s、ピーク913 MiB。全件結果確定は evaluation_results.json（4071件）と evaluation.log のDONEで確認。終了後 nvidia-smi で解放を確認。
```bash
tmux new-session -d -s junior_height_off -c /home/ns/CRS-JUNet "exec .venv/bin/python -Bu analysis/junior_height_postprocess_ablation/evaluate.py --gpu >> analysis/junior_height_postprocess_ablation/evaluation.log 2>&1"
tail analysis/junior_height_postprocess_ablation/evaluation.log
```
上記起動コマンドは記録用。再実行しない。

## E.1i 安全停止済み、再開未実施
e1i_optimized PID 1140155、13:53:09 epoch12 batch4000 update_ok。停止前定期保存13:35:53 next_batch3001 累積176950物体。SIGINT後13:54:44 batch4092完了、Loss .3121、13:54:45 interrupted。
logs/SJNet3_PointNet_stepE1i_optimized_regularization/latest.path をCPU検査。next_epoch=12 next_batch=4093。model/model_train/model_ema、optim step80605、scheduler、LR .0019435952541914543、AMP scale65536、RNG、CP部分12279スキャン、Coverage累積179329物体と実験ID・入力整合・比較終了20を確認。tmux終了、GPU14273→596 MiB、計算PIDなしを確認後に評価開始。

## 次回承認後のみ（今回は実行しない）
評価完了・GPU解放・既存プロセスなしとlatest一致を確認後：
```bash
tmux new-session -d -s e1i_optimized -c /home/ns/CRS-JUNet "exec .venv/bin/python -Bu train_pointnet_e1i.py --resume >> logs/SJNet3_PointNet_stepE1i_optimized_regularization/console.log 2>&1"
tail -1 logs/SJNet3_PointNet_stepE1i_optimized_regularization/amp_events.jsonl
```
新PIDでupdate_ok、正常復元・有限Loss確認後のみE.1jを復旧する。旧e1j_auto_start PID1142361、13:53:57 cancel要求、13:54:26 cancelled、プロセス消失。正式起動なし。armは旧stateとcancelがあると拒否。scripts/run_e1j_after_e1i.py のtargetは新update_okからPID照合。次回は旧監視・E.1jプロセスなし、正式ログ・claim・重みなし、旧状態・pinsと検証結果不変を確認し、両ロック下で旧記録を保存退避する。ロックは削除しない。下記各操作は成功を確認しながら個別に実行、失敗時中止。
```bash
.venv/bin/python -B -c '
from scripts import run_e1j_after_e1i as q
j=q.J
with q.lock(j/"auto_launch.lock"), q.lock(j/"auto_launch.control"):
    s=q.read(j/q.STATE)
    assert s["status"]=="cancelled" and s["watcher"]==1142361
    assert not q.proc(1142361) and not (j/"auto_launch.claim").exists()
    assert (j/"auto_launch.cancel").exists() and not list(j.glob("*.path"))
    assert q.target()[0]["pid"]!=1140155
    dest=j/"cancelled_20261218_135426"
    dest.mkdir()
    for name in (q.STATE,"auto_launch.cancel"):
        (j/name).rename(dest/name)'
tmux new-session -d -s e1j_auto_start -c /home/ns/CRS-JUNet "exec .venv/bin/python -Bu scripts/run_e1j_after_e1i.py arm >> logs/SJNet3_PointNet_stepE1j_cp_restore/auto_console.log 2>&1"
```
再設定後はwaitingと新PIDを照合。今回は再開・再設定とも禁止。

全件集計済み {'mIoU': 0.45869678258895874, 'Small7': 0.29343301909310476, 'CP9': 0.28642884062396157, 'CP5': 0.2677410334348679, 'Accuracy': 0.8995184898376465}。全件再評価。保存値との差：mIoU +0.00000000 pp、クラス別最大絶対差 0.00000000 pp、Accuracy +0.00000000 pp。 GPU解放はプロセス終了後に要確認。
