"""Write matched epoch 30/35/40 comparisons. Never modify the trainer or its checkpoints."""
import argparse
import json
import os
import time
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--follow-pid",type=int)
    args=p.parse_args()
    logs=Path("logs")
    run=logs/"SJNet3_PointNet_stepE1g_partial_regen_aux_decay"
    previous=logs/"SJNet3_PointNet_stepE1f_raw_cp_100epochs_coverage"/"stop_20261208_epoch44_batch4612"
    baseline={r["epoch"]:r for r in json.loads((previous/"training_history.json").read_text())}
    keys=("miou","miou_cp9","miou_small7","accuracy")
    while True:
        file=run/"training_history.json"
        history=json.loads(file.read_text()) if file.is_file() else []
        for epoch in (30,35,40):
            dest=run/f"review_epoch_{epoch}.json"
            if dest.exists() or not history or history[-1]["epoch"]<epoch: continue
            window=[r for r in history if epoch-5<=r["epoch"]<=epoch]
            rows=[]
            for r in window:
                ref=baseline[r["epoch"]]
                rows.append(dict(epoch=r["epoch"],e1f={k:ref[k] for k in keys},
                                 e1g={k:r[k] for k in keys},delta={k:r[k]-ref[k] for k in keys},
                                 e1g_train_fixed=r["training_components"]["fixed_weight_total"],
                                 e1g_val_fixed=r["validation_components"]["fixed_weight_total"],
                                 e1g_train_main=r["training_components"]["main_focal"],
                                 e1g_val_main=r["validation_components"]["main_focal"]))
            tmp=dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(epoch_zero_based=epoch,rows=rows),indent=2,allow_nan=False))
            tmp.replace(dest)
        if not args.follow_pid or (run/"review_epoch_40.json").exists(): return
        try: os.kill(args.follow_pid,0)
        except ProcessLookupError: return
        time.sleep(120)


if __name__=="__main__":
    main()
