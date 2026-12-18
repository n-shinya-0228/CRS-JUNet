"""Re-use the November 27 validation path, without the training writer."""
import csv
import json
import os
from pathlib import Path
import sys
import time

import torch
import yaml

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
RUN = ROOT / "hirobe/SphericalBEVFusion_NoCopyPaste_bs2_1127"
sys.path.insert(0, str(RUN / "provenance"))
from spherical_bev_fusion.trainer import Trainer, SphericalBEVFusion, ParserBEVSphere

GROUPS = {"Small7": [2,3,6,7,8,18,19], "CP9": [2,3,4,5,6,7,8,18,19], "CP5": [2,3,4,5,6]}
NAMES = "car bicycle motorcycle truck other-vehicle person bicyclist motorcyclist road parking sidewalk other-ground building fence vegetation trunk terrain pole traffic-sign".split()


def scores(m):
    return {"mIoU": m["miou"], **{
        k: sum(m["class_iou"][i-1] for i in ids)/len(ids)
        for k, ids in GROUPS.items()}, "Accuracy": m["accuracy"]}


def table(name, rows):
    with (OUT/name).open("x", newline="") as f:
        csv.writer(f).writerows(rows)


def report(m, source):
    lines = ["# SphericalBEVFusion（11月27日版）評価結果", "", source,
             "使用重み：" + str(RUN.relative_to(ROOT)/"best_val.path") + "（Epoch 99、内部98、通常重み）。",
             "SemanticKITTI Seq.08、4,071スキャン。0 < 水平距離 < 51.2 m、512×512の極座標BEVセル単位。公式点単位ではありません。",
             "高さは入力に使用しますが、予測後の高さ補正は元からありません。ON条件は追加せず、改善・悪化や補正による変化量は該当なしです。",
             "", "|指標・クラス|ON|OFF (%)|差 (pp)|", "|---|---:|---:|---:|"]
    for k,v in [*scores(m).items(), *zip(NAMES,m["class_iou"])]:
        lines.append(f"|{k}|対象外|{100*v:.4f}|対象外|")
    lines += ["", "グループは各クラスIoUの等重み平均。Learning ID: " + str(GROUPS),
              "car・roadは90%超ですが、二輪車とpersonの認識に課題があります。motorcyclistのIoU 0%を高さ補正の影響とは解釈できません。",
              "教師0は除外。正解が有効なセルでの予測0は誤りに含みます。"]
    return "\n".join(lines)+"\n"


def save(cm, metrics, old, elapsed, peak):
    matrix = cm.tolist()
    table("confusion_matrix_off.csv", [["GT / Pred", *range(20)]] +
          [[i,*row] for i,row in enumerate(matrix)])
    rows = [["id","class","ON_pct","OFF_pct","delta_pp","GT","pred","TP","recall_pct","precision_pct"]]
    for i,name in enumerate(NAMES,1):
        gt, pred, tp = sum(matrix[i]), sum(r[i] for r in matrix), matrix[i][i]
        assert abs(metrics["class_iou"][i-1]-tp/max(1,gt+pred-tp)) < 1e-6
        rows.append([i,name,"N/A",100*metrics["class_iou"][i-1],"N/A",gt,pred,tp,
                     100*tp/gt if gt else "N/A",100*tp/pred if pred else "N/A"])
    table("per_class_iou.csv", rows)
    table("metrics_comparison.csv", [["metric","ON_pct","OFF_pct","delta_pp","previous_OFF_pct"]] +
          [[k,"N/A",100*v,"N/A",100*scores(old)[k]] for k,v in scores(metrics).items()])
    delta = 100*(metrics["miou"]-old["miou"])
    worst = max(abs(x-y)*100 for x,y in zip(metrics["class_iou"],old["class_iou"]))
    note = f"全件再評価。保存値との差：mIoU {delta:+.8f} pp、クラス別最大絶対差 {worst:.8f} pp、Accuracy {100*(metrics['accuracy']-old['accuracy']):+.8f} pp。"
    if worst or delta or metrics["accuracy"] != old["accuracy"]:
        note += "不一致あり。GPU数値演算の差やデータ版の違いは未確認。"
    summary = report(metrics,note)
    (OUT/"junior_evaluation_summary.md").write_text(summary)
    (OUT/"evaluation_report.md").write_text(summary+"\n"+(OUT/"method.md").read_text())
    result = dict(scans=4071, epoch=99, off=metrics, groups=scores(metrics), previous=old,
                  elapsed_seconds=elapsed, peak_MiB=peak, confusion_gt_pred=matrix)
    with (OUT/"WORK_STATUS.md").open("a") as f:
        f.write(f"\n全件集計済み {scores(metrics)}。{note} GPU解放はプロセス終了後に要確認。\n")
    (OUT/"evaluation_results.json").write_text(json.dumps(result,indent=2))
    print("DONE",note,scores(metrics))


@torch.inference_mode()
def main(gpu):
    torch.set_num_threads(1)
    arch,data = [yaml.safe_load((RUN/f).read_text()) for f in ("arch_cfg.yaml","data_cfg.yaml")]
    state = torch.load(RUN/"best_val.path", map_location="cpu", mmap=True, weights_only=True)
    old = state["metrics"]
    history = list(map(json.loads,(RUN/"metrics.jsonl").read_text().splitlines()))
    assert state["epoch"] == 98 and history[98]["valid"] == old
    assert old["miou"] == max(r["valid"]["miou"] for r in history)
    assert not arch["dataset"].get("validation_cache",{}).get("enabled")
    parser = ParserBEVSphere(str(ROOT/"SemanticKitti"),data,arch)
    ds = parser.valid_dataset
    assert len(ds)==4071 and not ds.training and not ds.copy_paste
    assert all(p.parent.parent.name=="08" for p in ds.files)
    t = Trainer.__new__(Trainer)
    t.device = torch.device("cuda" if gpu else "cpu")
    t.nclasses = parser.get_n_classes()
    assert t.nclasses == 20
    t.bev_shared = False
    t.model = SphericalBEVFusion(nclasses=20)
    t.model.load_state_dict(state["model"],strict=True)
    t.model.eval().to(t.device)
    cm = torch.zeros((20,20),dtype=torch.long,device=t.device)
    print("PID",os.getpid(),"previous",scores(old))
    if not gpu:
        t._update_confusion(cm,torch.tensor([2,0,2]),torch.tensor([2,2,0]))
        assert t._metrics(cm)["class_iou"][1]==0.5 and cm.sum()==2
        print("CPU PASS",ds.files[0],ds[0]["bev"].shape)
        (OUT/"junior_evaluation_summary.md").write_text(report(old,"速報：保存済みValidation値から集計。"))
        return
    assert not (OUT/"confusion_matrix_off.csv").exists()
    start = time.monotonic()
    n = 0
    for b,raw in enumerate(parser.validloader,1):
        batch = t._move_batch(raw)
        logits = t.model(*(batch[k] for k in ("bev","sphere","bev_to_sphere","bev_to_sphere_valid")))["bev_logits"]
        assert torch.isfinite(logits).all()
        t._update_confusion(cm,logits.argmax(1),batch["bev_labels"])
        n += len(logits)
        if b in (1,10) or b%250==0 or n==4071:
            print(n,"scans",logits.shape,round(n/(time.monotonic()-start),2),"scans/s",
                  torch.cuda.max_memory_allocated()/2**20,"MiB peak")
    assert n==4071 and cm.sum()>0
    save(cm.cpu(),t._metrics(cm),old,time.monotonic()-start,torch.cuda.max_memory_allocated()/2**20)


if __name__=="__main__":
    assert sys.argv[1:] in (["--gpu"],["--cpu"])
    main(sys.argv[1]=="--gpu")
