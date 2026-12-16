"""Validate E-PN.1e confusion matrices and publish fixed-alpha ablation tables."""
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from evaluate_epn1e_alpha import ALPHA_TABLE, CLASS_NAMES, CP5, CP9, MODES, OLD, OUT, SMALL_CLASSES
from report_c2_pnonly_classalpha import table


def write_csv(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def ratios(n,d):
    return [float(t/k) if k else None for t,k in zip(n,d)]


def verify_class_metrics(r):
    a = np.array(r["pred_by_gt"],dtype=np.int64)
    a[0,:] = 0
    a[:,0] = 0
    tp = a.diagonal()
    pred,gt = a.sum(1),a.sum(0)
    iou = tp/np.maximum(pred+gt-tp,1)
    np.testing.assert_allclose(r["class_iou"],iou,atol=1e-13,rtol=0)
    for k,expected in (("accuracy",tp.sum()/gt.sum()),("miou",iou[1:].mean()),
            ("small_miou",iou[SMALL_CLASSES].mean()),("cp5_miou",iou[CP5].mean()),("cp9_miou",iou[CP9].mean())):
        np.testing.assert_allclose(r[k],expected,atol=1e-13,rtol=0)
    return ratios(tp,pred),ratios(tp,gt)


def history():
    # Read the published Markdown numbers as well as the unrounded native CSV.
    published = (OLD/"C2_PNONLY_ALPHA_REPORT.md").read_text().splitlines()
    with (OLD/"evaluation_summary.csv").open() as f:
        exact = {r["mode"]:100*float(r["miou"]) for r in csv.DictReader(f)}
    for m in MODES:
        cells = next(line for line in published if line.startswith("| "+m+" |")).split("|")
        if abs(exact[m]-float(cells[2]))>.000051:
            raise ValueError("Archived C.2 results and Markdown disagree")
    return exact


def report(folder,result):
    modes,obs,meta = result["modes"],result["observed"],result["meta"]
    gate = json.loads((folder/"baseline_gate.json").read_text())
    if not gate["passed"] or abs(result["delta_pp"]["miou"])>.01:
        raise ValueError("No matched baseline")
    cls,delta,assign,times,summary = [],[],[],[],[]
    base,stage = modes[MODES[0]],modes[MODES[1]]
    gt_totals = np.asarray(base["pred_by_gt"]).sum(axis=0)
    for m in MODES:
        r = modes[m]
        mat = np.asarray(r["pred_by_gt"])
        if (mat.shape!=(20,20) or mat.sum()!=4071*512**2 or r["frame_sha256"]!=base["frame_sha256"]
                or r["frames"]!=4071):
            raise ValueError("Incomplete or inconsistent frames")
        np.testing.assert_array_equal(mat.sum(0),gt_totals)
        precision,recall = verify_class_metrics(r)
        write_csv(folder/f"confusion_{m}.csv",[
            dict(predicted=n,**dict(zip(CLASS_NAMES,values))) for n,values in zip(CLASS_NAMES,mat)])
        for c,name in enumerate(CLASS_NAMES[1:],1):
            cls.append(dict(mode=m,id=c,name=name,iou=r["class_iou"][c],precision=precision[c],recall=recall[c]))
        summary.append(dict(mode=m,scans=r["frames"],**{k:r[k] for k in
                    ("miou","accuracy","small_miou","cp5_miou","cp9_miou","seconds_per_scan")},
                    delta_vs_global10_pp=100*(r["miou"]-base["miou"]),
                    delta_vs_global12_pp=100*(r["miou"]-stage["miou"])))
        times.append(dict(mode=m,forwards_per_scan=1 if m in MODES[:2] else 2,
                forwards_shared_across_methods=False,scans=r["frames"],**{k:r[k] for k in
                ("forward_seconds","seconds_per_scan","validation_wall_s","peak_allocated_GiB","peak_reserved_GiB")}))
    verify_class_metrics(stage["raw_stage1"])
    nobs = sum(r["observed"] for r in obs["gt_classes"])
    raw_conf = np.asarray(obs["stage1_gt_by_pred"])
    table32 = np.asarray(ALPHA_TABLE,dtype=np.float32).astype(np.float64)
    edges = np.array(result["histogram_edges"])
    bins = []
    fig = Figure(figsize=(8,4.2),layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    distribution = []
    for mode,color in (("Hard","#006d77"),("Soft","#b34b21")):
        counts = np.array(modes[mode]["histogram"])
        d = obs["distribution"][mode]
        if nobs!=counts.sum() or d["observed"]!=nobs or not .6-1e-6<=d["min"]<=d["max"]<=1.6+1e-6:
            raise ValueError("Invalid alpha histogram")
        distribution.append(dict(mode=mode,**d))
        ax.stairs(100*counts/nobs,edges,color=color,label=mode,linewidth=1.6)
        bins.extend(dict(mode=mode,left=lo,right=hi,count=n) for lo,hi,n in zip(edges,edges[1:],counts))
    ax.set(xlabel="Local context alpha (bin width 0.02)",ylabel="Observed cells (%)")
    ax.legend()
    with (folder/"alpha_histogram.png").open("xb") as f:
        fig.savefig(f,dpi=160,format="png")
    for c,r in enumerate(obs["gt_classes"]):
        if r["observed"]:
            np.testing.assert_allclose(raw_conf[c]@table32/r["observed"],r["Hard_mean"],atol=1e-12,rtol=0)
        row = dict(r)
        row["raw_stage1_iou"] = stage["raw_stage1"]["class_iou"][c]
        row["global12_final_iou"] = stage["class_iou"][c]
        dr = dict(id=c,name=CLASS_NAMES[c])
        for m in MODES:
            iou = modes[m]["class_iou"][c]
            for baseline in MODES[:2]:
                dr[f"{m}_minus_{baseline}_pp"] = 100*(iou-modes[baseline]["class_iou"][c])
            if m in MODES[2:]:
                row[m+"_final_iou"] = iou
                row[m+"_minus_raw_stage1_pp"] = 100*(iou-row["raw_stage1_iou"])
                row[m+"_minus_final_global12_pp"] = dr[f"{m}_minus_Global1.2_pp"]
        assign.append(row)
        if c:
            delta.append(dr)
    for filename,records in (("evaluation_summary",summary),("inference_timing",times),("classwise_iou",cls),
            ("classwise_delta",delta),("alpha_distribution",distribution),("gt_class_alpha",assign),
            ("alpha_histogram_bins",bins)):
        write_csv(folder/(filename+".csv"),records)
    previous = history()
    hybrid = dict(zip(MODES,(50.8253,50.8625,50.9595,50.9705)))
    current = {m:100*r["miou"] for m,r in modes.items()}
    def pct(v):
        return f"{100*v:.4f}"
    def fmt(v):
        return "N/A" if v is None else f"{v:.4f}"
    comparison = table(["方式","mIoU %","Accuracy %","Small %","CP5 %","CP9 %","ms/scan"],[
        [m,*[pct(r[k]) for k in ("miou","accuracy","small_miou","cp5_miou","cp9_miou")],
         f'{1000*r["seconds_per_scan"]:.2f}'] for m,r in modes.items()])
    comparison_old = table(["モデル / 学習条件",*MODES,"Hard − 1.0 pp","Soft − 1.0 pp","Hard − 1.2 pp","Soft − 1.2 pp"],[
        [name,*[f"{v[m]:.4f}" for m in MODES],*[f"{v[m]-v[b]:+.4f}" for b in MODES[:2] for m in MODES[2:]]]
        for name,v in (("C.2 PNOnly CP OFF (過去レポート)",previous),("E-PN.1e PNOnly CP ON (今回)",current),
                       ("研究室 Hybrid CP OFF (提供値)",hybrid))])
    scale_table = table(["GT (観測セル)","目標α","Hard平均","Soft平均","Stage1 raw Recall %",
                    "Global1.2 IoU %","Hard最終IoU %","Soft最終IoU %","Hard − 1.2 pp","Soft − 1.2 pp"],[
        [r["name"],r["target"],fmt(r["Hard_mean"]),fmt(r["Soft_mean"]),fmt(None if r["stage1_recall"] is None
         else 100*r["stage1_recall"]),pct(r["global12_final_iou"]),pct(r["Hard_final_iou"]),pct(r["Soft_final_iou"]),
         f'{r["Hard_minus_final_global12_pp"]:+.4f}',f'{r["Soft_minus_final_global12_pp"]:+.4f}'] for r in assign])
    timing = table(["方式","forward合計 s","全Validation s","最大allocated GiB","最大reserved GiB"],[
        [r["mode"],*[f'{r[k]:.2f}' for k in ("forward_seconds","validation_wall_s","peak_allocated_GiB",
                                            "peak_reserved_GiB")]] for r in times])
    best = max(modes,key=lambda m:modes[m]["miou"])
    small = max(modes,key=lambda m:modes[m]["small_miou"])
    ranked = sorted((r for r in assign if r["id"] in SMALL_CLASSES),key=lambda r:r["Soft_minus_final_global12_pp"])
    text = f"""# E-PN.1e：固定αの推論アブレーション

## 結果

同一EMA・sequence 08の4,071スキャン。全体mIoU最高は **{best} ({pct(modes[best]['miou'])}%)**、Small最高は **{small} ({pct(modes[small]['small_miou'])}%)**。

{comparison}

Global 1.0の保存mIoUは{pct(result['reference']['miou'])}%、再現差は{result['delta_pp']['miou']:+.6f}ポイント（許容0.01）。全件で合格後に他の方式を実行した。Small=ID 2,3,6,7,8,18,19、CP5=2〜6、CP9=2〜8,18,19。

## 過去実験との比較

{comparison_old}

CP ONでSoftをGlobal 1.2に対して使った変化は{current['Soft']-current['Global1.2']:+.4f} pp。CP OFFのPNOnlyは{previous['Soft']-previous['Global1.2']:+.4f} pp、研究室Hybridは{hybrid['Soft']-hybrid['Global1.2']:+.4f} pp。過去C.2値は元レポートとCSVを照合し、研究室値は再測定していない。PNOnlyのOFFはキャッシュを使った学習、ONはraw点群変更後の特徴再生成を含む。研究室はHybrid 24ch・CP OFF、本実験は17ch・Raw CP ON。別々に学習された重み間の絶対差はCPだけの因果効果ではない。単一checkpoint・単一validationであり、小差は一般化性能の証明ではない。

## αの適用とクラス差

{scale_table}

Softの対Global 1.2変化がSmall群で最も大きいのは{ranked[-1]['name']} ({ranked[-1]['Soft_minus_final_global12_pp']:+.4f} pp)、最も小さいのは{ranked[0]['name']} ({ranked[0]['Soft_minus_final_global12_pp']:+.4f} pp)。目標値は予測クラスの表であってGTへの割当ではない。Stage1 Recallは観測セル・補正前。IoUは全評価セルの混同行列に基づく。

観測セル数 {nobs:,}。Hard αの平均/標準偏差は {distribution[0]['mean']:.5f}/{distribution[0]['std']:.5f}、範囲 [{distribution[0]['min']:.5f}, {distribution[0]['max']:.5f}]。Softは {distribution[1]['mean']:.5f}/{distribution[1]['std']:.5f}、範囲 [{distribution[1]['min']:.5f}, {distribution[1]['max']:.5f}]。

![観測セルのαヒストグラム](alpha_histogram.png)

19クラスのIoU・Precision・Recallは [classwise_iou.csv](classwise_iou.csv)、最終IoU差は [classwise_delta.csv](classwise_delta.csv)。補正前Stage1と補正後Global 1.2の両方からの差は [gt_class_alpha.csv](gt_class_alpha.csv)。CSV内の指標は比率、差分はpp。Precision/Recallの分母0は空欄。confusion CSVは行=最終予測、列=GTの生カウント。公式実装ではなく既存の家PC validatorと同じく、全フレームを合算してclass 0の行列を除外する。

## 時間とGPU

{timing}

{meta['gpu']}。各方式を独立に4,071件実測したためHard/Softの推論時間はそれぞれStage1＋マップ構築＋Stage2であり、共有後の追加1 forwardの時間ではない。4方式全体で6 forward/バッチ相当。Stage1を3方式で共有する実装なら4 forward/バッチだが、その短縮時間は実測値に含めていない。推論はCUDA同期・B=2/1のウォームアップ後。転送・高さ補正・集計は推論時間外、Validation wallに含む。4周合計 {sum(r['validation_wall_s'] for r in times):.2f} 秒。GPUメモリは各方式のPyTorchピーク（reservedはプロセス内キャッシュを含む）。

## 再現条件

- checkpoint: `{meta['checkpoint']}`、epoch {meta['epoch']}。ファイルSHA256 `{meta['file_sha256']}`。best内のmodelとmodel_emaが同一、model_emaをstrict-load。評価前後のEMA state SHA256 `{meta['ema_sha256']}`。checkpoint再ハッシュと、訓練ログ・入力キャッシュ・既存実装のファイル情報照合に合格。
- 既存のPointNet 16chキャッシュと観測mask 1ch。BS2、最終バッチ1。順序固定、CP/augmentationなし。eval + inference_mode、単一モデル、optimizerなし。FP32テンソル・AMPなし。元validatorのバックエンド設定を保持（TF32 matmul={meta['matmul_tf32']}、cuDNN={meta['cudnn_tf32']}）。特徴生成・訓練・公式test提出なし。
- C.2のpoint_stem後、RingConv3→InstanceNorm→ReLUの出力だけをα倍して残差加算。元のstem_maskゲートは維持し、新しいhard maskや学習可能パラメータは追加していない。
- D.2b Git 3142b59eの固定20値。Global1.2の補正前logitsにHard=argmax lookup、Soft=softmax確率加重和、未観測α=1.2。反復なし。全件で3方式の観測セルのStage1予測列SHA256が一致した。ラベルは推論後の評価・記述統計のみ。
- 保存されたpolar高さはネットワークへの入力ではない。最終argmaxにだけmax_z < -0.8 mで7→2、8→3を適用。Global 1.0の同等性・一定マップ・GT変更などのGPUスモークは [smoke.json](smoke.json)、保存指標との差は [baseline_gate.json](baseline_gate.json)。
"""
    with (folder/"E_PN1E_ALPHA_REPORT.md").open("x") as f:
        f.write(text)


def render(folder=OUT):
    folder = Path(folder)
    report(folder,json.loads((folder/"analysis_results.json").read_text()))


if __name__=="__main__":
    render()
