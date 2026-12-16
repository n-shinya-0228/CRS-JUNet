"""Check the full class-alpha result and render publication tables (CSV and Markdown)."""
import csv
import json

import numpy as np

from evaluate_c2_pnonly_classalpha import ALPHA_TABLE, CLASS_NAMES, MODES, OUT, SMALL_CLASSES


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def matrix_csv(path, a, orientation):
    write_csv(path, [{orientation: name, **dict(zip(CLASS_NAMES, row))}
                     for name, row in zip(CLASS_NAMES, a)])


def table(header, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in [header, ["---"] * len(header), *rows])


def optional(v, factor=1):
    return "N/A" if v is None else f"{v*factor:.4f}"


def plot_deltas(folder, diffs):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(8, 8), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    rows = diffs[1:]
    y = np.arange(len(rows))
    for m, offset, color in (("Hard", -.19, "#247c87"), ("Soft", .19, "#d27d34")):
        ax.barh(y + offset, [r[m+"_minus_Global1.2_pp"] for r in rows], height=.34,
                label=m, color=color)
    ax.set_yticks(y, [r["name"] + (" *" if r["id"] in SMALL_CLASSES else "") for r in rows])
    ax.invert_yaxis()
    ax.axvline(0, color="#293033", linewidth=.9)
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    ax.legend()
    ax.set_title("C.2-PNOnly | Final class IoU vs. Global 1.2", loc="left")
    ax.set_xlabel("Difference (percentage points)     * Small-class group")
    fig.savefig(folder / "classwise_delta.png", dpi=150)


def check(result):
    b, c = result["baseline"], result["comparison"]
    assert result["gate"] is True and result["meta"]["epoch"] == 16
    assert b["frame_sha256"] == c["frame_sha256"] and b["frames"] == c["frames"] == 4071
    assert result["after_state_sha256"] == result["meta"]["state_sha256"]
    assert all(abs(result["delta"][k]) <= v for k, v in result["tolerances"].items())
    modes = {**b["modes"], **c["modes"]}
    assert tuple(modes) == MODES
    all_gt = None
    for m in modes.values():
        a = np.array(m["pred_by_gt"], dtype=np.int64)
        assert a.shape == (20,20) and a.sum() == 4071 * 512**2
        if all_gt is not None:
            np.testing.assert_array_equal(a.sum(0), all_gt)
        all_gt = a.sum(0)
        a[0] = 0
        a[:, 0] = 0
        tp = np.diag(a)
        cls = tp / np.maximum(a.sum(1) + a.sum(0) - tp, 1)
        np.testing.assert_allclose(cls, m["class_iou"], atol=1e-13, rtol=0)
        np.testing.assert_allclose([cls[1:].mean(), tp.sum()/a.sum(), cls[SMALL_CLASSES].mean()],
                                   [m["miou"], m["accuracy"], m["small_miou"]], atol=1e-13, rtol=0)
    obs = c["observed"]
    raw = np.array(obs["stage1_gt_by_pred"])
    np.testing.assert_array_equal(raw.sum(1), [r["observed"] for r in obs["gt_classes"]])
    lookup = np.asarray(ALPHA_TABLE, dtype=np.float32).astype(np.float64)
    for i, row in enumerate(obs["gt_classes"]):
        counts = raw[i].copy()
        if counts.sum():
            np.testing.assert_allclose(counts @ lookup / counts.sum(), row["Hard_mean"], atol=1e-12)
        counts[i] = 0
        if counts.sum():
            np.testing.assert_allclose(counts @ lookup / counts.sum(), row["Hard_wrong_mean"], atol=1e-12)
    for m, d in obs["distribution"].items():
        assert raw.sum() == d["observed"] and .6 - 1e-6 <= d["min"] <= d["max"] <= 1.6 + 1e-6
        mean = sum(r["observed"] * (r[m+"_mean"] or 0.) for r in obs["gt_classes"])/raw.sum()
        np.testing.assert_allclose(mean, d["mean"], atol=1e-12)
    return modes


def render(folder=OUT):
    r = json.loads((folder/"results.json").read_text())
    modes = check(r)
    ref = modes["Global1.2"]
    b, c, meta = r["baseline"], r["comparison"], r["meta"]
    obs = c["observed"]
    total = b["wall_seconds"] + c["wall_seconds"]
    hybrid = dict(zip(MODES, [50.8253, 50.8625, 50.9595, 50.9705]))  # supplied reference, %
    def delta(m, key="miou"):
        return 100 * (modes[m][key] - ref[key])
    metrics = ["frames","miou","accuracy","small_miou","loss","forward_seconds","seconds_per_frame",
               "exclusive_forward_seconds","scoring_seconds","peak_allocated_GiB","peak_reserved_GiB"]
    write_csv(folder/"evaluation_summary.csv", [
        dict(mode=m, forwards=(1 if m.startswith("Global") else 2), **{k: v[k] for k in metrics},
             delta_vs_global12_pp=delta(m), small_delta_vs_global12_pp=delta(m,"small_miou"),
             phase_wall_s=(b if m == "Global1.0" else c)["wall_seconds"], total_eval_wall_s=total)
        for m,v in modes.items()])
    classes, diffs = [], []
    for i, name in enumerate(CLASS_NAMES):
        row = {m:v["class_iou"][i] for m,v in modes.items()}
        classes.append(dict(id=i, name=name, alpha=ALPHA_TABLE[i], **row))
        diffs.append(dict(id=i, name=name, **{f"{m}_minus_{base}_pp":100*(value-row[base])
                                              for base in MODES[:2] for m,value in row.items() if m != base}))
    write_csv(folder/"classwise_iou.csv", classes)
    write_csv(folder/"classwise_delta.csv", diffs)
    plot_deltas(folder, diffs)
    gt_stats = []
    for r_gt in obs["gt_classes"]:
        row = r_gt.copy()
        for m in MODES[2:]:
            for group in ("mean", "wrong_mean"):
                value = row[m+"_"+group]
                row[f"{m}_{group}_minus_target"] = None if value is None else value - row["target"]
        gt_stats.append(row)
    write_csv(folder/"gt_class_alpha_stats.csv", gt_stats)
    write_csv(folder/"alpha_distribution.csv", [dict(mode=m, **v) for m,v in obs["distribution"].items()])
    matrix_csv(folder/"stage1_class_confusion.csv", obs["stage1_gt_by_pred"], "gt_rows_rawpred_cols")
    for m,v in modes.items():
        matrix_csv(folder/f"confusion_{m}.csv", v["pred_by_gt"], "finalpred_rows_gt_cols")
    small = [x for x in diffs if x["id"] in SMALL_CLASSES]
    gains = sorted(small, key=lambda row: row["Soft_minus_Global1.2_pp"])
    max_error = max(abs(modes["Global1.0"]["class_iou"][i]-r["reference"]["class_iou"][s])
                    for i,s in enumerate(CLASS_NAMES))
    summary = table(["方式", "mIoU %", "Accuracy %", "Small %", "loss", "Δ mIoU対1.2 (pp)",
                     "Δ Small対1.2 (pp)"], [
        [m, f'{v["miou"]*100:.4f}', f'{v["accuracy"]*100:.4f}', f'{v["small_miou"]*100:.4f}',
         f'{v["loss"]:.6f}', f'{delta(m):+.4f}', f'{delta(m,"small_miou"):+.4f}'] for m,v in modes.items()])
    research = table(["モデル", *MODES, "Hard−1.2 (pp)", "Soft−1.2 (pp)"], [
        ["Hybrid (提供値)", *(f"{v:.4f}" for v in hybrid.values()),
         f'{hybrid["Hard"]-hybrid["Global1.2"]:+.4f}', f'{hybrid["Soft"]-hybrid["Global1.2"]:+.4f}'],
        ["PNOnly (実測)", *(f'{v["miou"]*100:.4f}' for v in modes.values()),
         f'{delta("Hard"):+.4f}', f'{delta("Soft"):+.4f}']])
    cls_table = table(["ID", "クラス", "目標α", *MODES, "Hard−1.2 (pp)", "Soft−1.2 (pp)"], [
        [x["id"],x["name"],x["alpha"],*(f'{x[m]*100:.4f}' for m in MODES),
         f'{y["Hard_minus_Global1.2_pp"]:+.4f}',f'{y["Soft_minus_Global1.2_pp"]:+.4f}']
        for x,y in zip(classes,diffs)])
    dist_table = table(["方式","観測セル数","平均","標準偏差","最小","最大"], [
        [m,d["observed"],*(f'{d[k]:.6f}' for k in ("mean","std","min","max"))]
        for m,d in obs["distribution"].items()])
    gt_table = table(["GT","セル数","Stage1 recall %","目標α","Hard平均","Soft平均","誤分類時Hard","誤分類時Soft"],[
        [x["name"],x["observed"],optional(x["stage1_recall"],100),x["target"],
         *(optional(x[k]) for k in ("Hard_mean","Soft_mean","Hard_wrong_mean","Soft_wrong_mean"))]
        for x in obs["gt_classes"]])
    timing = table(["方式","forward数","推論合計 秒","秒/フレーム","評価指標計算 秒","peak allocated GiB",
                    "peak reserved GiB"],[
        [m,1 if m.startswith("Global") else 2, f'{v["forward_seconds"]:.2f}',
         f'{v["seconds_per_frame"]:.5f}', f'{v["scoring_seconds"]:.2f}',
         f'{v["peak_allocated_GiB"]:.3f}', f'{v["peak_reserved_GiB"]:.3f}'] for m,v in modes.items()])
    gate = table(["指標","保存値","今回","差 (今回−保存値)","事前許容絶対差"],[
        [k,f'{r["reference"][k]:.10f}',f'{modes["Global1.0"][k]:.10f}',f'{v:+.3e}',f'{r["tolerances"][k]:.0e}']
        for k,v in r["delta"].items()])
    person = obs["gt_classes"][6]
    text = f"""# C.2-PNOnly + Class-wise Fixed α Inference

## 結果

Sequence 08の4,071フレーム。同じチェックポイント内でαだけを切り替えた。値は%（差はパーセントポイント）。SmallはID 2, 3, 6, 7, 8, 18, 19の算術平均。

{summary}

{research}

HybridのGlobal1.2は指示書の概数で、この実行で再測定していない。それぞれの同一重み内で比較すると、Soft−Global1.2はHybridが約+0.1080 pp、PNOnlyが{delta("Soft"):+.4f} pp。
PNOnlyのSoft−Global1.0は{100*(modes["Soft"]["miou"]-modes["Global1.0"]["miou"]):+.4f} pp。Softに対する小物体の変化には幅があり、対Global1.2で最大は{gains[-1]["name"]} ({gains[-1]["Soft_minus_Global1.2_pp"]:+.4f} pp)、最小は{gains[0]["name"]} ({gains[0]["Soft_minus_Global1.2_pp"]:+.4f} pp)。
今回の観測は1つの重み・1シーケンスの検証結果であり、チェックポイント選択にも同じシーケンスを使った。一般化性能や手設計特徴の因果効果の推定ではない。次の検証はα表を固定したまま独立データまたは別seedで行うのが適切。

## Baseline再現

**合格**。epoch {meta["epoch"]} (0始まり)。全フレームでGlobal1.0を先に測定し、下表の4条件すべての合格後に残る3方式を実行した。個別クラスIoUの最大絶対差は {max_error:.3e}。GTはα決定に用いていない。

{gate}

## 実装と評価条件

- 読み込み: `{meta["checkpoint"]}` のみ。元validatorはuse_ema既定有効でEMAをevalする。best保存時の `model` と `model_ema` が同一、`model_train` が通常の訓練重み。今回は `{meta["selected"]}` をstrict-loadした。latest.pathは不使用。キー一覧: {", ".join(meta["keys"])}。
- state_dictの名前・形状・dtype・バイト列のSHA-256（EMA / model / 評価直前 / 評価直後が同一）: `{meta["state_sha256"]}`。
- 同じJunNetインスタンス1個。通常forwardはα=1.0、既存のinference_alphaがLocal3の残差枝のみをスケールする。追加パラメータなし。ベース特徴 + α × RingConv3/InstanceNorm/ReLUの出力。観測外は入力キャッシュ特徴でゼロ、maskチャンネルは元のstem_maskのゲートへ渡す。C.2実装にないLocal3前後のhard maskは追加していない。
- Global1.2の生main logitsをStage1として共有。Hardはargmaxのlearning ID、SoftはFP32 softmax（温度1）で固定表を加重平均。0/8は1.2、観測外のαも1.2。既存研究室コード 3142b59e の表・方式と照合。新たな探索・フィッティングなし。
- モデル入力はPointNet 16ch＋mask 1chのみ。Datasetのpolar cacheの `proj_tensor[0]` からclamp(-5,15)・正規化済み高さを取得。元validatorと同じく `max_z = proj_range*5+1`、最終argmaxにのみ `max_z < -0.8` で7→2、8→3を適用。手設計情報はこの後処理にだけ使用し、Stage1のα選択にもJunNet入力にも使用しない。
- Seq08、batch=2、最終バッチ1、逐次順序・drop_lastなし、CP/validation augmentationなし。フレーム列SHA-256: `{b["frame_sha256"]}`。FP32、AMPなし、eval＋inference_mode、requires_grad=False。optimizer・schedulerなし。GPU {meta["gpu"]}, PyTorch {meta["torch"]}, cuDNN {meta["cudnn_version"]}, matmul precision={meta["precision"]}, TF32 matmul/cuDNN={meta["matmul_tf32"]}/{meta["cudnn_tf32"]}, cuDNN benchmark/deterministic={meta["cudnn_benchmark"]}/{meta["cudnn_deterministic"]}。
- 全セルの混同行列を合算してから既存iouEvalでclass 0の行・列を除外した。フレーム平均ではない。検証lossは各方式の全headに元validatorの_mix_lossesを適用してフレーム数で加重平均（epoch 16の係数）。CSVのIoU・Accuracy・Recallは0〜1、差分はpp。

## クラス別最終IoU (%)

{cls_table}

![最終クラスIoUのGlobal1.2との差](classwise_delta.png)

## α分布とStage1

{dist_table}

観測セルのみ（GT 0も区別して集計）。Stage1のrecallは高さ補正前の生argmaxがGTと一致した割合。N/Aは分母が0。誤分類時のαはそのGTの誤分類セルに限定した平均。例えばpersonの目標は0.6だが、実際のSoft平均は{optional(person["Soft_mean"])}、誤分類時は{optional(person["Soft_wrong_mean"])}、Stage1 recallは{optional(person["stage1_recall"],100)}%。平均値だけから誤分類の原因や因果関係は断定できない。

{gt_table}

## 時間・メモリ

{timing}

実際の全評価時間（データロード・loss・統計含む、初期化・テスト除く）: **{total:.1f}秒**。Global1.0単独 {b["wall_seconds"]:.1f}秒、残る3方式を共有実行 {c["wall_seconds"]:.1f}秒。同期付き実測。推論列はモデル計算とαマップ生成（データロード・最終指標は除く）。Hard/Softの各列にはStage1を各1回分含めているため足し合わせない。物理的には4方式で4 forward/バッチ相当、各2段階方式を単独で使うコストは2 forward。初回cuDNN探索を含み、レイテンシ専用ベンチではない。
メモリはPyTorchアロケータのforward・指標計算区間の最大値。2段階方式は共通Stage1を含み、reservedは同一プロセスのキャッシュ込みで、方式を単独起動したピークとは限らない。

## 検証と成果物

単体テスト5件（実checkpoint・EMA選択、GT独立性、残差位置、αとfallback、1/2段の同等性、元validatorの高さ補正・混同行列と指標、有限値、重み凍結、GT統計）。実GPUスモークは2バッチ4フレーム×4方式。正式結果の混同行列からNumPyで全IoU・Accuracy・Smallを独立に再計算し照合。

追加コード: `evaluate_c2_pnonly_classalpha.py`、`report_c2_pnonly_classalpha.py`、`tests/test_c2_pnonly_classalpha.py`。既存ソース・学習ログ・チェックポイントの変更なし。入力以外の出力は専用評価ディレクトリ内。各方式の混同行列CSVは行=最終予測・列=GT、stage1_class_confusion.csvだけは行=GT・列=補正前予測（観測のみ）。

```bash
.venv/bin/python -B -m unittest discover -s tests -p test_c2_pnonly_classalpha.py -v
.venv/bin/python -B -u evaluate_c2_pnonly_classalpha.py --smoke
.venv/bin/python -B -u evaluate_c2_pnonly_classalpha.py
.venv/bin/python -B report_c2_pnonly_classalpha.py
```
"""
    (folder/"C2_PNONLY_ALPHA_REPORT.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    render()
