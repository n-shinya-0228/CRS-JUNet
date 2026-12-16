"""Render the home E-PN.1e/f/g comparison from committed validation records."""
import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from statistics import median


LOGS = Path(__file__).resolve().parent / "logs"
E1E = LOGS / "SJNet3_C2_PNOnly_RawCP_Paper3_9Class_bs2"
E1F = LOGS / "SJNet3_C2_PNOnly_RawCP_Paper3_9Class_E1f_bs2"
RUN = LOGS / "SJNet3_C2_PNOnly_RawCP_Paper3_9Class_E1g_bs2"


def records(directory):
    path = directory / "validation_metrics.jsonl"
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return {row["epoch"]: row for row in rows}


def epoch_minutes(directory, committed):
    """Use epoch start through the end of validation, before checkpoint export."""
    history = directory / "training_history.json"
    if history.exists():
        return [row["epoch_seconds"] / 60 for row in json.loads(history.read_text())
                if row["epoch"] in committed]
    path = directory / "log.txt"
    if not path.exists():
        return []
    start = None
    durations = {}
    for line in path.read_text().splitlines():
        match = re.search(r"Epoch (\d+) \| Learning rate:", line)
        if match:
            epoch = int(match[1])
            start = datetime.fromisoformat(line[:23])
        elif start is not None and "Early stopping: current mIoU=" in line:
            if epoch in committed:
                durations[epoch] = (datetime.fromisoformat(line[:23]) - start).total_seconds() / 60
            start = None
    return list(durations.values())


def format_value(value, percent=False):
    if value is None:
        return "—"
    return f"{value * 100 if percent else value:.4f}"


def write_comparison(directory, output=None):
    directory = Path(directory)
    paths = (E1E, E1F, directory)
    runs = [records(p) for p in paths]
    best = [max(rows.values(), key=lambda row: row["miou"], default={}) for rows in runs]
    out = [
        "# E-PN.1e／1f／1g 比較",
        "",
        "SemanticKITTI Sequence 08 の 4,071 scans、EMA、固定 α=1.0。epoch は 0 始まり。"
        "Small、CP5、CP9 はそれぞれの run の総合 mIoU が最高だった epoch の値。空欄は未評価。",
        "",
        "| 指標 | E-PN.1e | E-PN.1f | E-PN.1g |",
        "|---|---:|---:|---:|",
    ]
    def row(label, cells):
        out.append("| " + " | ".join([label, *map(str, cells)]) + " |")

    for label, key in (("Best mIoU (%)", "miou"), ("Small mIoU (%)", "small_miou"),
                       ("CP5 mIoU (%)", "cp5_miou"), ("CP9 mIoU (%)", "cp9_miou")):
        row(label, [format_value(r.get(key), True) for r in best])
    row("Best epoch", [r.get("epoch", "—") for r in best])
    row("最終評価 epoch", [max(rows, default="—") for rows in runs])
    row("特徴生成", ["Full", "Full", "Partial"])
    row("Aux2／4 線形減衰の設定 epoch", ["50–60", "50–60", "10–25"])
    row("Batch size", [2, 2, 2])
    times = [epoch_minutes(p, rows) for p, rows in zip(paths, runs)]
    row("学習＋検証 分／epoch（中央値）", [f"{median(t):.2f} (n={len(t)})" if t else "—" for t in times])
    out.extend(["", "時間は学習開始から検証終了、checkpoint 書き出し前まで。1e はログ時刻、"
                "1f／1g は training_history.json の epoch_seconds。再開時は完了した試行のみを集計。",
                "", "## 同一 epoch の検証結果", "",
                "| epoch | run | mIoU (%) | Small (%) | CP5 (%) | CP9 (%) | Accuracy (%) | 当該 epoch の Loss | 比較用固定係数 Loss |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|"])
    for epoch in (0, 10, 20, 25, 30, 39, 40):
        for name, rows in zip(("E-PN.1e", "E-PN.1f", "E-PN.1g"), runs):
            v = rows.get(epoch, {})
            fixed = v.get("loss_fixed_aux") if name == "E-PN.1g" else v.get("loss")
            row(str(epoch), [name, *[format_value(v.get(k), True) for k in
                                     ("miou", "small_miou", "cp5_miou", "cp9_miou", "accuracy")],
                             format_value(v.get("loss")), format_value(fixed)])
    out.extend(["", "比較用 Loss は Aux2／4／8 を 0.30／0.15／0.10 に固定。表中の旧 run は減衰開始前。"
                "E-PN.1f は epoch 39 まで評価して途中終了。研究室 Hybrid E.1g の正式結果は未取得。", ""])
    target = Path(output) if output else directory / "comparison.md"
    tmp = target.with_suffix(".md.tmp")
    tmp.write_text("\n".join(out), encoding="utf-8")
    tmp.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    write_comparison(args.run, args.output)
