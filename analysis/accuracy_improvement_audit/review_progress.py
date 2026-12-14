"""Render the read-only progress snapshot with explicit epoch cutoffs."""
from datetime import datetime
from zoneinfo import ZoneInfo
from statistics import mean,median
from collections import Counter
from audit_common import *

def main():
    d=RUNS["E1g"];g=js(d/"training_history.json");f={v["epoch"]:v for v in js(RUNS["E1f"]/"training_history.json")}
    last=g[-1]; ep=last["epoch"]
    events=[json.loads(l) for l in (d/"amp_events.jsonl").read_text().splitlines() if l.strip()]
    ok=next(e for e in reversed(events) if e["event"]=="update_ok")
    now=datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(timespec="seconds")
    evtime=datetime.fromtimestamp(ok["unix_time"],ZoneInfo("Asia/Tokyo")).isoformat(timespec="seconds")
    p=lambda v:f"{100*v:.4f}%"
    lines=["# E.1g 進行状況（読取時点）","",f"観測 {now}。PID {ok['pid']}、直近の成功更新 {evtime} はepoch {ok['epoch']}、batch {ok['batch']}/6376。イベントは間引き記録で、瞬間的なバッチ番号ではない。最後に完了したvalidationはepoch {ep}、その後のepochを0や欠損補完で比較していない。"]
    lines+=["","|評価軸|最高値|epoch|最新|","|---|---:|---:|---:|"]
    for k in ("miou","miou_cp9","miou_small7"):
        b=max(g,key=lambda v:v[k]);lines.append(f"|{k}|{p(b[k])}|{b['epoch']}|{p(last[k])}|")
    lines+=["",f"最新validation acc {p(last['accuracy'])}、train epoch最終混同行列 mIoU {p(last['training_final_miou'])} / acc {p(last['training_final_acc'])}。Train−Validation mIoU は {100*(last['training_final_miou']-last['miou']):.2f}ポイント。従来表示の累積IoUの平均は{p(last['training_iou'])}。trainは拡張あり・更新中の通常重み、valは拡張なしEMA。この差は同一分布上の汎化誤差の不偏推定ではない。","","|epoch|train total / 固定|val total / 固定|train/val 主Focal|train/val Lovász|aux2/4/8係数|","|---:|---|---|---|---|---|"]
    for r in [g[i] for i in sorted({0,10,14,20,len(g)-1})]:
        a,b=r["training_components"],r["validation_components"];w=r["loss_weights"]
        lines.append(f"|{r['epoch']}|{r['training_loss']:.4f} / {a['fixed_weight_total']:.4f}|{r['loss']:.4f} / {b['fixed_weight_total']:.4f}|{a['main_focal']:.4f} / {b['main_focal']:.4f}|{a['lovasz']:.4f} / {b['lovasz']:.4f}|{w['aux2']:.3f}/{w['aux4']:.3f}/{w['aux8']:.2f}|")
    lines+=["","固定係数比較はaux2=.30、aux4=.15。他は実際と同じ。係数低下で見かけのtotalが下がっても、主Focalと固定係数valはepoch10から悪化し、trainは改善している。汎化の頭打ち・過信と整合するが、過学習の単独原因やキャリブレーションまでは確定しない。","","|対象epoch|g−f mIoUの平均（pp）|gが上のepoch数|","|---|---:|---:|"]
    for a,b in [(0,9),(10,14),(15,ep),(max(0,ep-4),ep)]:
        delta=[100*(g[i]["miou"]-f[i]["miou"]) for i in range(a,b+1)]
        lines.append(f"|{a}～{b}|{mean(delta):+.3f}|{sum(v>0 for v in delta)}/{len(delta)}|")
    lines+=["","[対応epochの全19クラス・CP9・Small7・Acc・差](e1g_vs_e1f_matched.csv)。10まではaux係数が同じ段階から差があり、単一seed、部分再計算・AMP運用・数値非決定性等を完全には分離できない。過去の入出力同値性試験は部分化が精度低下の主因という説明に反するが、全学習軌跡の一致保証とは別。",
        "",f"直近AMP scale {ok['scale']:.0f}、gradient norm {ok['gradient_norm']:.4f}、batch loss {ok['loss']:.4f}。保存されているイベント種類・件数 {dict(Counter(e['event'] for e in events))}。scaleの観測値 {sorted({e['scale'] for e in events if 'scale' in e})}。ログ上overflowの再発なし。全バッチの詳細測定ではない。",
        "",f"最新epoch {ep}のクラス別Validation IoU（%）：","","|クラス|IoU|クラス|IoU|","|---|---:|---|---:|"]
    for i in range(1,11):
        j=i+10
        lines.append(f"|{NAMES[i]}|{100*last['class_iou'][NAMES[i]]:.2f}|"+(f"{NAMES[j]}|{100*last['class_iou'][NAMES[j]]:.2f}|" if j<20 else " | |"))
    cov=[r for r in rows(d/"donor_coverage_cumulative.csv") if int(r["epoch"])==ep]
    lines+=["",f"成功ユニークID {sum(int(r['unique_pasted']) for r in cov):,} / {sum(int(r['registered']) for r in cov):,}。選択だけのIDは除外。[クラス別成功率・使用分布](donor_usage_analysis.csv)。最新LR {last['lr']:.8f}、記録epoch時間中央値 {median(r['epoch_seconds'] for r in g)/3600:.2f} h。",
        "",("epoch25後の検証はまだない。減衰完了後の改善の有無は未判定。" if ep<25 else "epoch25以降も同一epochで評価する。")+"現在の設定は変更せず30/35/40で固定係数val、主Focal、直近5epoch平均、各群bestとfを比較することを提案する。今の時点で10～25減衰を次の標準に採用する根拠はない。停止・再開の操作はしていない。"]
    (OUT/"e1g_progress_review.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__":main()

