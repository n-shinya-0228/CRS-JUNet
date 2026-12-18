"""H.0d: offline verification and aggregation of H.0c results only."""
import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
QUEUE = HERE / "runs/h0c_20261214"
MAN = json.loads((HERE / "checkpoint_manifest.json").read_text())
CFG = json.loads((HERE / "evaluation_config.json").read_text())
GROUPS = {"CP5": [2,3,4,5,6], "CP9": [2,3,4,5,6,7,8,18,19], "Small7": [2,3,6,7,8,18,19]}
KEYS = ["miou", "Small7", "CP9", "CP5", "accuracy"]
RIDERS = ["bicycle", "bicyclist", "motorcycle", "motorcyclist"]
CP = ["E.1a", "E.1c", "E.1e", "E.1f", "E.1g"]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def verify_stats(c):
    mat = c["confusion_pred_by_gt"]
    check(len(mat)==20 and all(len(r)==20 and all(type(x) is int and x>=0 for x in r) for r in mat)
          and sum(map(sum, mat))==4071*512*512, "matrix shape/count")
    cls = {v["id"]: v for v in c["classes"].values()}
    check(set(cls)==set(range(1,20)), "class ids")
    correct = total = 0
    iou = {}
    for i in cls:
        t = mat[i][i]
        p = sum(mat[i][1:])
        n = sum(r[i] for r in mat[1:])
        correct += t
        total += p
        iou[i] = t / max(1,p+n-t)
        for k,v in dict(tp=t, fp=p-t, fn=n-t, iou=iou[i], precision=t/max(p,1), recall=t/max(n,1)).items():
            check(abs(cls[i][k]-v)<1e-12, f"class {i}: {k}")
    scores = dict(miou=mean(iou.values()), accuracy=correct/total)
    scores.update({k:mean(iou[i] for i in ids) for k,ids in GROUPS.items()})
    for k,v in scores.items():
        check(abs(c[k]-v)<1e-12, k)


def verify(name, old, ck, path):
    obj = json.loads(path.read_text())
    checksum = obj.pop("checksum")
    ident = obj["identity"]
    check(checksum==digest(obj) and path.parent.name==digest(ident), "checksum")
    check(obj["complete"] and obj["route"]==name and obj["scans"]==4071 and ident["limit"]==0,
          "not a complete full run")
    check(ident["checkpoint"]==ck["sha256"] and ident["epoch"]==ck["epoch"], "checkpoint")
    for p,sha in ident["files"].items():
        check(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==sha, f"changed: {p}")
    data = obj["conditions"]
    check(set(data)==set("ABCD"), "conditions")
    for key,c in data.items():
        verify_stats(c)
        expected = [row[:] for row in data["D"]["confusion_pred_by_gt"]]
        for src,dst,active in [(7,2,"AB"), (8,3,"AC")]:
            rule = f"{src}_to_{dst}"
            info = c["rewrites"][rule]
            counts = data["A"]["rewrites"][rule]["by_gt_including_ignore"] if key in active else [0]*20
            check(info["by_gt_including_ignore"]==counts and len(counts)==20 and min(counts)>=0,rule)
            n = sum(counts[1:])
            for field,val in dict(evaluated=n,ignored=counts[0],correct_before=counts[src],
                                  correct_after=counts[dst],source_tp_lost=counts[src],
                                  source_fp_removed=n-counts[src],destination_fp_added=n-counts[dst]).items():
                check(info[field]==val,field)
            for j,v in enumerate(counts):
                expected[src][j] -= v
                expected[dst][j] += v
        check(c["confusion_pred_by_gt"]==expected, "non-height transition")
    a = data["A"]
    tol = CFG["acceptance"]
    ct = tol["rounded_class_iou" if name in ("8ch","C.2") else "class_iou"]
    check(all(abs(a[k]-old[k])<=tol[k] for k in ("miou","accuracy")) and
          all(abs(a["classes"][k]["iou"]-v)<=ct for k,v in old["class_iou"].items()),"A reproduction")
    if name.startswith("D2"):
        verify_stats(obj["stage1_A"])
        check(obj["checks"]["stage1"]["passed"], "stage1")
    check(obj["status"]=="pass" and obj["checks"]["A"]["passed"],"H.0c review")
    return data


def write(path, text):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def export(name, rows):
    import io
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write(HERE/(name+".csv"), out.getvalue())


def aggregate():
    check(CFG["groups"]==GROUPS and CFG["threshold_m"]==-.8, "config")
    log = (QUEUE/"full.log").read_text()
    records = {}
    for line in log.splitlines():
        parts = line.split()
        if len(parts)==3 and parts[1] in ("pass","review"):
            records[parts[0]] = Path(parts[2])
        elif line.startswith("Reused "):
            records[Path(parts[1]).stem] = Path(parts[1])
    audit, summary, classes, groups, transitions, pairs = [], [], [], [], [], []
    results = {}
    matrices = HERE/"confusion_matrices"
    matrices.mkdir(exist_ok=True)
    for name,old in MAN["evaluations"].items():
        ck = MAN["checkpoints"][old["checkpoint_ref"]]
        row = dict(model=name,epoch=ck["epoch"],historical_pct=100*old["miou"])
        path = records.get(name)
        status = "pending" if "finished; review required:" not in log else "missing"
        reason = "正式完了記録なし"
        info = dict(**row,path=ck["path"],sha256=ck["sha256"],result=str(path or ""),
                    A_pct="",error_pp="",scans="")
        if path:
            try:
                d = json.loads(path.read_text())
                a = d["conditions"]["A"]["miou"]
                info.update(A_pct=100*a,error_pp=100*(a-old["miou"]),scans=d["scans"])
                results[name] = verify(name,old,ck,path)
                status,reason = "pass",""
            except (ValueError,KeyError,TypeError,OSError,IndexError) as exc:
                status,reason = "review",str(exc)
        audit.append(dict(**info,status=status,reason=reason))
        if name not in results:
            continue
        data = results[name]
        row.update({k:100*data[k]["miou"] for k in "ABCD"})
        row["D_minus_A_pp"] = 100*(data["D"]["miou"]-data["A"]["miou"])
        summary.append(row)
        for k,c in data.items():
            base = dict(model=name,condition=k)
            groups.append(dict(**base,**{m+"_pct":100*c[m] for m in KEYS},
                               **{m+"_vs_A_pp":100*(c[m]-data["A"][m]) for m in KEYS}))
            for label,v in c["classes"].items():
                classes.append(dict(**base,label=label,**v,
                                    iou_vs_A_pp=100*(v["iou"]-data["A"]["classes"][label]["iou"])))
            for rule,v in c["rewrites"].items():
                transitions.append(dict(**base,rule=rule,**v))
            mat = c["confusion_pred_by_gt"]
            write(matrices/f"{name}_{k}.csv","pred_vs_gt,"+",".join(map(str,range(20)))+"\n"+
                  "".join(",".join(map(str,[i,*r]))+"\n" for i,r in enumerate(mat)))
    for family,names in [("CP",CP),("input",["8ch","C.2","E.1c","E.1e"])]:
        for k in "AD":
            for x in names:
                for y in names:
                    if x==y or x not in results or y not in results:
                        continue
                    pairs.append(dict(family=family,condition=k,model=x,reference=y,
                                      **{m+"_pp":100*(results[x][k][m]-results[y][k][m]) for m in KEYS}))
    for name,rows in zip(["checkpoint_reproduction","evaluation_summary","classwise_metrics",
                          "group_metrics","postprocess_transitions"],[audit,summary,classes,groups,transitions]):
        if rows:
            export(name,rows)
    if pairs:
        export("model_comparison",pairs)
    else:
        write(HERE/"model_comparison.csv","family,condition,model,reference,"+",".join(m+"_pp" for m in KEYS)+"\n")
    report(results,audit,summary,pairs)

def report(results,audit,summary,pairs):
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    state = f"{len(results)}/{len(audit)} 経路合格"
    complete = len(results)==len(audit)
    lines = ["# H.0d 高さ補正の再評価", f"{stamp}｜{state}｜"+("全件集計" if complete else "暫定版（未完・保留は比較外）")]
    def table(header, rows):
        lines.append("")
        lines.extend(["|"+header+"|","|"+ " --- |"*(header.count("|")+1)])
        for row in rows:
            lines.append("|"+"|".join(str(v) if type(v)!=float else f"{v:.4f}" for v in row)+"|")
        lines.append("")

    lines += ["## 実測値", "単位は%、差は丸め前の値から算出したポイント。A=両補正、B=7→2のみ、C=8→3のみ、D=補正なし。全経路の従来条件はA。順位表ではない。"]
    table("モデル|Epoch|従来|A|B|C|D|D−A",[r.values() for r in summary])
    for status in ["review","missing","pending"]:
        subset = [r for r in audit if r["status"]==status]
        if subset:
            lines.append("### "+status+"（集計外）")
            table("経路|従来%|A%|差pp|理由",[[r["model"],r["historical_pct"],r["A_pct"],r["error_pp"],r["reason"]] for r in subset])
    lines.append("## 群別・クラス別")
    table("経路|条件|mIoU|Small7|CP9|CP5|Accuracy",
          [[n,k,*[100*d[k][m] for m in KEYS]] for n,d in results.items() for k in "ABCD"])
    table("経路 D−A|mIoU|Small7|CP9|CP5|Accuracy|Bicycle|Bicyclist|Motorcycle|Motorcyclist",
          [[n,*[100*(d["D"][m]-d["A"][m]) for m in KEYS],
            *[100*(d["D"]["classes"][l]["iou"]-d["A"]["classes"][l]["iou"]) for l in RIDERS]]
            for n,d in results.items()])
    lines.append("A→D。TP/FP/FNはセル数、P/RはPrecision/Recall（%）。全19クラスの全条件は classwise_metrics.csv（率は0〜1）。")
    def change(a,b,scale=1):
        return f"{a*scale:.2f}→{b*scale:.2f}" if scale==100 else f"{a}→{b}"
    table("経路|クラス|IoU|TP|FP|FN|P|R",
          [[n,l,*[change(d["A"]["classes"][l][m],d["D"]["classes"][l][m],
                         100 if m in ("iou","precision","recall") else 1)
                  for m in ("iou","tp","fp","fn","precision","recall")]] for n,d in results.items() for l in RIDERS])
    lines.append("補正ONの作用（GT 0を除く）。除去FPは元クラスのFPであり、移動先の正解になるとは限らない。")
    table("経路|補正|変更|補正前正解＝失うTP|除去FP|補正後正解|追加FP",
          [[n,k,v["evaluated"],v["source_tp_lost"],v["source_fp_removed"],v["correct_after"],v["destination_fp_added"]]
           for n,d in results.items() for k,v in d["A"]["rewrites"].items()])
    lines.append("## Copy-Paste比較")
    for k in "AD":
        names = [n for n in CP if n in results]
        if len(names)>=2:
            for m in KEYS[:3]:
                order = sorted(names,key=lambda n:results[n][k][m],reverse=True)
                lines.append(f"- {k} {m} 降順: "+ " / ".join(f"{n} {100*results[n][k][m]:.3f}" for n in order))
    if not set(CP)<=results.keys():
        lines.append("5モデルの最終順位・E.1gの位置付けは未確定。")
    else:
        for m in KEYS[:3]:
            orders = [sorted(CP[:3],key=lambda n:results[n][k][m],reverse=True) for k in "AD"]
            lines.append(f"- {m} のNo/Basic/Proposed順位変化: "+("なし" if orders[0]==orders[1] else "あり"))
    lines.append("差は左−右（pp）。a=No CP、c=Basic、e=Proposed。")
    table("条件|差|mIoU|Small7|CP9|CP5|Accuracy",
          [[p["condition"],p["model"]+" − "+p["reference"],*[p[m+"_pp"] for m in KEYS]]
           for p in pairs if p["family"]=="CP" and CP.index(p["model"])>CP.index(p["reference"])])
    lines += ["cは5クラス、eは9クラス。ドナー構成・採用数も異なり、配置・遮蔽・可視性判定の単独効果ではない。gはfに対して補助Loss減衰前倒しと部分再生成を併用。数値差・停止時期・best epochも異なるため減衰の因果効果は未確定。",
              "## 従来8chとHybrid",
              "Step4.5_v2の52.4235%はA（epoch 61）。下表は同一条件のHybrid−8chのみ。過去の8chと今回のDを直接比較しない。"]
    table("条件|Hybrid−8ch|mIoU|Small7|CP9",[[p["condition"],p["model"],p["miou_pp"],p["Small7_pp"],p["CP9_pp"]]
          for p in pairs if p["family"]=="input" and p["reference"]=="8ch"])
    if "8ch" not in results:
        lines.append("8ch再現合格待ち。")
    lines.append("8chはSJNet3の手設計7+mask、24chはGated Local3でPointNet16を追加。maskはch7/23の入力で追加評価マスクなし。8chのKNN設定はtrueだがValidation未使用。両方とも点逆投影なし、同じBEV評価器。旧8chローダは履歴から復元。学習条件・モデル差まで統制した比較ではない。")
    lines.append("## 判断と次の実験")
    for name,d in results.items():
        bike, motor = (100*(d[k]["miou"]-d["A"]["miou"]) for k in "CB")
        net = sum(v["correct_before"]-v["correct_after"] for v in d["A"]["rewrites"].values())
        lines.append(f"- {name}: 自転車側のみ解除 {bike:+.4f} pp、二輪車側のみ解除 {motor:+.4f} pp。両解除で正解セル {net:+,}。")
    major = ["8ch","C.2",*CP]
    valid = [n for n in major if n in results]
    if valid:
        for k in "BCD":
            diffs = [100*(results[n][k]["miou"]-results[n]["A"]["miou"]) for n in valid]
            lines.append(f"- 主要モデル {k}−A: 正の差 {sum(x>0 for x in diffs)}/{len(valid)}、範囲 {min(diffs):+.4f}〜{max(diffs):+.4f} pp。")
        hybrids = [n for n in valid if n!="8ch"]
        lines.append("家PC 17ch E-PN.1e +1.99、E-PN.1g +1.76 pp（提示値）。研究室24chで同方向: "+
                     (", ".join(n for n in hybrids if results[n]["D"]["miou"]>results[n]["A"]["miou"]) or "確認なし")+
                     "。構造・訓練が異なるため特徴構成だけでは説明できない。")
    if len(valid)==len(major):
        if all(results[n]["D"][m]>results[n]["A"][m] for n in major for m in KEYS[:3]):
            lines.append("主要全件でDがAをmIoU・Small7・CP9で上回るため、共通標準にDを提案。Aは過去比較用に併記。")
        else:
            lines.append("主要指標で一貫した優位は未確認。標準変更は保留しAとDを併記する。")
    else:
        lines.append("Dは候補。主要7件が揃うまで共通標準の決定は保留。")
    if set(CP)<=results.keys():
        best = max(CP,key=lambda n:results[n]["D"]["miou"])
        small = max(CP,key=lambda n:results[n]["D"]["Small7"])
        lines.append(f"次回はDで全体首位の{best}のモデル・学習設定を対照に固定し、Small7首位の{small}も参照。対象クラス数・成功数・seedを揃えCP条件を単独変更する。")
    else:
        lines.append("次回の訓練設定は未選定。まずa/c/eを同じDで比較し、f/gの後半推移は別検証とする。")
    lines += ["Aは過去との連続性、B/Cは各規則の切り分け、Dはセンサ相対高さの固定閾値に依存しない利点がある。仮説：低い位置に点がある乗員セルも車体へ変換され、乗員の再現率と車体の適合率を損ねる。シーン別原因は未検証。",
              "全件とも従来A等で選択した固定bestの再評価。Dで全epochを再選択した最高値ではない。Sequence 08で評価方法を選んでおり他Sequence・Testへの一般化は未確認。公式点単位評価ではない。",
              "## 検証とデータ",
              "正式ログの確定JSONのみ。checksum・台帳SHA/epoch・評価ファイル指紋・4071×512²セル・A再現判定を確認。H.0cは実ファイルSHAを評価前後に照合。AはmIoU/Accuracy/各IoU差0.01 pp以内（8ch/C.2クラスのみ丸め0.050001 pp）。",
              "同一logitsは評価コード指紋・共通argmax経路・Smoke記録と、Dから書換セルのGT内訳だけでA/B/C全行列を完全復元できることから確認。logits自体は未保存。D.2はC.2と重みを共有し未補正Stage 1から分岐、独立学習例に数えない。",
              "confusion_matrices/ は行=予測、列=GT。0行列を除外し全クラス・群・Accuracyを再計算（絶対誤差1e−12未満）。群はevaluation_config.jsonの等重み平均。距離別は保存情報なし。"]
    write(HERE/"RIDER_HEIGHT_POSTPROCESS_REPORT.md","\n".join(lines)+"\n")
    status = HERE/"WORK_STATUS.md"
    marker = "既存の評価・学習設定は未変更。"
    before = status.read_text()
    check(marker in before,"status marker")
    section = f"""# H.0d 結果集計 {'完了' if complete else '暫定'}

{stamp}。{state}。合格: {', '.join(results)}。未完・要確認: {', '.join(r['model'] for r in audit if r['status']!='pass') or 'なし'}。
正式ログとJSONから混同行列・遷移・各指標・A再現を検算。RIDER_HEIGHT_POSTPROCESS_REPORT.md、6 CSV、confusion_matrices/ を出力。
再集計はリポジトリ直下から python3 -B analysis/rider_height_postprocess_ablation/summarize_h0d.py 。tmux h0d_summary の --wait は正式結果確定ごと・H.0c終了時に集計（runs/h0c_20261214/summary.log）。追加推論なし。
次工程：{'共通評価条件の承認と別データでの検証。' if complete else 'H.0c終了後に再集計し、checkpoint_reproduction.csv の未完・reviewを確認。'}既存の評価・学習設定は未変更。

"""
    start = before.index("# H.0d 結果集計")
    write(status,before[:start]+section.rstrip()+before[before.index(marker,start)+len(marker):])
    print(stamp,state,flush=True)


if __name__=="__main__":
    if "--wait" in sys.argv:
        import fcntl
        import time
        import re
        sys.stdout = sys.stderr = (QUEUE/"summary.log").open("a",buffering=1)
        previous = None
        with (QUEUE/"queue.lock").open() as lock:
            while True:
                try:
                    fcntl.flock(lock,fcntl.LOCK_SH | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    saved = re.findall(r"^(?:\S+ (?:pass|review)|Reused) .+\.json$",
                                       (QUEUE/"full.log").read_text(),re.M)
                    if saved != previous:
                        aggregate()
                        previous = saved
                    time.sleep(60)
    aggregate()

