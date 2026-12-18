"""One-shot cleanup: verify the pinned inventory before touching any approved path."""
import csv
import fcntl
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import traceback
import zipfile
from collections import defaultdict, Counter
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
from pathlib import Path as P

ROOT = P("/home/ns/CRS-JUNet")
D = ROOT/"analysis/disk_cleanup_execution"
AUD = ROOT/"analysis/disk_cleanup_final_review"
I = P("logs/SJNet3_PointNet_stepE1i_optimized_regularization")
J = P("logs/SJNet3_PointNet_stepE1j_cp_restore")
G = P("logs/SJNet3_PointNet_stepE1g_partial_regen_aux_decay")
CACHE = P("logs/SJNet3_PointNet_stepE1g_partial_regen_aux_decay/cache_generations/20261209_155154/0d916e87e03940e349eca17b4184a28fba0492b58e8334bcb92346228cebcaa9")
VHD = P("/mnt/c/Users/ns/AppData/Local/wsl/{5f75670d-2d26-4209-b3fc-12e2169c6809}/ext4.vhdx")
PINS = {
    "deletion_candidates_final.csv":"ae0c1d33270a1d925b47b3cb6c557e1c09c4f9705d934a05c4863fce70ab47fa",
    "deletion_manifest.json":"7b8fb8c688099d508ac61e0cfc27573ec813782bc6246e305c5b2f18f4e7680e",
    "checkpoint_cleanup_review.csv":"1d3aa1ee4cad1534ca201dca3cde3f34aed3ee0188a462c5dad5088826cb0102",
    "protected_files_final.csv":"54abbf3e5ba46e3a7601270efb81f5dde12cf5fe00f4fd7ce9a2916831913deb",
}
A = ["A001","A002","A003","A004"]
M = [f"B{i:03d}" for i in range(1,12)]
W = [f"B{i:03d}" for i in range(12,21)]
ORDER = A+W+M
expected = [f"output/{m}/sequences" for m in ("CRS_JUNet","SJNet3","SJNet3_step4.5","SJNet3_step4.5_v2")]
expected += [f"SemanticKitti/sequences/{i:02d}/multiframe_1past" for i in range(11)]
expected += [
    "log_pointnet/SJNet3_PointNet_stepD5_shared_soft_alpha_scratch_cp0/preflight/bs3/resume_smoke.path",
    "log_pointnet/SJNet3_PointNet_stepE0c_database_training_setup/smoke_off/latest.path",
    "log_pointnet/SJNet3_PointNet_stepE0c_database_training_setup/smoke_on/latest.path",
    "logs/SJNet3_PointNet_stepE1c_raw_cp_basic3_preflight/smoke/latest.path",
    "logs/SJNet3_PointNet_stepE1e_raw_cp_paper3_9class_preflight/latest.path",
    "logs/SJNet3_PointNet_stepE1f_raw_cp_100epochs_coverage_preflight/latest.path",
    *[str(G/"checks"/stamp/"latest.path") for stamp in ("20261208_130037","20261208_182508","20261209_155154")],
]
paths = dict(zip(A+M+W, map(P,expected), strict=True))
JST = timezone(timedelta(hours=9))
GB = 2**30
dirs = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
start = datetime.now(JST).isoformat()
def now():
    return datetime.now(JST).isoformat(timespec="seconds")

def check(ok, reason):
    if not ok:
        raise RuntimeError(str(reason))

def read(p):
    return json.loads(p.read_text())

def write(n, text):
    with (D/n).open("x") as f:
        f.write(text+"\n")

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        while chunk:=f.read(1048576):
            h.update(chunk)
    return h.hexdigest()

def digest(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()

def sig(s):
    return [s.st_dev,s.st_ino,s.st_mode,s.st_nlink,s.st_size,s.st_blocks,s.st_mtime_ns,s.st_ctime_ns]

def csvrows(n):
    with (AUD/n).open() as stream:
        return list(csv.DictReader(stream))

def mounts():
    return {line.split()[4].replace("\\040"," ") for line in open("/proc/self/mountinfo")}

def check_root():
    check(P.cwd()==ROOT and subprocess.check_output(["git","--no-optional-locks","rev-parse","--show-toplevel"],text=True).strip()==str(ROOT),"root")
    check(os.getuid()!=0 and os.getpid()>10,"requires normal WSL user, host process namespace")
    for p in [P("/home"),P("/home/ns"),ROOT]:
        check(stat.S_ISDIR(p.lstat().st_mode) and str(p) not in mounts(),p)
    for name,h in PINS.items():
        check(sha(AUD/name)==h,name)
    for f in ("WORK_STATUS.md","final_review_report.md","dependency_check.md","cleanup_summary.md"):
        check((AUD/f).stat().st_size>0,f)

def inventory():
    check_root()
    manifest=read(AUD/"deletion_manifest.json")
    check(manifest["root"]==str(ROOT),"manifest root")
    rows=csvrows("deletion_candidates_final.csv")
    byid={r["候補ID"]:r for r in rows}
    check(len(byid)==len(rows)==39,"IDs")
    keep=csvrows("protected_files_final.csv")
    trials={r["候補ID"]:r["パス"] for r in csvrows("checkpoint_cleanup_review.csv") if r["役割"]=="検証"}
    entries={}
    for uid,p in paths.items():
        r=byid[uid]
        x=manifest["entries"][str(p)]
        check(uid==x["id"] and r["相対パス"]==str(p) and r["絶対パス"]==str(ROOT/p),uid)
        check(r["種別"]==("file" if uid in W else "directory"),uid)
        if uid in W:
            check(trials[uid]==str(p),uid)
        check([int(r[k]) for k in ("device","inode")]==x["stat"][:2],uid)
        check(int(r["件数"])==x["count"] and int(r["割当bytes"])==x["size"],uid)
        check(r["変更検出SHA256"]==x.get("sha256",x.get("entries_sha256")),uid)
        check(datetime.fromtimestamp(p.lstat().st_mtime,JST).isoformat()==r["更新時刻JST"],p)
        for q,lv,note in (a.values() for a in keep):
            q=P(q)
            check(q!=p and not q.is_relative_to(p),(q,p))
            if q in p.parents:
                check(note.startswith("親全体の一括操作禁止"),(q,p))
        check(not subprocess.check_output(["git","--no-optional-locks","ls-files","-z","--",str(p)]),p)
        entries[uid]=dict(absolute=r["絶対パス"],relative=str(p),**x)
    check([sum(entries[i]["count"] for i in ids) for ids in (A,M,W)]==[81404,23201,9],"counts")
    check(round(sum(x["size"] for x in entries.values())/GB,2)==98.91,"GiB")
    return entries

def host():
    targets=tuple(str(ROOT/p) for p in paths.values())
    for p in P("/proc").iterdir():
        if not p.name.isdigit() or int(p.name)==os.getpid():
            continue
        try:
            args=(p/"cmdline").read_bytes().replace(b"\0",b" ").decode(errors="replace")
            check(not re.search(r"(?:^|[ /])(?:train\w*|infer\w*|evaluate\w*|run_e1j_after_e1i)\.py\b| -m spherical_bev_fusion\.train",args),("job",p))
            if p.stat().st_uid!=os.getuid() or (p/"comm").read_text().strip() in ("(sd-pam)","systemd"):
                continue
            for f in [p/"cwd",*(p/"fd").iterdir()]:
                try:
                    loc=os.readlink(f)
                    check(not loc.startswith(targets),("open",p,loc))
                except FileNotFoundError:
                    continue
            for line in (p/"maps").read_text().splitlines():
                if str(ROOT) in line:
                    check(not any(q in line for q in targets),("mapped",p))
        except (FileNotFoundError,ProcessLookupError):
            continue

def unopened(q,s):
    # A write lease fails if any other open or mapping exists, independent of /proc visibility.
    fd=os.open(q,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    try:
        check(sig(os.fstat(fd))==sig(s),q)
        fcntl.fcntl(fd,fcntl.F_SETLEASE,fcntl.F_WRLCK)
        fcntl.fcntl(fd,fcntl.F_SETLEASE,fcntl.F_UNLCK)
    finally:
        os.close(fd)

def scan(entries):
    result={}
    seen=set()
    mt=mounts()
    dev=ROOT.stat().st_dev
    for uid,p in paths.items():
        x=entries[uid]
        for a in reversed(p.parents):
            check(stat.S_ISDIR(a.lstat().st_mode) and a.lstat().st_dev==dev and str(ROOT/a) not in mt,a)
        names=defaultdict(list)
        rows=[]
        def visit(q):
            s=q.lstat()
            check(s.st_dev==dev and str(ROOT/q) not in mt and s.st_ino not in seen,q)
            seen.add(s.st_ino)
            rows.append([str(q.relative_to(p)),*sig(s)])
            if stat.S_ISDIR(s.st_mode):
                check(uid not in W,q)
                for sub in sorted(q.iterdir()):
                    visit(sub)
            else:
                check(stat.S_ISREG(s.st_mode) and s.st_nlink==1,q)
                unopened(q,s)
                if uid not in W:
                    names[str(q.parent.relative_to(p))].append(q.name)
        visit(p)
        check(rows[0][1:]==x["stat"] and sum(a[6]*512 for a in rows)==x["size"],("stat",uid))
        if uid in W:
            check(len(rows)==1 and sha(p)==x["sha256"],uid)
        else:
            check(names==x["files"] and sum(map(len,names.values()))==x["count"] and digest(rows)==x["entries_sha256"],("manifest",uid))
        result[uid]={P(row[0]):row[1:] for row in rows}
    return result
def zips(entries, full):
    for uid in A:
        p=paths[uid]
        meta=entries[uid]["check"]
        z=p.parent/(p.parent.name+".zip")
        check(str(z)==meta["path"] and sig(z.lstat())==meta["stat"] and sha(z)==meta["sha256"],z)
        if not full:
            continue
        expected={str(P("sequences")/sub/name) for sub,ns in entries[uid]["files"].items() for name in ns}
        with zipfile.ZipFile(z) as f:
            files=[i for i in f.infolist() if not i.is_dir()]
            check(len(f.namelist())==len(set(f.namelist())) and len(files)==20351 and {i.filename for i in files}==expected,z)
            for i in files:
                check(re.fullmatch(r"sequences/(1[1-9]|2[01])/predictions/\d{6}\.label",i.filename),i.filename)
                q=p.parent/i.filename
                check(i.file_size==q.lstat().st_size,q)
                with f.open(i) as src,q.open("rb") as dst:
                    while block:=src.read(1048576):
                        check(dst.read(len(block))==block,q)
                    check(not dst.read(1),q)
        print(now(),uid,"20351 CRC + bytes PASS",flush=True)

def raw(entries):
    for uid in M:
        p=paths[uid]
        names=entries[uid]["files"]["."]
        ids={n[:-4] for n in names}
        check(all(re.fullmatch(r"\d{6}\.npz",n) for n in names),uid)
        for folder,ext in (("velodyne",".bin"),("labels",".label")):
            d=p.parent/folder
            check(stat.S_ISDIR(d.lstat().st_mode) and {q.stem for q in d.iterdir() if q.suffix==ext}==ids,d)
        for name in ids:
            a=(p.parent/"velodyne"/(name+".bin")).lstat()
            b=(p.parent/"labels"/(name+".label")).lstat()
            check(stat.S_ISREG(a.st_mode) and stat.S_ISREG(b.st_mode) and a.st_size==4*b.st_size>0 and b.st_size%4==0,name)
        pose=(p.parent/"poses.txt").read_text().splitlines()
        check(len(pose)==len(ids) and all(len(line.split())==12 for line in pose),uid)

def protect(entries):
    check_root()
    raw(entries)
    check(read(I/"results.json")=={"status":"interrupted","epoch":12,"next_batch":4093},"E1i")
    check(read(J/"auto_launch_state.json")["status"]=="cancelled" and (J/"auto_launch.cancel").is_file(),"cancel")
    check(not any((J/n).exists() for n in ("auto_launch.claim","train_log.txt","latest.path","results.json","epoch0_random_init.path","auto_training.log")),"E1j started")
    for f in ("smoke_pass.json","gpu_smoke_results.json"):
        check(read(J/f)["status"]=="PASS",f)
    v=read(J/"verification.json")
    check(v["cpu"]==v["gpu_smoke"]=="PASS" and len(v["hashes"])==57,"verification")
    check(all(sha(P(f))==h for f,h in v["hashes"].items()),"E1j hashes")
    check(v["cache_root"]==str(CACHE) and read(I/"verification.json")["cache_key"]==CACHE.name,"cache path")
    check(read(CACHE/"complete.json")==read(G/"verification.json")["cache"] and
          hashlib.sha256(json.dumps(read(CACHE/"spec.json"),sort_keys=True).encode()).hexdigest()==CACHE.name,"cache key")
    stats=[q.stat() for q in CACHE.rglob("*.npz")]
    check(len(stats)==19130 and sum(s.st_nlink>1 for s in stats)==5347,"cache size/links")
    for p,x in read(AUD/"deletion_manifest.json")["entries"].items():
        if x["id"] not in ORDER:
            check(sig(P(p).lstat())==x["stat"] and sha(P(p))==x["sha256"],p)
    # Hash metadata for all retained research trees. Parent directory timestamps necessarily change.
    summary={}
    for n in ("logs","log_pointnet","log_old","hirobe","spherical_bev_fusion","lib","config","scripts",
              "SemanticKitti","output","point_encoder_runs","copy_paste_database","copy_paste_database_e0c_trainonly","copy_paste_database_e1e_new4_trainonly","analysis"):
        h=hashlib.sha256()
        count=0
        for current,ds,fs in os.walk(n):
            root=P(current)
            ds[:]=sorted(k for k in ds if root/k not in paths.values() and ROOT/root/k!=D)
            for k in sorted(fs):
                q=root/k
                if q in paths.values():
                    continue
                h.update(repr((str(q),sig(q.lstat()))).encode())
                count+=1
        summary[n]=[count,h.hexdigest()]
    for row in csvrows("protected_files_final.csv"):
        p=P(row["パス"])
        if str(p).startswith("C:"):
            check(VHD.is_file(),"VHD")
        elif not p.is_dir():
            summary[str(p)]=sig(p.lstat())
    summary["latest_sha256"]=sha(I/"latest.path")
    summary["arm_sha256"]=sha(P("scripts/run_e1j_after_e1i.py"))
    return summary

def usage():
    result={}
    for key,p in (("WSL","/"),("C:","/mnt/c")):
        v=os.statvfs(p)
        result[key+"空き"]=v.f_bavail*v.f_frsize
        result[key+"使用"]=(v.f_blocks-v.f_bfree)*v.f_frsize
    result["ext4.vhdx"]=VHD.stat().st_size
    for line in subprocess.check_output(["du","-x","-B1","-d1","."],text=True).splitlines():
        b,n=line.split("\t",1)
        if n in (".","./output","./logs","./log_pointnet","./log_old","./SemanticKitti"):
            result[n]=int(b)
    result["multiframe_1past 00〜10"]=sum(int(subprocess.check_output(["du","-B1","-s",str(paths[k])]).split()[0]) for k in M if paths[k].exists())
    return result

@contextmanager
def directory(p):
    fd=os.open(ROOT,dirs)
    try:
        for part in p.parts:
            check(part not in (".","..","/"),part)
            child=os.open(part,dirs,dir_fd=fd)
            os.close(fd)
            fd=child
        yield fd
    finally:
        os.close(fd)

def remove_verified(uid,tree,log,counter):
    base=paths[uid]
    with directory(base.parent) as parent:
        def delete(fd,name,rel):
            path=base/rel
            expected_stat=tree[rel]
            def current():
                return sig(os.stat(name,dir_fd=fd,follow_symlinks=False))
            check(current()==expected_stat,path)
            if stat.S_ISDIR(expected_stat[2]):
                check(uid in A+M,path)
                child=os.open(name,dirs,dir_fd=fd)
                try:
                    check(sig(os.fstat(child))==expected_stat,path)
                    for sub in sorted(os.listdir(child)):
                        check(rel/sub in tree,path/sub)
                        delete(child,sub,rel/sub)
                    check(not os.listdir(child) and current()[:3]==expected_stat[:3],path)
                finally:
                    os.close(child)
                os.rmdir(name,dir_fd=fd)
                kind="directory"
            else:
                check(stat.S_ISREG(expected_stat[2]) and expected_stat[3]==1 and current()==expected_stat,path)
                unopened(path,os.stat(name,dir_fd=fd,follow_symlinks=False))
                check(current()==expected_stat,path)
                os.unlink(name,dir_fd=fd)
                kind="file"
                counter[uid]+=1
            log.writerow([now(),uid,kind,str(path),expected_stat[5]*512])
        delete(parent,base.name,P("."))
def main():
    check(__debug__ and sys.argv[1:] in (["--inspect"],["--approved-24"]), "explicit mode required")
    host()
    entries=inventory()
    if sys.argv[1]=="--inspect":
        print("PRECHECK",len(entries))
        scan(entries)
        print("PROTECTION",protect(entries)["latest_sha256"])
        return
    write("approved_manifest.json",json.dumps(dict(root=str(ROOT),audit=PINS,order=ORDER,entries=entries),ensure_ascii=False,separators=(",",":")))
    total=sum(x["size"] for x in entries.values())
    counter=Counter()
    done=[]
    verified=False
    checked=False
    before={}
    after={}
    result="未実施"
    failure=""
    with (D/"deleted_files.csv").open("x",buffering=1) as stream,(D/"deletion_errors.log").open("x") as err:
        log=csv.writer(stream)
        log.writerow(["JST","ID","type","path","bytes"])
        try:
            before=usage()
            original=protect(entries)
            print(now(),"retained metadata",original["latest_sha256"],flush=True)
            scan(entries)
            zips(entries,True)
            zips(entries,False)
            check_root()
            trees=scan(entries)
            host()
            check(all(sig(paths[u].lstat())==entries[u]["stat"] for u in ORDER),"final stats")
            write("dry_run_report.md",f"""# Dry-run PASS {now()}
監査SHA-256 4件一致。承認24件、A 4組81,404件（ZIP SHA・全CRC・パス・サイズ・全バイト一致）、1past 11系列23,201件（元点・ラベル長、poses確認）、検証重み9件のみ。
通常ファイル104,614件、{total} bytes、{total/GB:.6f} GiB。
保護競合・未承認・Git追跡・リンク/別マウント・特殊ファイル・manifest不一致は各0。WSL可視範囲のプロセス・同一ユーザーのfd/cwd/mapsで使用検出なし（システムサービス、別OS内部は検査外）。""")
            checked=True
            print(now(),"DRY PASS",total,flush=True)
            for uid in ORDER:
                check(not any(m==str(ROOT/paths[uid]) or m.startswith(str(ROOT/paths[uid])+"/") for m in mounts()),uid)
                remove_verified(uid,trees[uid],log,counter)
                stream.flush()
                os.fsync(stream.fileno())
                check(counter[uid]==entries[uid]["count"] and not os.path.lexists(paths[uid]),uid)
                done.append(uid)
                print(now(),uid,counter[uid],flush=True)
            zips(entries,False)
            final=protect(entries)
            check(original==final,"retained metadata differs "+str([k for k in original if original[k]!=final.get(k)][:10]))
            verified=True
            result=f"""PASS。保護ツリーの通常ファイル名・メタデータ指紋一致。B021〜B035はSHA-256一致。4 ZIPのSHA-256一致。E.1i latest前後 {original['latest_sha256']}、interrupted epoch 12 next_batch 4093。E.1j検証57件一致、GPU Smoke PASS、待機cancelled。自動起動スクリプト {original['arm_sha256']}。現行キャッシュ19,130件、共有5,347件、spec・complete・管理情報とメタデータ一致。全レコードの内容CRC再検査、学習再開試験は未実施。\n\n保護ツリー別 [件数, SHA-256]：\n{json.dumps({k:v for k,v in final.items() if isinstance(v,list) and len(v)==2},indent=2)}"""
        except BaseException as e:
            failure=repr(e)
            traceback.print_exc(file=err)
            print("STOP",failure,flush=True)
            if not checked and not (D/"dry_run_report.md").exists():
                write("dry_run_report.md","# 未合格・削除開始なし\n"+failure)
        with (D/"skipped_files.csv").open("x") as f:
            w=csv.writer(f)
            w.writerow(["ID","path","remaining","reason"])
            for uid in ORDER:
                if uid not in done:
                    w.writerow([uid,str(paths[uid]),entries[uid]["count"]-counter[uid],failure])
        write("protected_files_verification.md","# 保護確認\n"+result+"\n"+failure)
        after=usage()
        table=["# 容量比較（GiB）","|項目|前|後|後−前|","|---|---:|---:|---:|"]
        for k,v in before.items():
            table.append(f"|{k}|{v/GB:.6f}|{after[k]/GB:.6f}|{(after[k]-v)/GB:+.6f}|")
        write("disk_usage_before_after.md","\n".join(table)+"\n測定時点の差。実行記録の増加や他処理を含む。C:の変動は回収量とは断定できない。")
        text=f"""{start} → {now()}。Dry-run={checked}、保護再照合={verified}。完了{len(done)}件、通常ファイル{sum(counter.values())}件。完了IDの割当合計 {sum(entries[u]['size'] for u in done)/GB:.6f} GiB。詳細はdeleted_files.csv、未完はskipped_files.csv。
{failure}
"""+"\n".join(f"- {uid} {paths[uid]}: {counter[uid]} 件、完了={uid in done}" for uid in ORDER)
        write("cleanup_execution_report.md","# 限定整理\n"+text)
        write("WORK_STATUS.md","# 作業記録\n"+text+"\nE.1i・E.1j復旧、WSL停止・TRIM・圧縮なし。次工程は別途指示待ち。")
        check(verified and len(done)==24,"停止")
if __name__=="__main__":
    main()
