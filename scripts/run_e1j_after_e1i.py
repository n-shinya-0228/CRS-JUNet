"""One-shot weekend handoff. Run with .venv/bin/python -B from repository root."""
import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
I = ROOT / "logs/SJNet3_PointNet_stepE1i_optimized_regularization"
J = ROOT / "logs/SJNet3_PointNet_stepE1j_cp_restore"
PY = ROOT / ".venv/bin/python"
CMD = [str(PY), "-Bu", "train_pointnet_e1j.py", "--scratch"]
BEST = {"miou":"best_val.path","miou_small7":"best_small7.path","miou_cp9":"best_cp9.path"}
IDS = {2,3,4,5,6,7,8,18,19}
STATE = "auto_launch_state.json"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as f:
        digest=hashlib.sha256()
        for block in iter(lambda:f.read(1048576),b""):
            digest.update(block)
        return digest.hexdigest()


def now():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def log(event, **info):
    line = json.dumps(dict(time=now(), event=event, **info),ensure_ascii=False)
    with (J/"auto_launch.log").open("a") as f:
        print(line,file=f,flush=True)
    print(line,flush=True)


def state(status, **details):
    row = dict(status=status, watcher=os.getpid(), time=now(), **details)
    tmp = J/(STATE+".tmp")
    with tmp.open("w") as f:
        json.dump(row,f,indent=2)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(J/STATE)
    log("state", **{k:v for k,v in row.items() if k!="time"})


def lock(path):
    f = path.open("a")
    try:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except Exception:
        f.close()
        raise
    return f


def proc(pid):
    p = Path("/proc")/str(pid)
    try:
        stat = (p/"stat").read_text().rsplit(")",1)[1].split()
        if stat[0]=="Z":
            return None
        args = (p/"cmdline").read_bytes().decode().strip("\0").split("\0")
        return dict(pid=pid,start_ticks=int(stat[19]),cwd=str((p/"cwd").readlink()),args=args)
    except (ProcessLookupError,FileNotFoundError):
        return None


def target():
    ev = json.loads((I/"amp_events.jsonl").read_text().splitlines()[-1])
    p = proc(ev["pid"])
    if p:
        require(p["cwd"]==str(ROOT) and p["args"][1:]==["-Bu","train_pointnet_e1i.py","--resume"]
                and (ROOT/p["args"][0]).resolve()==PY.resolve(),"unexpected E.1i process")
        require(ev["event"]=="update_ok" and math.isfinite(ev["loss"]) and
                0<=time.time()-ev["unix_time"]<3600,"no recent healthy update")
    return p,ev


def idle():
    require(not (J/"auto_launch.cancel").exists(),"cancelled")
    require(not (J/"auto_launch.claim").exists(),"previous launch claim")
    require(not any(J.glob("*.path")) and not any((J/f).exists() for f in (
        "metadata.json","train_log.txt","console.log","training_history.json","results.json",
        "amp_events.jsonl","tb_view","auto_training.log")),"E.1j already started")
    with lock(J/"run.lock"):
        pass


def disk():
    free = {str(p):shutil.disk_usage(p).free for p in (J,Path("/mnt/c"))}
    log("free_bytes",values=free)
    require(min(free.values())>=6*2**30,"low disk space")


def verify():
    require(Path(sys.executable)==PY and sys.prefix==str(ROOT/".venv"),"wrong Python")
    v=read(J/"verification.json")
    marker=read(J/"smoke_pass.json")
    result=read(J/"gpu_smoke_results.json")
    require(v["cpu"]==v["gpu_smoke"]==result["status"]==marker["status"]=="PASS"
            and marker["hashes"]==v["hashes"] and marker["output"]==result["output"]
            and read(ROOT/result["output"]/"passed.json")==result,"invalid smoke evidence")
    for file,digest in v["hashes"].items():
        require(sha(ROOT/file)==digest,"changed input "+file)
    a=yaml.safe_load((I/"training_config.yaml").read_text())
    a["copy_paste"]["probability"]=.5
    require(a==yaml.safe_load((J/"training_config.yaml").read_text()) and
            sha(I/"dataset_config.yaml")==sha(J/"dataset_config.yaml"),"recipe drift")
    c,t=a["copy_paste"],a["train"]
    require((c["enabled"],c["max_objects_per_scan"],c["search_budget"],a["cell_dropout"],
             a["comparison_end_epoch"],a["validation_standard"])==
            (True,3,24,{"rate":.05,"probability":.5},20,"D"),"CP/dropout/validation mismatch")
    require([t[k] for k in ("w_decay","batch_size","seed","max_epochs","wup_epochs","cos_epochs","lr")]==
            [.01,3,0,70,5,65,.002] and not t["early_stopping"]["enabled"],"train mismatch")
    cache=ROOT/v["cache_root"]
    spec=read(cache/"spec.json")
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    require(key==cache.name==v["cache_key"] and read(cache/"complete.json")["scans"]==19130
            and spec["encoder"]==sha(ROOT/a["dataset"]["pointnet"]["encoder"]),"cache mismatch")
    for seq in range(11):
        base=ROOT/"SemanticKitti/sequences"/f"{seq:02}"
        folders=[base/"polar_512_prlb",base/"pointnet_16ch"] if seq==8 else [
            base/"velodyne",base/"labels",cache/f"{seq:02}"]
        for folder in folders:
            require(folder.is_dir() and any(folder.iterdir()),"missing data "+str(folder))
    for k in ("donor_database","new_database"):
        require((ROOT/c[k]/"manifest.json").is_file(),"donor DB missing")
    disk()
    files=["verification.json","smoke_pass.json","gpu_smoke_results.json","training_config.yaml","dataset_config.yaml"]
    return {f:sha(J/f) for f in files}


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def finish(p, floor):
    result=read(p/"results.json")
    require(result["status"]=="comparison_paused" and result["completed_epoch"]==20,"not comparison_paused 20")
    history=read(p/"training_history.json")
    require([r["epoch"] for r in history]==list(range(21)) and all(
        r["scans"]==4071 and r["validation_standard"]=="D" and len(r["class_iou"])==19 for r in history),
        "incomplete validation history")
    cmp=read(p/"comparison_epoch20.json")
    require(cmp["last"]==history[-1] and cmp["best"]==result["best"],"comparison mismatch")
    for k,file in BEST.items():
        b=max(history,key=lambda r:r[k])
        require(result["best"][k]==dict(epoch=b["epoch"],score=b[k]) and (p/file).stat().st_size>0,file)
    progress=read(p/"coverage_progress.json")
    require(progress["complete"] and progress["epoch"]==20 and progress["next_batch"]==0,"coverage incomplete")
    cp=rows(p/"copy_paste_statistics.csv")
    require([int(r["epoch"]) for r in cp]==list(range(21)) and all(int(r["scans"])==19128 for r in cp),"CP scans")
    for kind in ("by_epoch","cumulative"):
        coverage=rows(p/f"donor_coverage_{kind}.csv")
        require({(int(r["epoch"]),int(r["learning_id"])) for r in coverage}==
                {(e,k) for e in range(21) for k in IDS},"coverage CSV")
    usage=rows(p/"donor_usage_counts.csv")
    require(len(usage)==sum(r["registered"] for r in progress["cumulative"])>0
            and all(int(r["epoch"])==20 for r in usage)
            and sum(int(r["cumulative_pasted"]) for r in usage)==sum(r["pasted"] for r in progress["cumulative"]),
            "usage mismatch")
    for f in ("results.json","latest.path","comparison_epoch20.json","training_history.json",
              "coverage_progress.json","copy_paste_statistics.csv","donor_usage_counts.csv"):
        require((p/f).stat().st_mtime>=floor,"stale "+f)
    require(not list(p.glob("*.tmp")),"pending temporary files")
    return history


def checkpoint(p,history):
    # In a separate CPU process, never initialize CUDA or keep torch in the waiter.
    import torch
    import zipfile
    for name in ["latest.path",*BEST.values()]:
        with zipfile.ZipFile(p/name) as z:
            require(z.testzip() is None,"checkpoint CRC "+name)
        s=torch.load(p/name,map_location="cpu",mmap=True,weights_only=False)
        epoch=20 if name=="latest.path" else history_index(name,history)
        require(s["experiment"]==("E.1i" if p==I else "E.1j") and s["epoch"]==epoch and
                s["next_epoch"]==epoch+1 and s["next_batch"]==0 and s["partial"] is None and
                s["history"]==history[:epoch+1] and s["arch_cfg"]==yaml.safe_load((p/"training_config.yaml").read_text())
                and all(s[k] for k in ("model","model_train","model_ema","optim","scheduler","scaler","rng","coverage","cp_counts")),
                "checkpoint state "+name)
        if name=="latest.path":
            require(s["scheduler"]["last_epoch"]==21 and int(next(iter(s["optim"]["state"].values()))["step"])==21*6376
                    and s["coverage"]["epoch"]==20,"resume state")
        else:
            require(BEST[s["selection"]]==name,"selection")
        del s


def history_index(name,history):
    metric=next(k for k,v in BEST.items() if v==name)
    return max(history,key=lambda r:r[metric])["epoch"]


def gpu():
    def query(arg):
        return subprocess.check_output(["nvidia-smi",arg,"--format=csv,noheader,nounits"],text=True,timeout=15).strip()
    procs=query("--query-compute-apps=pid")
    name,free,util=[x.strip() for x in query("--query-gpu=name,memory.free,utilization.gpu").split(",")]
    log("gpu",name=name,free_MiB=free,util=util,processes=procs)
    require(not procs and int(free)>=14700 and int(util)<20 and name=="NVIDIA GeForce RTX 5060 Ti","GPU busy or incompatible")


def validate(p,floor):
    for attempt in range(3):
        try:
            finish(p,floor)
            break
        except (ValueError,OSError,KeyError) as exc:
            log("save_check",error=str(exc))
            if attempt==2: raise
            time.sleep(10)
    subprocess.run([str(PY),"-B",__file__,"--inspect",p.name],check=True,timeout=240,
                   env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1"))
    log("final_files_verified",run=p.name,next_epoch=21)


def wait_for_process(p):
    while p:
        current=proc(p["pid"])
        if not current: break
        require(current==p,"PID reused or executable changed")
        require(not (J/"auto_launch.cancel").exists(),"cancelled")
        time.sleep(45)


def run():
    idle()
    pinned=verify()
    p,ev=target()
    floor=ev["unix_time"]
    if not p:
        finish(I,floor)
    state("waiting",target=str(I),identity=p,last_update=ev,pins=pinned)
    wait_for_process(p)
    log("exit_detected",target=I.name)
    # Hold the existing E.1i lock throughout handoff to exclude a concurrent resume.
    with (I/"run.lock").open("r") as old:
        fcntl.flock(old,fcntl.LOCK_EX|fcntl.LOCK_NB)
        validate(I,floor)
        idle()
        require(verify()==pinned,"verification files changed")
        gpu()
        with lock(J/"auto_launch.control"):
            idle()
            with (J/"auto_launch.claim").open("x") as f:
                f.write(now())
            state("launching",cmd=CMD)
            started=time.time()
            with (J/"auto_training.log").open("x") as stream:
                child=subprocess.Popen(CMD,stdout=stream,stderr=subprocess.STDOUT)
            state("spawned",pid=child.pid,cmd=CMD)
    for _ in range(30):
        if child.poll() is not None: break
        if (J/"latest.path").exists() and (J/"coverage_progress.json").exists():
            state("running",pid=child.pid,cmd=CMD,first_checkpoint=True)
            break
        time.sleep(5)
    code=child.wait()
    log("training_exit",pid=child.pid,code=code)
    require(code==0,"trainer failed; see auto_training.log")
    validate(J,started)
    state("comparison_paused",pid=child.pid,completed_epoch=20)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["arm","cancel"],nargs="?")
    parser.add_argument("--inspect",choices=[I.name,J.name])
    args=parser.parse_args()
    if args.inspect:
        p=I if args.inspect==I.name else J
        sys.path.insert(0,str(ROOT))
        import train_pointnet_e1j as j
        arch,data,hashes=j.recipe()
        require(hashes==read(J/"verification.json")["hashes"] and arch==yaml.safe_load((J/"training_config.yaml").read_text())
                and data==yaml.safe_load((J/"dataset_config.yaml").read_text()),"runtime recipe changed")
        cache=read(J/"verification.json")["cache_root"]
        spec=read(ROOT/cache/"spec.json")
        require(spec["torch"]==str(j.torch.__version__),"torch changed")
        j.prior.baseline.cache_location(spec,19130)
        checkpoint(p,read(p/"training_history.json"))
        return
    if args.mode=="cancel":
        with lock(J/"auto_launch.control"):
            require(not (J/"auto_launch.claim").exists(),"already claimed; check training PID")
            (J/"auto_launch.cancel").touch()
            log("cancel_requested")
        return
    require(args.mode=="arm","specify arm or cancel")
    with lock(J/"auto_launch.lock"):
        require(not (J/STATE).exists(),"previous state exists; inspect manually")
        try:
            run()
        except Exception as exc:
            state("cancelled" if str(exc)=="cancelled" else "blocked",reason=repr(exc))
            raise


if __name__=="__main__":
    os.chdir(ROOT)
    main()
