"""Dry run. Temporary files only; never spawn a trainer or query CUDA."""
import csv
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import run_e1j_after_e1i as q


def put(p,obj):
    p.write_text(json.dumps(obj))


class Handoff(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        p=Path(tmp.name)
        settings=patch.multiple(q,I=p/"i",J=p/"j",ROOT=p)
        settings.start()
        self.addCleanup(settings.stop)
        self.i=q.I
        self.j=q.J
        q.I.mkdir()
        q.J.mkdir()
        (q.I/"run.lock").touch()
        self.floor=time.time()-1
        self.history=[dict(epoch=n,scans=4071,validation_standard="D",class_iou=dict.fromkeys(map(str,range(19)),0),
                           **dict.fromkeys(q.BEST,n/100)) for n in range(21)]
        best={k:dict(score=.2,epoch=20) for k in q.BEST}
        put(q.I/"results.json",dict(status="comparison_paused",completed_epoch=20,best=best))
        put(q.I/"training_history.json",self.history)
        put(q.I/"comparison_epoch20.json",dict(best=best,last=self.history[-1]))
        put(q.I/"coverage_progress.json",dict(epoch=20,next_batch=0,complete=True,cumulative=[dict(registered=9,pasted=9)]))
        for f in [*q.BEST.values(),"latest.path"]:
            (q.I/f).write_bytes(b"mock")
        for f in ("by_epoch","cumulative"):
            (q.I/f"donor_coverage_{f}.csv").write_text("epoch,learning_id\n"+"".join(
                f"{e},{i}\n" for e in range(21) for i in q.IDS))
        (q.I/"copy_paste_statistics.csv").write_text("epoch,scans\n"+"".join(f"{e},19128\n" for e in range(21)))
        (q.I/"donor_usage_counts.csv").write_text("epoch,cumulative_pasted\n"+"20,1\n"*9)

    def test_finished(self):
        self.assertEqual(q.finish(q.I,self.floor),self.history)

    def test_checkpoint_readback(self):
        import torch
        put(q.I/"training_config.yaml",{})
        state=dict(experiment="E.1i",epoch=20,next_epoch=21,next_batch=0,partial=None,
                   history=self.history,arch_cfg={},scheduler={"last_epoch":21},
                   optim={"state":{0:{"step":21*6376}}},coverage={"epoch":20},
                   model={"x":torch.ones(1)},model_train=True,model_ema=True,
                   scaler=True,rng=True,cp_counts=True)
        for metric,name in q.BEST.items():
            torch.save(dict(state,selection=metric),q.I/name)
        torch.save(state,q.I/"latest.path")
        q.checkpoint(q.I,self.history)
        torch.save(dict(state,next_batch=1),q.I/"latest.path")
        with self.assertRaisesRegex(ValueError,"checkpoint state"):
            q.checkpoint(q.I,self.history)

    def test_wait(self):
        p={"pid":1}
        with patch.object(q,"proc",side_effect=[p,None]),patch.object(time,"sleep") as sleep:
            q.wait_for_process(p)
            sleep.assert_called_once_with(45)

    def test_reuse_pid(self):
        with patch.object(q,"proc",return_value={"pid":1,"start_ticks":2}),self.assertRaises(ValueError):
            q.wait_for_process({"pid":1,"start_ticks":1})

    def test_partial(self):
        put(q.I/"results.json",dict(status="interrupted",completed_epoch=12))
        with self.assertRaises(ValueError): q.finish(q.I,0)

    def test_missing(self):
        (q.I/"best_cp9.path").unlink()
        with self.assertRaises(OSError): q.finish(q.I,0)

    def test_stale(self):
        os.utime(q.I/"results.json",(1,1))
        with self.assertRaises(ValueError): q.finish(q.I,self.floor)

    def test_smoke_and_config(self):
        prefix=patch.object(q.sys,"prefix",str(q.ROOT/".venv"))
        prefix.start()
        self.addCleanup(prefix.stop)
        put(q.J/"verification.json",dict(cpu="PASS",gpu_smoke="FAIL",hashes={}))
        for f in ("smoke_pass.json","gpu_smoke_results.json"):
            put(q.J/f,dict(status="PASS",output="sm",hashes={}))
        with self.assertRaisesRegex(ValueError,"smoke"): q.verify()
        (q.ROOT/"sm").mkdir()
        put(q.ROOT/"sm/passed.json",q.read(q.J/"gpu_smoke_results.json"))
        put(q.J/"verification.json",dict(cpu="PASS",gpu_smoke="PASS",hashes={}))
        put(q.I/"training_config.yaml",dict(copy_paste=dict(probability=.25)))
        put(q.J/"training_config.yaml",dict(copy_paste=dict(probability=.25)))
        with self.assertRaisesRegex(ValueError,"recipe drift"): q.verify()

    def test_gpu(self):
        with patch.object(q.subprocess,"check_output",side_effect=["123","NVIDIA GeForce RTX 5060 Ti,15000,0"]):
            with self.assertRaisesRegex(ValueError,"GPU busy"): q.gpu()

    def test_space(self):
        from types import SimpleNamespace
        with patch.object(q.shutil,"disk_usage",return_value=SimpleNamespace(free=1)):
            with self.assertRaisesRegex(ValueError,"disk"): q.disk()

    def test_duplicate(self):
        with q.lock(q.J/"auto_launch.lock"), self.assertRaises(BlockingIOError):
            q.lock(q.J/"auto_launch.lock")
        (q.J/"auto_launch.claim").touch()
        with self.assertRaises(ValueError): q.idle()

    def test_cancel(self):
        with patch.object(q.sys,"argv",["watch","cancel"]): q.main()
        with self.assertRaisesRegex(ValueError,"cancelled"): q.idle()

    def test_error_and_state(self):
        with patch.object(q.sys,"argv",["watch","arm"]),patch.object(q,"verify",side_effect=ValueError("bad inputs")):
            with self.assertRaises(ValueError): q.main()
            self.assertIn("bad inputs",q.read(q.J/q.STATE)["reason"])
            with self.assertRaisesRegex(ValueError,"previous state"): q.main()

    def test_dry_launch(self):
        with patch.object(q,"verify",return_value={}),patch.object(q,"target",return_value=(None,{"unix_time":0})), \
             patch.object(q.subprocess,"run") as inspect,patch.object(q,"gpu"),patch.object(q.subprocess,"Popen") as launch:
            child=launch.return_value
            child.pid=100
            child.poll.return_value=0
            child.wait.return_value=1
            with self.assertRaisesRegex(ValueError,"trainer failed"): q.run()
            self.assertTrue(inspect.called)
            launch.assert_called_once()
            self.assertEqual(launch.call_args.args[0][-1],"--scratch")


if __name__=="__main__":
    unittest.main(verbosity=2)
