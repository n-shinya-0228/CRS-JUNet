"""CPU-only regression and archive checks; no training or full validation."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
import torch
import evaluate as h
from evaluate_pointnet_fixed_alpha_sensitivity import original_predictions

torch.set_num_threads(1)


def logits(ids):
    return torch.nn.functional.one_hot(ids, 20).movedim(-1,1).float()


class Audit(unittest.TestCase):
    def test_variants_and_independence(self):
        pred = torch.arange(20).view(1,4,5)
        scores = logits(pred)
        saved = scores.clone()
        outputs = h.variants(scores, torch.ones_like(pred,dtype=torch.bool))
        for k, rules in {"A":{7:2,8:3},"B":{7:2},"C":{8:3},"D":{}}.items():
            self.assertEqual(outputs[k].flatten().tolist(), [rules.get(i,i) for i in range(20)])
        outputs["A"].zero_()
        self.assertEqual(outputs["B"].flatten()[7],2)
        self.assertEqual(len({v.data_ptr() for v in outputs.values()}),4)
        self.assertTrue(torch.equal(saved,scores))

    def test_boundary_and_reference(self):
        vals = torch.tensor([[[-.801,-.8,-.799]]])
        scores = logits(torch.full_like(vals,7,dtype=torch.long))
        self.assertEqual(h.variants(scores,vals < -.8)["A"].tolist(),[[[2,7,7]]])
        x = torch.zeros(1,24,1,3)
        x[:,0] = (vals-1)/5
        torch.testing.assert_close(h.height(x),vals)
        for i in (7,8):
            scores = logits(torch.full_like(vals,i,dtype=torch.long))
            self.assertTrue(torch.equal(h.variants(scores,h.height(x)<-.8)["A"],original_predictions(scores,x)))

    def test_counts_and_ignore(self):
        y=torch.zeros((1,512,512),dtype=torch.long)
        p=torch.zeros_like(y)
        y[0,0,:9]=torch.tensor([7,2,1,0,8,3,0,7,2])
        p[0,0,:9]=torch.tensor([7,7,7,7,8,8,8,0,2])
        low=torch.ones_like(y,dtype=torch.bool)
        low[0,0,8]=False
        counts=h.Counts()
        counts.update(logits(p),low,y)
        report=counts.finish(1)
        a=report["conditions"]["A"]
        self.assertEqual(a["rewrites"]["7_to_2"]["source_fp_removed"],2)
        self.assertEqual(a["rewrites"]["7_to_2"]["source_tp_lost"],1)
        self.assertEqual(a["rewrites"]["7_to_2"]["correct_after"],1)
        self.assertEqual(a["rewrites"]["8_to_3"]["ignored"],1)
        self.assertEqual(report["target_height"]["bicycle"]["fraction_below"],.5)
        self.assertEqual(report["target_height"]["bicyclist"]["support"],1)
        for k,pr in h.variants(logits(p),low).items():
            ev=h.iouEval(20,torch.device("cpu"),[0])
            ev.addBatch(pr,y)
            v=report["conditions"][k]
            self.assertEqual(v["confusion_pred_by_gt"],ev.conf_matrix.tolist())
            self.assertAlmostEqual(v["accuracy"],float(ev.getacc()))
            self.assertAlmostEqual(v["miou"],float(ev.getIoU()[0]))
        self.assertAlmostEqual(a["classes"]["bicycle"]["iou"],.5)
        self.assertAlmostEqual(a["classes"]["bicycle"]["precision"],.5)
        self.assertEqual(a["classes"]["bicycle"]["recall"],1)

    def test_groups(self):
        cm=np.zeros((20,20),dtype=np.int64)
        for i in range(1,20):
            cm[i,i]=i
            cm[i,1 if i!=1 else 9]=1
        m=h.metrics(cm)
        for key,ids in [("CP5",[2,3,4,5,6]),("CP9",[2,3,4,5,6,7,8,18,19]),
                        ("Small7",[2,3,6,7,8,18,19])]:
            self.assertAlmostEqual(m[key],sum(i/(i+1) for i in ids)/len(ids))

    def test_resume(self):
        with tempfile.TemporaryDirectory(dir=h.HERE) as tmp:
            p=Path(tmp)/"report.json"
            identity=dict(limit=0,checkpoint="a",files={"evaluate.py":"b","config":"c"})
            h.save(p,dict(complete=True,route="8ch",scans=4071,conditions=dict.fromkeys("ABCD"),
                          identity=identity,status="pass"))
            self.assertTrue(h.reusable(p,"8ch",identity))
            for patch in [dict(limit=3),dict(checkpoint="d"),dict(files={"evaluate.py":"x","config":"c"}),
                          dict(files={"evaluate.py":"b","config":"x"})]:
                with self.assertRaises(ValueError):h.reusable(p,"8ch",dict(identity,**patch))
            with self.assertRaises(ValueError):h.reusable(p,"C.2",identity)
            p.write_text(p.read_text().replace("4071","3000"))
            with self.assertRaises(ValueError):h.reusable(p,"8ch",identity)

    def test_d2_forward_counts(self):
        x=torch.zeros(1,24,1,3)
        x[:,23,0,:2]=1
        first=logits(torch.tensor([[[7,8,7]]]))
        two=Mock(return_value={"logits":first})
        single=Mock(return_value={"logits":first})
        out=dict(h.infer({"two":two,"single":("C.2",single)},x,h.D2))
        self.assertEqual(set(out),{"stage1","C.2",*h.D2})
        self.assertEqual((single.call_count,two.call_count),(1,3))
        torch.testing.assert_close(two.call_args_list[1].args[1],torch.tensor([[[[.8,1.2,1.2]]]]))
        torch.testing.assert_close(two.call_args_list[2].args[1],h.build_alpha_maps(first,x[:,23:])[1])

    def test_archives_and_routes(self):
        routes=[]
        for g in h.PLAN["groups"]:
            ref=g["checkpoint_ref"]
            state=h.checkpoint(ref)
            for name in g["outputs"]:
                self.assertEqual(ref,h.RUNS[name]["checkpoint_ref"])
                routes.append(name)
            self.assertFalse(h.build(ref,state,"cpu").training)
            if ref=="C.2":
                self.assertFalse(h.build(ref,state,"cpu",True).training)
            h.fingerprint(ref,torch.device("cpu"),0)
        self.assertCountEqual(routes,h.RUNS.keys())
        self.assertEqual(len(set(h.MAN["checkpoints"][k]["sha256"] for k in h.MAN["checkpoints"])),9)

    def test_cache_and_hand(self):
        ids=h.check_cache()
        old=h.dataset("8ch")
        for ref in ("C.2","E.1g"):
            ds=h.dataset(ref)
            self.assertEqual([Path(p) for p in ds.scan_files],old.scan_files)
            for i in [0,2035,4070]:
                a,b=old[i],ds[i]
                self.assertEqual(ids[i],a[4]+"/"+a[5])
                self.assertTrue(torch.equal(a[0],b[0][:7]))
                for j in (1,2,14): self.assertTrue(torch.equal(a[j],b[j]))

    @torch.inference_mode()
    def test_real_cpu_paths(self):
        # Keep the angular extent required by circular ASPP padding.
        for ref in ("8ch","C.2","E.1g"):
            state=h.checkpoint(ref)
            models={"single":(ref,h.build(ref,state,"cpu"))}
            if ref=="C.2":
                models["two"]=h.build(ref,state,"cpu",True)
            feat,mask,*_=h.dataset(ref)[0]
            x=torch.cat((feat,mask.float()))[None,:,:64].contiguous()
            out=dict(h.infer(models,x,h.D2))
            if ref=="C.2":
                hard,soft=h.build_alpha_maps(out["stage1"],x[:,23:])
                for name,alpha in [("D2_Hard",hard),("D2_Soft",soft)]:
                    self.assertTrue(torch.equal(out[name],models["two"](x,alpha)["logits"]))
            for z in out.values():
                self.assertTrue(torch.isfinite(z).all())
                a=h.variants(z,h.height(x)<-.8)["A"]
                self.assertTrue(torch.equal(a,original_predictions(z,x)))

    def test_d2_saved_confusions(self):
        old=h.read((h.ROOT/h.MAN["D2"]["metadata"]).with_name("results.json"))["results"]
        for ref in old.values():
            result=h.metrics(np.array(ref["confusion_matrix"]))
            self.assertTrue(h.compare(result,ref)["passed"])
            self.assertAlmostEqual(result["miou"],ref["miou"],places=12)

if __name__=="__main__":
    unittest.main(verbosity=2)
