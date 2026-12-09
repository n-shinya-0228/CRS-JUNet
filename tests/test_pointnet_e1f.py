import copy
import unittest

from train_pointnet_paper_e1f import BEST, Trainer, best_metrics, group_scores, tagged_collate, torch
from lib.utils.donor_coverage_e1f import Coverage, NAMES


def groups():
    return {c:[dict(donor_id=f"{c}/a"),dict(donor_id=f"{c}/b")] for c in NAMES}


def event(coverage,epoch,sel,ok,attempt=True):
    from collections import Counter
    cl=lambda ds:dict(Counter(d.split("/")[0] for d in ds))
    coverage.add(epoch,sel,ok,dict(class_attempts=cl(sel),class_successes=cl(ok),attempted_scans=int(attempt)))


class Samples(torch.utils.data.Dataset):
    def __len__(self):
        return 12

    def __getitem__(self,i):
        return dict(index=i,ok=["2/a"] if i%3==1 else [],sel=["2/a","2/b"])


class CoverageTests(unittest.TestCase):
    def test_failed_and_repeat_and_resume(self):
        a=Coverage(groups())
        event(a,0,["2/b"],[]);event(a,0,[],[],False)
        for _ in range(3):event(a,0,["2/a","2/a"],["2/a"])
        b=Coverage(groups());b.restore(copy.deepcopy(a.state()))
        event(b,1,["2/b","3/a","4/a"],["2/b","3/a","4/a"])
        r=next(b.rows(b.total))
        self.assertEqual((r["selected"],r["pasted"],r["unique_pasted"],r["coverage_pct"]),(8,4,2,100))
        self.assertEqual(r["all_scans_0"],2);self.assertEqual(r["cp_attempted_scans_0"],1)
        self.assertEqual(r["selection_success_pct"],50.)
        self.assertEqual(next(a.rows(a.total))["coverage_pct"],50.)
        self.assertEqual(next(b.rows(b.current))["coverage_pct"],50.)
        self.assertGreater(r["usage_gini"],0.)
        self.assertTrue(all(0<=r["coverage_pct"]<=100 for r in b.rows(b.total)))

    def test_multiple_workers_no_double_count(self):
        a=Coverage(groups());workers=set();indices=[]
        for batch in torch.utils.data.DataLoader(Samples(),batch_size=2,num_workers=3,collate_fn=tagged_collate):
            for r in batch:
                workers.add(r["reader_worker"]);indices.append(r["index"]);event(a,0,r["sel"],r["ok"])
        self.assertEqual(len(workers),3);self.assertEqual(indices,list(range(12)))
        r=next(a.rows(a.total));self.assertEqual((r["selected"],r["pasted"],r["unique_pasted"]),(24,4,1))

    def test_invalid_metadata(self):
        a=Coverage(groups())
        with self.assertRaises(ValueError):event(a,0,[],["2/a"])
        with self.assertRaises(ValueError):event(a,0,["2/a"]*2,["2/a"]*2)
        with self.assertRaises(ValueError):event(a,0,["2/a","3/a","4/a","5/a"],["2/a","3/a","4/a","5/a"])

    def test_independent_best(self):
        scores=group_scores({v:1. if k in (4,5) else 0. for k,v in NAMES.items()})
        self.assertEqual(scores,dict(miou_cp9=2/9,miou_small7=0.))
        rows=[dict(epoch=i,**dict(zip(BEST,s))) for i,s in enumerate(((.5,.4,.1),(.4,.6,.2),(.5,.5,.8)))]
        self.assertEqual([r["epoch"] for r in best_metrics(rows).values()],[0,1,2])


if __name__=="__main__":
    unittest.main()
