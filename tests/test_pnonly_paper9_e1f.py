from collections import Counter
from tempfile import TemporaryDirectory
from pathlib import Path
import csv
import unittest

import numpy as np

from train_pointnet_only_rawcp_paper3_9class_e1f import old, preview, recipe
from trainer_C2_PNOnly_Paper9_E1f import SelectionView, coverage
from trainer_C2_PointNetOnly import EarlyStopping
from report_pnonly_e1f import selections


class PlanMatched(unittest.TestCase):
    def test_config_and_all_100_rates(self):
        base,data = old.recipe(24)
        arch,labels = recipe()
        base["train"].update(lr=.001,cos_epochs=95,max_epochs=100)
        base["train"]["early_stopping"]["enabled"] = False
        self.assertEqual((base,data),(arch,labels))
        stop = EarlyStopping(**arch["train"]["early_stopping"])
        self.assertFalse(any(stop.update(1.,e) for e in range(100)))
        with TemporaryDirectory() as tmp:
            lr = preview(Path(tmp),arch)
            with (Path(tmp)/"lr_schedule.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),100)
            self.assertAlmostEqual(lr[0],.0001)
            self.assertEqual(lr[5],.001)
            self.assertGreater(float(rows[-1]["train_lr"]),.00001)
            self.assertAlmostEqual(float(rows[-1]["after_scheduler_step"]),.00001)

    def test_duplicate_and_failed_selections(self):
        a = [{"donor_id":k} for k in ("first","failed","last")]
        draws = Counter()
        observed = SelectionView(a,draws)
        for i in (0,0,1,2):
            self.assertIs(observed[i],a[i])
        success = Counter(first=2)
        combined_success = success+Counter(last=1)
        r = coverage(len(a),draws,success,draws+Counter(last=1),combined_success)
        self.assertEqual((r["selected"],r["unique_selected"],r["successes"],r["unique_success"]),(4,3,2,1))
        np.testing.assert_allclose([r["coverage_pct"],r["cum_coverage_pct"]],[100/3,200/3])
        self.assertEqual(r["never_success_cumulative"],1)

    def test_independent_best_and_final_epochs(self):
        data = [dict(epoch=0,miou=.48,small_miou=.2,cp9_miou=.2),
                dict(epoch=5,miou=.46,small_miou=.3,cp9_miou=.2),
                dict(epoch=6,miou=.45,small_miou=.29,cp9_miou=.4),
                dict(epoch=99,miou=.44,small_miou=.1,cp9_miou=.1)]
        self.assertEqual([v["epoch"] for v in selections(data)],[0,5,6,99])
