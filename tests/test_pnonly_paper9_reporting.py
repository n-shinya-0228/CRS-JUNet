import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from report_pnonly_paper9 import LAB_BEST, metrics, render
from train_pointnet_c2_pnonly import Trainer
from trainer_C2_PNOnly_Paper9 import PaperTrainer


class Reporting(unittest.TestCase):
    def test_independent_ema_checkpoints(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            t = PaperTrainer.__new__(PaperTrainer)
            t.log,t.best_extra = tmp,{}
            def latest(parent,epoch,*args):
                torch.save(dict(epoch=epoch,model=torch.tensor(epoch),model_ema=torch.tensor(epoch+10)),
                           path/"latest.path")
            with patch.object(Trainer,"_save_checkpoint",latest):
                for epoch,(small,nine) in enumerate(((.3,.4),(.2,.5),(.4,.4))):
                    t.last_metrics = dict(epoch=epoch,small_miou=small,cp9_miou=nine)
                    t._save_checkpoint(epoch,0.,0.)
            for name,epoch in (("best_small",2),("best_cp9",1)):
                state = torch.load(path/(name+".path"),weights_only=True)
                self.assertEqual(state["epoch"],epoch)
                self.assertEqual(state["model"].item(),epoch+10)
                self.assertEqual(state["model_train"].item(),epoch)
            self.assertEqual(torch.load(path/"latest.path",weights_only=True)["model"].item(),2)

    def test_epoch_selection_and_missing_lab_history(self):
        a,b = metrics(LAB_BEST),metrics(dict(LAB_BEST,epoch=22,miou=.4,small_miou=.6))
        tables = render([[a,b]]*3,[])
        self.assertIn("| epoch | 14 | 14 | 14 | 14 |",tables)
        self.assertIn("| epoch | 22 | 22 | 22 | n/a |",tables)
        self.assertAlmostEqual(a["small_miou"],.373882,places=5)
