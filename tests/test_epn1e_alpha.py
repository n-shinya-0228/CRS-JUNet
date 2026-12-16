from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from evaluate_epn1e_alpha import ALPHA_TABLE, CP9, EDGES, MODES, alpha_map, file_hash, iouEval, score
from report_epn1e_alpha import history, verify_class_metrics


class AlphaMetrics(unittest.TestCase):
    def test_precision_recall_orientation_and_ignore(self):
        e = iouEval(20,"cpu",[0])
        e.addBatch(torch.tensor([0,1,2,2,2,0,2,3,7,19]),torch.tensor([1,2,2,2,3,7,0,1,7,19]))
        r = score(e)
        p,rec = verify_class_metrics(r)
        self.assertAlmostEqual(p[2],2/3)
        self.assertAlmostEqual(rec[1],0)
        self.assertEqual(p[19],1)
        self.assertIsNone(p[4])
        self.assertIsNone(rec[4])
        self.assertAlmostEqual(r["cp9_miou"],sum(r["class_iou"][i] for i in CP9)/9)

    def test_observed_histogram_includes_endpoints_and_not_fallback(self):
        mask = torch.tensor([[[[1.,0.,1.,1.]]]])
        logits = torch.zeros(1,20,1,4)
        idx = torch.tensor([[[[2,0,6,18]]]])
        logits.scatter_(1,idx,100.)
        for mode in MODES[2:]:
            a = alpha_map(logits,mask,mode=="Hard")
            self.assertEqual(a.shape,mask.shape)
            values = a[mask.bool()].numpy()
            counts = np.histogram(values,bins=EDGES)[0]
            expected = np.histogram([ALPHA_TABLE[i] for i in (2,6,18)],bins=EDGES)[0]
            np.testing.assert_array_equal(counts,expected)
            self.assertEqual(int(counts.sum()),3)

    def test_reference_and_checkpoint_file_hash(self):
        self.assertEqual([round(history()[m],4) for m in MODES],[47.9860,48.0472,47.9815,48.0262])
        with TemporaryDirectory() as d:
            p = Path(d)/"example"
            p.write_bytes(b"abc")
            self.assertEqual(file_hash(p),"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
