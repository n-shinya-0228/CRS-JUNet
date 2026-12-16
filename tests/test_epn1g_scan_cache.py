"""Private home E-PN.1g base and bit-exact PointNet-only reconstruction."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from lib.utils.epn1g_scan_cache import ScanCache, regenerate_cached
from lib.utils.pnonly_rawcp import frozen, regenerate


class PrivateScanCacheTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.parent = Path(temp.name) / "cache"
        self.dataset = Path(temp.name) / "dataset"
        self.encoder = frozen("cpu")
        self.mapping = {0:0, 10:1, 30:6}
        self.cache = ScanCache(self.parent, self.dataset, self.mapping, "cpu", create=True)
        self.scan = "00/000000"
        self.pts = np.array([[3.01,0,-1,.2], [3.02,0,1,.8], [4.02,0,-1.2,.3],
                             [10.50,.01,-1.3,.9],[60.,0,2.,.7]], dtype=np.float32)
        self.labels = np.array([10,10,10,30,30], dtype=np.uint32)
        self.base = self.cache.build(self.scan, self.pts, self.labels, self.encoder)

    def paired(self, points, packed, paste=None):
        sample = dict(scan_id=self.scan, points=points, packed=packed, paste_points=paste)
        full = regenerate(sample, self.encoder, self.mapping)
        partial, stats = regenerate_cached(sample,self.encoder,self.mapping,self.base)
        for left,right in zip(full,partial):
            torch.testing.assert_close(left,right,rtol=0,atol=0)
        return stats

    def test_unchanged_and_label_only(self):
        with self.encoder.point_mlp.register_forward_pre_hook(lambda *_: self.fail("Clean cells were encoded")):
            partial, stats = regenerate_cached(dict(scan_id=self.scan,points=self.pts,packed=self.labels),
                                               self.encoder,self.mapping,self.base)
        self.assertEqual(stats["recomputed_cells"],0)
        for a,b in zip(regenerate(dict(points=self.pts,packed=self.labels,paste_points=None),
                                  self.encoder,self.mapping),partial):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        edited = self.labels.copy()
        edited[2] = 30
        self.assertEqual(self.paired(self.pts,edited)["recomputed_cells"],0)

    def test_deletion_replacement_append_and_new_observation(self):
        pts = np.vstack([self.pts[[0,1,3,4]], np.array([6.01,0,-.5,.1],np.float32)])
        pts[0,3] = .99
        labels = self.labels[[0,1,3,4,2]]
        stats = self.paired(pts,labels,np.arange(len(pts)) == len(pts)-1)
        self.assertEqual((stats["changed_cells"], stats["recomputed_cells"], stats["cached_reused_cells"]),(3,2,1))
        empty = self.paired(self.pts[4:],self.labels[4:])
        self.assertEqual((empty["recomputed_cells"],empty["observed_cells"]),(0,0))

    def test_append_recomputes_target_and_donor_together(self):
        pts = np.vstack([self.pts,self.pts[0],np.array([5.01,0,-1.,.5],np.float32)])
        packed = np.append(self.labels,np.array([30,30],np.uint32))
        result = self.paired(pts,packed,np.arange(len(pts))>=len(self.pts))
        self.assertEqual((result["changed_cells"],result["recomputed_cells"]),(2,2))

    def test_identity_and_read_only(self):
        path = self.cache.path(self.scan)
        identity = hashlib.sha256(path.read_bytes()).digest()
        reader = ScanCache(self.parent,self.dataset,self.mapping,"cpu")
        self.assertEqual(reader.key,self.cache.key)
        reader.load(self.scan,self.pts,self.labels)
        with self.assertRaises(PermissionError):
            reader.build(self.scan,self.pts,self.labels,self.encoder)
        labels = self.labels.copy()
        labels[0] = 30
        with self.assertRaisesRegex(ValueError,"Stale"):
            reader.load(self.scan,self.pts,labels)
        other_pts = self.pts.copy()
        other_pts[0,3] += .1
        with self.assertRaisesRegex(ValueError,"Stale"):
            self.cache.build(self.scan,other_pts,self.labels,self.encoder)
        with self.assertRaises(FileNotFoundError):
            ScanCache(self.parent,self.dataset,{0:0,10:2,30:6},"cpu")
        with self.assertRaisesRegex(ValueError,"outside"):
            ScanCache(self.dataset/"output",self.dataset,self.mapping,"cpu",create=True)
        with self.assertRaises(ValueError):
            reader.path("08/000000")
        with self.assertRaises(FileNotFoundError):
            reader.require_complete()
        self.assertEqual(identity,hashlib.sha256(path.read_bytes()).digest())


if __name__=="__main__":
    unittest.main()
