import unittest
from pathlib import Path

import numpy as np
import torch

import train_c2_pnonly_rawcp as entry
from lib.utils.pnonly_rawcp import Counts, augment, frozen, regenerate
from lib.utils.raw_point_copy_paste_basic_e1c import basic_copy_paste
from lib.utils.raw_point_copy_paste_e0c import check_sequence, stable_seed, CLASSES


class RawMatched(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.arch, self.data = entry.config("cp3")
        self.mapping = self.data["learning_map"]
        self.points = np.array([[5., 0., 0., .5], [5.5,.1,0.,.3]], dtype=np.float32)
        self.labels = np.array([40, 40 | (1 << 16)], dtype=np.uint32)

    def paste(self, big=False):
        class Database:
            calls=0
            def sample(db, rng):
                db.calls += 1
                patch = np.array([[0,0,0,.5,30], [.1,.05,.1,.7,30]], dtype=np.float32)
                if big:
                    patch[1,0] = 100.
                return dict(learning_id=6, donor_id=str(db.calls), sha256="test",
                            source_sequence="00",source_frame="000000",source_instance_id=7), patch
        return basic_copy_paste(self.points, self.labels, Database(), self.mapping,
                                np.random.default_rng(123), self.arch["raw_copy_paste"])

    def test_recipe_only_change_and_split(self):
        off, _ = entry.config("cp0")
        on = self.arch.copy()
        c0, c3 = off.pop("raw_copy_paste"), on.pop("raw_copy_paste")
        self.assertEqual(off, on)
        self.assertEqual({k for k in c0 if c0[k]!=c3[k]}, {"enabled","probability"})
        self.assertEqual((c3["probability"], c3["max_objects_per_scan"], c3["max_candidate_trials"]),(.5,3,10))
        self.assertEqual(tuple(CLASSES), (2,3,4,5,6))
        self.assertNotEqual(stable_seed(2,0,"copy_paste"),stable_seed(2,0,"regular_augmentation"))
        for s in ("08","11","21"):
            with self.assertRaises(ValueError):
                check_sequence(s)

    def test_raw_instance_append_and_fallback(self):
        p = self.paste()
        self.assertEqual(p["successful_objects"],3)
        np.testing.assert_array_equal(p["points"][:2],self.points)
        np.testing.assert_array_equal(p["packed"][:2],self.labels)
        np.testing.assert_array_equal(p["points"][2:,3],np.tile(np.array([.5,.7],np.float32),3))
        np.testing.assert_array_equal(p["packed"][2:] & 65535,30)
        self.assertEqual(len(set(p["packed"][2:] >> 16)),3)
        self.assertFalse(set(p["packed"][2:] >> 16) & {0,1})
        self.assertEqual(p["paste_points"].sum(),6)
        rejected=self.paste(big=True)
        self.assertEqual(rejected["successful_objects"],0)
        self.assertEqual(rejected["rejection_reasons"],{"object_too_large":3})
        np.testing.assert_array_equal(rejected["points"],self.points)
        np.testing.assert_array_equal(rejected["packed"],self.labels)

    def test_regeneration_and_occupancy(self):
        encoder = frozen("cpu")
        self.assertFalse(encoder.training or any(p.requires_grad for p in encoder.parameters()))
        off = dict(points=self.points,packed=self.labels,paste_points=None)
        x,m,y,h,p = regenerate(off,encoder,self.mapping)
        self.assertEqual(x.shape,(16,512,512))
        self.assertEqual(p.sum(),0)
        after = self.paste()
        x2,m2,y2,_,p2 = regenerate(after,encoder,self.mapping)
        self.assertEqual(torch.cat([x2,m2]).shape,(17,512,512))
        self.assertFalse(x2.requires_grad)
        self.assertTrue(x2.isfinite().all())
        self.assertTrue((x2*(1-m2)).count_nonzero()==0)
        self.assertTrue((p2 <= m2).all() and p2.any())
        self.assertTrue((y2[p2[0].bool()] == 6).all())
        self.assertFalse(torch.equal(x2,x))

    def test_legacy_dropout_labels_and_seed(self):
        z = torch.ones(1,512,512)
        values = (z,z,z[0].long(),z[0],z)
        for seed in range(32):
            aug,lost = augment(values,seed)
            if lost:
                break
        self.assertGreater(lost,0)
        self.assertEqual(int((aug[1]==0).sum()),lost)
        self.assertTrue(aug[2].all())
        torch.testing.assert_close(aug,augment(values,seed)[0])
        torch.testing.assert_close(aug[1],aug[-1])


if __name__=="__main__":
    unittest.main()
