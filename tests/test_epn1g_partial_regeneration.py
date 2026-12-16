"""Exact cell membership and read-only sparse patching on a small CPU reference."""
import gzip
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from lib.utils.laserscan_Pointnet import PolarPointEncoder, build_polar_point_features
from lib.utils.partial_pointnet_regeneration import changed_cell_ids, project_cell_ids, regenerate_partial
from lib.utils.pnonly_rawcp import regenerate


class PartialRegenerationTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng():
            torch.manual_seed(2026)
            self.encoder = PolarPointEncoder().eval().requires_grad_(False)
        self.mapping = {0: 0, 10: 1, 30: 6}
        self.original = np.array([
            [1.001, 0, -1.0, 0.1], [1.011, 0, 1.1, 0.2], [1.011, 0, 1.1, 0.2],
            [1.501, 0, -2.0, 0.3], [1.999, 0.211, 0.0, 0.4], [60.0, 0, 2.0, 0.1],
        ], dtype=np.float32)
        self.packed = np.array([10, 10, 10, 10, 10, 30], dtype=np.uint32)
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.file = self.root / "sequences/00/pointnet_16ch/000000.pt"
        self.file.parent.mkdir(parents=True)
        self.sample = dict(scan_id="00/000000", points=self.original, packed=self.packed, paste_points=None)
        self.full = regenerate(self.sample, self.encoder, self.mapping)
        point, mask = self.full[:2]
        cells = mask.flatten().nonzero().flatten()
        with gzip.open(self.file, "wb") as f:
            torch.save(dict(H=512, W=512, max_radius=51.2, feature_dim=16,
                            cell_ids=cells, features=point.flatten(1)[:, cells].T.half().contiguous()), f)

    def test_projection_matches_encoder_and_strict_radius(self):
        points = np.vstack([self.original, [[0, 0, 0, 1], [51.2, 0, 0, 1],
                                            [-3, 0., 0, 0], [-3, -0., 0, 0]]]).astype(np.float32)
        ids = project_cell_ids(points, "cpu")
        _, cells, inv = build_polar_point_features(torch.from_numpy(points))
        np.testing.assert_array_equal(ids[ids >= 0], cells[inv].numpy())
        np.testing.assert_array_equal(ids[[5, 6, 7]], -1)

    def test_no_changes_uses_zero_encoder_calls(self):
        def unexpected(*_):
            self.fail("Encoder called for clean scan")
        with self.encoder.register_forward_pre_hook(unexpected):
            partial, stats = regenerate_partial(self.sample, self.encoder, self.mapping, self.root)
        for reference, result in zip(self.full, partial):
            torch.testing.assert_close(result, reference, rtol=0, atol=0)
        self.assertEqual(stats["changed_cells"], 0)
        self.assertEqual(stats["observed_cells"], stats["cached_reused_cells"])

    def test_patch_recompute_includes_retained_points_and_clears_empty_cells(self):
        # Replace remission while preserving count, delete an entire cell, and add
        # a second donor to a new cell. Paste flags intentionally omit the replacement.
        points = self.original[[0, 1, 2, 4, 5]].copy()
        points[0, 3] = 0.9
        points = np.vstack([points, np.array([2.501, 0, 1.5, 0.5], dtype=np.float32)])
        packed = np.array([10, 30, 10, 10, 30, 30], dtype=np.uint32)
        paste = np.array([False, False, False, False, False, True])
        s = dict(self.sample, points=points, packed=packed, before_points=self.original, paste_points=paste)
        counts = []
        before_hash = hashlib.sha256(self.file.read_bytes()).hexdigest()
        with self.encoder.register_forward_pre_hook(lambda module, inputs: counts.append(len(inputs[0]))):
            result, stats = regenerate_partial(s, self.encoder, self.mapping, self.root)
        self.assertEqual(counts, [4])  # three target points incl. duplicate, one new donor point
        self.assertEqual((stats["changed_cells"], stats["recomputed_cells"], stats["cached_reused_cells"]),
                         (3, 2, 1))
        reference = regenerate(s, self.encoder, self.mapping)
        for expected, actual in zip(reference, result):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(before_hash, hashlib.sha256(self.file.read_bytes()).hexdigest())

    def test_append_to_existing_cell_and_raw_reorder(self):
        points = np.vstack([self.original, self.original[0]])
        s = dict(self.sample, points=points, packed=np.append(self.packed, np.uint32(30)),
                 before_points=self.original, paste_points=np.arange(len(points)) == len(points) - 1)
        result, stats = regenerate_partial(s, self.encoder, self.mapping, self.root)
        self.assertEqual((stats["changed_cells"], stats["recomputed_cells"]), (1, 1))
        for expected, actual in zip(regenerate(s, self.encoder, self.mapping), result):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        # Only cross-cell ordering changed; each cell still has its original point sequence.
        ordered = self.original[[3, 4, 0, 1, 2, 5]]
        ids = project_cell_ids(self.original, "cpu")
        new_ids = project_cell_ids(ordered, "cpu")
        self.assertEqual(len(changed_cell_ids(self.original, ordered, ids, new_ids)), 0)

    def test_incompatible_cache_occupancy_fails_closed(self):
        bad = dict(self.sample, points=self.original[:1], packed=self.packed[:1])
        with self.assertRaisesRegex(ValueError, "occupancy"):
            regenerate_partial(bad, self.encoder, self.mapping, self.root)


if __name__ == "__main__":
    unittest.main()
