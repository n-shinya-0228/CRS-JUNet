import os
import torch
import numpy as np
import gzip
from torch.utils.data import Dataset

class SemanticKitti(Dataset):

    def __init__(self, root, sequences, labels, color_map,
                 learning_map, learning_map_inv, sensor,
                 max_points=150000, gt=True, skip=0,
                 is_train=False, copy_paste_prob=0.0,
                 pointnet_folder="pointnet_16ch", pointnet_feature_dim=16,
                 pointnet_max_radius=51.2):
        super().__init__()
        self.root = os.path.join(root, "sequences")
        self.sequences = [f"{int(s):02d}" for s in sequences]
        self.labels = labels
        self.color_map = color_map
        self.learning_map = learning_map
        self.learning_map_inv = learning_map_inv
        self.gt = gt
        self.is_train = is_train
        if float(copy_paste_prob) != 0.0:
            raise ValueError("PointNet-only requires copy_paste_prob=0.0")
        self.copy_paste_prob = 0.0
        self.pointnet_folder = str(pointnet_folder)
        self.pointnet_feature_dim = int(pointnet_feature_dim)
        self.pointnet_max_radius = float(pointnet_max_radius)
        self.height = int(sensor["img_prop"]["height"])
        self.width = int(sensor["img_prop"]["width"])

        if self.pointnet_feature_dim != 16:
            raise ValueError("PointNet-only requires exactly 16 feature channels")

        self.scan_files = []
        for seq in self.sequences:
            bev_path = os.path.join(self.root, seq, "polar_512_prlb")
            if os.path.exists(bev_path):
                scans = [os.path.join(bev_path, f) for f in sorted(os.listdir(bev_path)) if f.endswith(".pt")]
                self.scan_files += scans

        if skip:
            self.scan_files = self.scan_files[::skip]

        self.bev_files = self.scan_files
        self._validate_pointnet_coverage()

    def __len__(self):
        return len(self.scan_files)
    
    def get_seq_frame(self, pt_file):
        path_norm = os.path.normpath(pt_file)
        parts = path_norm.split(os.sep)
        seq = parts[-3]
        frame = int(parts[-1].replace(".pt", ""))
        return seq, frame

    def get_pointnet_file(self, bev_file):
        seq_dir = os.path.dirname(os.path.dirname(bev_file))
        return os.path.join(seq_dir, self.pointnet_folder, os.path.basename(bev_file))

    def _validate_pointnet_coverage(self):
        for bev_file in self.scan_files:
            pointnet_file = self.get_pointnet_file(bev_file)
            if not os.path.isfile(pointnet_file):
                raise FileNotFoundError(
                    f"Missing PointNet feature for {bev_file}: {pointnet_file}"
                )

    def load_pointnet_feature(self, bev_file):
        pointnet_file = self.get_pointnet_file(bev_file)
        with gzip.open(pointnet_file, "rb") as f:
            data = torch.load(f, map_location="cpu", weights_only=True)

        required = {"cell_ids", "features", "feature_dim", "H", "W", "max_radius"}
        missing = required.difference(data)
        if missing:
            raise KeyError(
                f"PointNet feature file {pointnet_file} is missing keys: {sorted(missing)}"
            )

        feature_dim = int(data["feature_dim"])
        height = int(data["H"])
        width = int(data["W"])
        max_radius = float(data["max_radius"])
        if (feature_dim, height, width) != (
            self.pointnet_feature_dim, self.height, self.width
        ):
            raise ValueError(
                f"PointNet metadata mismatch in {pointnet_file}: "
                f"got ({feature_dim}, {height}, {width}), expected "
                f"({self.pointnet_feature_dim}, {self.height}, {self.width})"
            )
        if abs(max_radius - self.pointnet_max_radius) > 1e-6:
            raise ValueError(
                f"PointNet max_radius mismatch in {pointnet_file}: "
                f"got {max_radius}, expected {self.pointnet_max_radius}"
            )

        cell_ids = data["cell_ids"].long().reshape(-1)
        features = data["features"]
        if features.ndim != 2 or tuple(features.shape) != (
            cell_ids.numel(), self.pointnet_feature_dim
        ):
            raise ValueError(
                f"Invalid PointNet feature shape in {pointnet_file}: "
                f"cell_ids={tuple(cell_ids.shape)}, features={tuple(features.shape)}"
            )
        if cell_ids.numel() and (
            int(cell_ids.min()) < 0 or int(cell_ids.max()) >= self.height * self.width
        ):
            raise ValueError(f"Out-of-range cell_ids in {pointnet_file}")

        features = features.float()
        if not torch.isfinite(features).all():
            raise ValueError(f"NaN or Inf found in {pointnet_file}")

        dense = torch.zeros(
            self.pointnet_feature_dim,
            self.height * self.width,
            dtype=torch.float32,
        )
        occupied = torch.zeros(self.height * self.width, dtype=torch.bool)
        dense[:, cell_ids] = features.transpose(0, 1)
        occupied[cell_ids] = True
        return (
            dense.reshape(self.pointnet_feature_dim, self.height, self.width),
            occupied.reshape(self.height, self.width),
        )

    def align_pointnet_mask(self, bev_file, pointnet_tensor, occupied, mask_t):
        polar_occupied = mask_t.squeeze(0) > 0
        different = int(torch.count_nonzero(occupied != polar_occupied))
        union = int(torch.count_nonzero(occupied | polar_occupied))
        mismatch_ratio = different / max(union, 1)
        if mismatch_ratio > 0.01:
            raise ValueError(
                f"PointNet/Polar occupancy mismatch for {bev_file}: "
                f"{different}/{union} different occupied cells "
                f"({mismatch_ratio:.2%})"
            )
        return pointnet_tensor * polar_occupied.unsqueeze(0)
    
    def __getitem__(self, index):
        pt_file = self.scan_files[index]
        with gzip.open(pt_file, "rb") as f:
            data = torch.load(f, map_location="cpu", weights_only=True)

        mask_t = data["mask_t"].float()
        labels_t = data["labels_t"].long()
        pointnet_tensor, pointnet_occupied = self.load_pointnet_feature(pt_file)
        if tuple(mask_t.shape) != (1, self.height, self.width):
            raise RuntimeError(f"Invalid observation mask shape: {tuple(mask_t.shape)}")
        if tuple(labels_t.shape) != (self.height, self.width):
            raise RuntimeError(f"Invalid label shape: {tuple(labels_t.shape)}")
        pointnet_tensor = self.align_pointnet_mask(
            pt_file, pointnet_tensor, pointnet_occupied, mask_t
        )
        paste_mask_t = torch.zeros_like(mask_t)

        # Evaluation-only metadata in the formerly unused proj_range tuple slot.
        # Preserve the existing height-based rider correction, never the model input.
        eval_height = (data["proj_tensor"][0].float().clamp(-5.0, 15.0) - 1.0) / 5.0

        if self.is_train:
            # Keep the RNG sequence of the existing CP-disabled dataset.
            torch.rand(1)
            roll_shift = torch.randint(0, pointnet_tensor.shape[2], (1,)).item()
            if roll_shift > 0:
                pointnet_tensor = torch.roll(pointnet_tensor, shifts=roll_shift, dims=2)
                mask_t = torch.roll(mask_t, shifts=roll_shift, dims=2)
                labels_t = torch.roll(labels_t, shifts=roll_shift, dims=1)
                paste_mask_t = torch.roll(paste_mask_t, shifts=roll_shift, dims=2)
                eval_height = torch.roll(eval_height, shifts=roll_shift, dims=1)

            if torch.rand(1) > 0.5:
                pointnet_tensor = torch.flip(pointnet_tensor, dims=[2])
                mask_t = torch.flip(mask_t, dims=[2])
                labels_t = torch.flip(labels_t, dims=[1])
                paste_mask_t = torch.flip(paste_mask_t, dims=[2])
                eval_height = torch.flip(eval_height, dims=[1])

            if torch.rand(1) > 0.5:
                drop_mask = (torch.rand(pointnet_tensor.shape[1:]) > 0.10).unsqueeze(0).float()
                pointnet_tensor = pointnet_tensor * drop_mask
                mask_t = mask_t * drop_mask
                paste_mask_t = paste_mask_t * drop_mask
                eval_height = eval_height * drop_mask.squeeze(0)
                # As in the reference, feature dropout keeps target labels intact.

        if pointnet_tensor.shape[0] != 16:
            raise RuntimeError(
                f"PointNet-only feature has {pointnet_tensor.shape[0]} channels, expected 16"
            )

        dummy_list = []
        dummy_tensor = torch.tensor(0)
        path_split = os.path.normpath(pt_file).split(os.sep)
        path_seq = path_split[-3]
        path_name = path_split[-1].replace(".pt", ".label")
        return (
            pointnet_tensor, mask_t, labels_t, dummy_list, path_seq, path_name,
            dummy_list, dummy_list, eval_height, dummy_list,
            dummy_list, dummy_list, dummy_tensor, dummy_list,
            paste_mask_t, dummy_tensor
        )

    @staticmethod
    def map(label, mapdict):
        maxkey = max(mapdict.keys()) if len(mapdict) > 0 else 0
        first_val = next(iter(mapdict.values()))
        if isinstance(first_val, list):
            lut = np.zeros((maxkey + 100, len(first_val)), dtype=np.float32)
        else:
            lut = np.zeros((maxkey + 100,), dtype=np.int32)
            
        for k, v in mapdict.items():
            lut[k] = v
            
        return lut[label]
