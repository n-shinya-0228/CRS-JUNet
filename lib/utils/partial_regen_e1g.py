"""E.1g training cache. Cell IDs and point order are those of the E.1f CUDA projector."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from lib.utils.pointnet_copy_paste_e0 import normalize_handcrafted, sha256
from lib.utils.raw_point_copy_paste_e0b import deterministic_labels, regenerate_hybrid
from lib.utils.raw_point_copy_paste_paper_e1d import grid
from lib.utils.laserscan_Pointnet import build_polar_point_features

SIZE = 512 * 512


def signature(encoder_hash, mapping):
    files = [__file__, "lib/utils/raw_point_copy_paste_e0b.py", "lib/utils/laserscan_Pointnet.py",
             "lib/utils/pointnet_copy_paste_e0.py", "lib/utils/raw_point_copy_paste_paper_e1d.py",
             "lib/trainer/trainer_PointNet_RawCopyPaste_E1.py", "generate_point_features.py"]
    return dict(encoder=encoder_hash, code={Path(f).name:sha256(f) for f in files},
                grid=[512,512,51.2], cell_id="radial_row*512+angular_column; -1 invalid",
                norm="E.1f normalize_handcrafted after FP16 roundtrip, scan max remission",
                dtype="7+16 unnormalized float16; labels uint8; indices int32",
                mapping=sorted(mapping.items()), precision="highest deterministic CUDA FP32",
                torch=str(torch.__version__), gpu=torch.cuda.get_device_name())


def digest(*arrays):
    h=hashlib.sha256()
    for a in arrays:
        h.update(memoryview(np.ascontiguousarray(a)).cast("B"))
    return h.hexdigest()


class ScanCache:
    def __init__(self, root, spec):
        self.key = hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
        self.root = Path(root)/self.key
        self.root.mkdir(parents=True,exist_ok=True)
        meta = self.root/"spec.json"
        if not meta.exists():
            with meta.open("x") as f:
                json.dump(spec,f,indent=2)
        if json.loads(meta.read_text()) != json.loads(json.dumps(spec)):
            raise ValueError("Cache specification mismatch")

    def get(self, scan, points, labels, encoder, mapping, build=False):
        seq, frame = scan.split("/")
        if not (seq.isdigit() and frame.isdigit()): raise ValueError(scan)
        path = self.root/seq/(frame+".npz")
        raw_hash = digest(points,labels)
        if not path.exists():
            if not build: raise FileNotFoundError(path)
            base = regenerate_hybrid(points,labels,encoder,mapping)
            ids = base["cell_ids"].numpy()
            ix = np.full(len(points),-1,np.int32)
            ix[base["valid_points"]] = base["point_cell_ids"]
            values=torch.cat([base[k].view(-1,SIZE)[:,ids].half() for k in ("raw7","point16")])
            target=base["label"].view(-1)[ids].byte().numpy()
            path.parent.mkdir(exist_ok=True)
            tmp=path.with_suffix(f".{os.getpid()}.tmp")
            with tmp.open("xb") as f:
                np.savez(f,scan=scan,key=self.key,raw_hash=raw_hash,cells=ids.astype(np.int32),
                         index=ix,values=values.numpy(),labels=target)
            tmp.replace(path)
        with np.load(path,allow_pickle=False) as f:
            if (str(f["scan"]),str(f["key"]),str(f["raw_hash"]))!=(scan,self.key,raw_hash):
                raise ValueError("Stale cache: "+scan)
            return {k:f[k] for k in ("cells","index","values","labels")}


def projection(points, device):
    ids, inv, valid = grid(points,device)
    ix=np.full(len(points),-1,np.int32)
    ix[valid]=ids[inv]
    return ix


def padded_encoder(encoder, features, inv, ncells, total_points, total_cells):
    # Tiny GEMMs take a different cuBLAS path on the 5060 Ti. Dummy rows never enter a real cell.
    def pad(x,n):
        return torch.nn.functional.pad(x,(0,0,0,max(0,n-len(x))))
    point=encoder.point_mlp(pad(features,min(total_points,16384)))[:len(features)]
    pooled=point.new_full((ncells,point.shape[1]),-1e9)
    pooled.scatter_reduce_(0,inv[:,None].expand_as(point),point,reduce="amax",include_self=True)
    return encoder.cell_mlp(pad(pooled,min(total_cells,8192)))[:ncells]


@torch.no_grad()
def reconstruct(base, points, packed, paste, encoder, mapping, *, retained=None):
    """After = original[retained] + additions. A moved/relabelled point is remove+insert."""
    if encoder.training or any(p.requires_grad for p in encoder.parameters()):
        raise ValueError("Frozen eval encoder required")
    if not torch.are_deterministic_algorithms_enabled(): raise ValueError("Need deterministic projection")
    old=base["index"]
    if retained is None:
        kept,removed=old,np.empty(0,np.int32)
    else:
        if retained.dtype!=bool or retained.shape!=old.shape: raise ValueError("Invalid retention mask")
        kept,removed=old[retained],old[~retained]
    if len(points)<len(kept) or len(points)!=len(packed): raise ValueError("Point correspondence mismatch")
    dev=next(encoder.parameters()).device
    extra=projection(points[len(kept):],dev) if len(points)>len(kept) else np.empty(0,np.int32)
    ix=np.concatenate((kept,extra)) if len(extra) else kept
    dirty=np.union1d(removed,extra)
    dirty=dirty[dirty>=0]
    dirty_map=np.zeros(SIZE+1,bool)
    dirty_map[dirty]=True
    changed=dirty_map[ix]
    ids=base["cells"].astype(np.int64)
    clean=~dirty_map[ids]
    ids=ids[clean]
    # Reassemble in the reference's pre-normalization dtype; empty height channels become -0.2.
    values=torch.zeros(23,SIZE,dtype=torch.float32)
    values[:,ids]=torch.from_numpy(base["values"][:,clean]).float()
    label=torch.zeros(SIZE,dtype=torch.long)
    label[ids]=torch.from_numpy(base["labels"][clean]).long()
    mask=torch.zeros(1,SIZE)
    mask[:,ids]=1
    if changed.any():
        xyz=points[changed]
        features,cells,inv=build_polar_point_features(torch.from_numpy(xyz).to(dev))
        c=cells.cpu().numpy()
        i=inv.cpu().numpy()
        if not np.array_equal(c[i],ix[changed]): raise ValueError("Dirty projection mismatch")
        order=np.argsort(i,kind="stable")
        sorted_points=xyz[order]
        _,start,count=np.unique(i[order],return_index=True,return_counts=True)
        hi=np.maximum.reduceat(sorted_points,start,axis=0)
        lo=np.minimum.reduceat(sorted_points,start,axis=0)
        raw=np.stack([hi[:,2],np.add.reduceat(sorted_points[:,2],start)/count,hi[:,3],count/100.,
                      hi[:,2]-lo[:,2],hi[:,0]-lo[:,0],hi[:,1]-lo[:,1]]).astype(np.float32)
        values[:7,c]=torch.from_numpy(raw).half().float()
        pn=padded_encoder(encoder,features,inv,len(c),np.count_nonzero(ix>=0),len(ids)+len(c))
        values[7:,c]=pn.cpu().T.half().float()
        label[c]=deterministic_labels(c,i,packed[changed],mapping).view(-1)[c]
        mask[:,c]=1
    else:
        c=np.empty(0,np.int64)
    # Always use the POST-edit global maximum (also handles deletion of its only source).
    values[:7]=normalize_handcrafted(values[:7])
    paste_map=torch.zeros_like(mask)
    if paste is not None:
        paste_ids=np.unique(ix[paste])
        paste_map[:,paste_ids[paste_ids>=0]]=1
    result=dict(hybrid24=torch.cat([values,mask]).view(24,512,512),label=label.view(512,512),
                mask=mask.view(1,512,512),paste_mask=paste_map.view(1,512,512),
                cell_ids=np.union1d(ids,c),point_index=ix,dirty=len(dirty),expanded=len(dirty),
                reused=len(ids),new_cells=len(np.setdiff1d(c,base["cells"])))
    return result
