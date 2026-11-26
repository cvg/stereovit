"""Training sets. SynLarge (WAFT-Stereo's synthetic mixture, TartanAir v2) for the zero-shot models; Middlebury, KITTI and
Booster added for the benchmark fine-tune. Paths are relative to the data root, see DATASETS.md.

A sample: images [2, 3, H, W] (left, right; ImageNet-normalised), disp [1, H, W] (positive, px), valid [1, H, W].
"""
import os
from glob import glob

import numpy as np
import torch
from torch.utils.data import Dataset

from . import readers as R
from .augment import StereoAugmentor

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def to_tensor(img):
    return (torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0 - MEAN) / STD


def _pairs(left, right, disp):
    L, Rt, D = sorted(glob(left)), sorted(glob(right)), sorted(glob(disp))
    if not (len(L) == len(Rt) == len(D)):
        raise ValueError(f"unpaired files: {len(L)} left / {len(Rt)} right / {len(D)} disparity for {left}")
    return list(zip(L, Rt, D))


def _sceneflow(root):
    """Driving, Monkaa, FlyingThings3D TRAIN; clean and final pass. Truncated .pfm files (a known download issue) are skipped."""
    out = []
    for dstype in ("frames_finalpass", "frames_cleanpass"):
        for pat in (f"{root}/driving/{dstype}/*/*/*/left/*.png", f"{root}/Monkaa/{dstype}/*/left/*.png",
                    f"{root}/FlyingThings3D/{dstype}/TRAIN/*/*/left/*.png"):
            out += [(l, l.replace("/left/", "/right/"), l.replace(dstype, "disparity").replace(".png", ".pfm")) for l in sorted(glob(pat))]
    return [t for t in out if os.path.isfile(t[2]) and os.path.getsize(t[2]) >= 2_000_000]


def _tartan(root, cam):
    if cam == "back":   # as WAFT-Stereo: the back pair with the right camera as the reference view
        return _pairs(f"{root}/*/*/*/image_rcam_back/*.png", f"{root}/*/*/*/image_lcam_back/*.png", f"{root}/*/*/*/depth_rcam_back/*.png")
    return _pairs(f"{root}/*/*/*/image_lcam_{cam}/*.png", f"{root}/*/*/*/image_rcam_{cam}/*.png", f"{root}/*/*/*/depth_lcam_{cam}/*.png")


def _middlebury_views(root):
    """Middlebury 2005 / 2006: views 1 and 5 under every illumination and exposure (scenes without disp1.png skipped)."""
    out = []
    for d in sorted(os.path.dirname(p) for p in glob(f"{root}/**/disp1.png", recursive=True)):
        out += [(f"{d}/Illum{i}/Exp{e}/view1.png", f"{d}/Illum{i}/Exp{e}/view5.png", f"{d}/disp1.png")
                for i in (1, 2, 3) for e in (0, 1, 2) if os.path.isfile(f"{d}/Illum{i}/Exp{e}/view1.png")]
    return out


def _booster(root):
    out = []
    for d in sorted(glob(f"{root}/train/balanced/*")):
        L, Rt = sorted(glob(f"{d}/camera_00/im*.png")), sorted(glob(f"{d}/camera_02/im*.png"))
        out += [(l, r, f"{d}/disp_00.npy") for l, r in zip(L, Rt)]
    return out


# name -> (directory under the data root, scanner, disparity reader, sparse GT)
DATASETS = {
    # SynLarge
    "fsd": ("FSD", lambda r: _pairs(f"{r}/*/*/*/left/rgb/*.jpg", f"{r}/*/*/*/right/rgb/*.jpg", f"{r}/*/*/*/left/disparity/*.png"), R.disp_fsd, False),
    "tartanair_v2": ("TartanAir_v2", lambda r: _tartan(r, "front"), R.disp_tartan_v2, False),
    "tartanground": ("TartanGround", lambda r: _tartan(r, "back"), R.disp_tartan_v2, False),
    "crestereo": ("CREStereo", lambda r: sum((_pairs(f"{r}/{s}/*/*_left.jpg", f"{r}/{s}/*/*_right.jpg", f"{r}/{s}/*/*_left.disp.png")
                                              for s in ("shapenet", "reflective", "tree", "hole")), []), R.disp_crestereo, False),
    "wmgstereo": ("WMGStereo", lambda r: _pairs(f"{r}/release_subset/*/*/*/Image/camera_0/*.png", f"{r}/release_subset/*/*/*/Image/camera_1/*.png",
                                                f"{r}/release_subset/*/*/*/disparity/camera_0/*.npy"), R.disp_npy, True),
    "sceneflow": ("sceneflow", _sceneflow, R.disp_pfm, False),
    "fallingthings": ("FallingThings/fat", lambda r: sum((_pairs(f"{r}/{s}/{p}/*.left.jpg", f"{r}/{s}/{p}/*.right.jpg", f"{r}/{s}/{p}/*.left.depth.png")
                                                          for s, p in (("single", "*/*"), ("mixed", "*"))), []), R.disp_fallingthings, False),
    "vkitti2": ("VKITTI2", lambda r: sum((_pairs(f"{r}/{s}/*/frames/rgb/Camera_0/rgb_*.jpg", f"{r}/{s}/*/frames/rgb/Camera_1/rgb_*.jpg",
                                                 f"{r}/{s}/*/frames/depth/Camera_0/depth_*.png")
                                          for s in ("Scene01", "Scene02", "Scene06", "Scene18", "Scene20")), []), R.disp_vkitti2, False),
    "unrealstereo4k": ("UnrealStereo4K", lambda r: _pairs(f"{r}/*/Image0/*.jpg", f"{r}/*/Image1/*.jpg", f"{r}/*/Disp0/*.npy"), R.disp_npy, False),
    "sintelstereo": ("SintelStereo", lambda r: sum((_pairs(f"{r}/training/{p}_left/*/frame_*.png", f"{r}/training/{p}_right/*/frame_*.png",
                                                           f"{r}/training/disparities/*/frame_*.png") for p in ("clean", "final")), []), R.disp_sintel, False),
    "instereo2k": ("InStereo2K", lambda r: _pairs(f"{r}/*/*/left.png", f"{r}/*/*/right.png", f"{r}/*/*/left_disp.png"), R.disp_instereo2k, True),
    "carlahighres": ("HR-VS/carla-highres", lambda r: _pairs(f"{r}/trainingF/*/im0.png", f"{r}/trainingF/*/im1.png", f"{r}/trainingF/*/disp0GT.pfm"), R.disp_pfm, False),
    "spring": ("spring/train", lambda r: _pairs(f"{r}/*/frame_left/*.png", f"{r}/*/frame_right/*.png", f"{r}/*/disp1_left/*.dsp5"), R.disp_spring, False),
    # real data for the benchmark fine-tune (WAFT-Stereo configs/Real/middlebury.yaml + KITTI)
    "middlebury_F": ("Middlebury/MiddEval3", lambda r: _pairs(f"{r}/trainingF/*/im0.png", f"{r}/trainingF/*/im1.png", f"{r}/trainingF/*/disp0GT.pfm"), R.disp_pfm, True),
    "middlebury_H": ("Middlebury/MiddEval3", lambda r: _pairs(f"{r}/trainingH/*/im0.png", f"{r}/trainingH/*/im1.png", f"{r}/trainingH/*/disp0GT.pfm"), R.disp_pfm, True),
    "middlebury_2014": ("Middlebury/2014", lambda r: [(f"{d}/im0.png", f"{d}/im1{s}.png", f"{d}/disp0.pfm")
                                                      for d in sorted(os.path.dirname(p) for p in glob(f"{r}/**/*-perfect/im0.png", recursive=True)) for s in ("", "E", "L")], R.disp_pfm, True),
    "middlebury_2021": ("Middlebury/2021", lambda r: _pairs(f"{r}/data/*/im0.png", f"{r}/data/*/im1.png", f"{r}/data/*/disp0.pfm"), R.disp_pfm, True),
    "middlebury_2005": ("Middlebury/2005", _middlebury_views, R.disp_png, True),
    "middlebury_2006": ("Middlebury/2006", _middlebury_views, R.disp_png, True),
    "booster": ("Booster", _booster, R.disp_npy, True),
    "kitti2015": ("KITTI/2015", lambda r: _pairs(f"{r}/training/image_2/*_10.png", f"{r}/training/image_3/*_10.png", f"{r}/training/disp_occ_0/*_10.png"), R.disp_kitti, True),
    "kitti2012": ("KITTI/2012", lambda r: _pairs(f"{r}/training/colored_0/*_10.png", f"{r}/training/colored_1/*_10.png", f"{r}/training/disp_occ/*_10.png"), R.disp_kitti, True),
}


class StereoTrainSet(Dataset):
    def __init__(self, name, data_root, crop_hw, max_disp=1016, resize_crop=None):
        sub, scan, self.reader, sparse = DATASETS[name]
        self.name, self.root = name, os.path.join(data_root, sub)
        self.samples = scan(self.root)
        if not self.samples:
            raise FileNotFoundError(f"{name}: no pairs under {self.root}")
        self.max_disp = max_disp
        self.augmentor = StereoAugmentor(crop_hw, sparse=sparse, **(resize_crop or {}))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        lp, rp, dp = self.samples[i]
        disp, valid = self.reader(dp)
        disp = np.nan_to_num(np.asarray(disp, np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        (left, right), disp, valid = self.augmentor([R.read_image(lp), R.read_image(rp)], disp, valid.astype(np.float32))
        valid = valid * (disp < self.max_disp) * np.isfinite(disp)   # disparities beyond the head's range are not supervised
        return (torch.stack([to_tensor(left), to_tensor(right)]), torch.from_numpy(np.ascontiguousarray(disp)).float()[None],
                torch.from_numpy(np.ascontiguousarray(valid)).float()[None])


class Mixture(Dataset):
    """Concatenation with per-set repeat factors."""

    def __init__(self, sets, repeats):
        self.sets, self.repeats = sets, repeats
        self.offsets = np.cumsum([0] + [len(s) * m for s, m in zip(sets, repeats)])

    def __len__(self):
        return int(self.offsets[-1])

    def __getitem__(self, i):
        k = int(np.searchsorted(self.offsets, i, side="right") - 1)
        return self.sets[k][(int(i) - int(self.offsets[k])) % len(self.sets[k])]

    def summary(self):
        tot = len(self)
        return "\n".join(f"  {s.name:16s} {len(s):>10,} pairs x{m:<4d} {100 * len(s) * m / tot:5.1f}%  {s.root}" for s, m in zip(self.sets, self.repeats))


def build_mixture(cfg):
    """cfg: the `data` block of a training config."""
    sets, reps = [], []
    for d in cfg["datasets"]:
        sets.append(StereoTrainSet(d["name"], cfg["root"], cfg["crop_hw"], cfg.get("max_disp", 1016), cfg.get("resize_crop")))
        reps.append(d.get("repeat", 1))
    return Mixture(sets, reps)
