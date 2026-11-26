"""Zero-shot evaluation sets (training splits with ground truth), WAFT-Stereo's protocol: native resolution, all pixels
with valid GT (0 < d < 1000), or non-occluded pixels with --noc. Each item: img1, img2 (uint8 H x W x 3), disp (float32
H x W, positive, left view), valid (bool H x W), name.

Layout under the data root (see DATASETS.md):
    ETH3D/two_view_training/<scene>/im{0,1}.png      ETH3D/two_view_training_gt/<scene>/{disp0GT.pfm, mask0nocc.png}
    KITTI/2012/training/{colored_0, colored_1, disp_occ, disp_noc}/*_10.png
    KITTI/2015/training/{image_2, image_3, disp_occ_0, disp_noc_0}/*_10.png
    Middlebury/MiddEval3/training{Q,H,F}/<scene>/{im0.png, im1.png, disp0GT.pfm, mask0nocc.png}
"""
import os
from glob import glob

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from .readers import disp_kitti, read_image, read_pfm

# Outlier threshold (px) of each benchmark's headline metric (WAFT-Stereo configs/eval/*.yaml).
THRESH = {"eth3d": 1.0, "kitti2012": 3.0, "kitti2015": 3.0, "middlebury_Q": 2.0, "middlebury_H": 2.0}


def _pfm_with_mask(path, noc):
    disp = read_pfm(path)
    valid = (disp > 0.0) & (disp < 1e3)
    if noc:
        valid &= np.array(Image.open(path.replace("disp0GT.pfm", "mask0nocc.png"))) == 255
    return disp, valid


class StereoEval(Dataset):
    def __init__(self, pairs, gts, reader, names):
        if not (len(pairs) == len(gts) > 0):
            raise FileNotFoundError(f"evaluation set incomplete: {len(pairs)} image pairs, {len(gts)} ground-truth files "
                                    f"(see DATASETS.md; for training without it, set log.val_sets=[])")
        self.pairs, self.gts, self.reader, self.names = pairs, gts, reader, names

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        disp, valid = self.reader(self.gts[i])
        disp = np.nan_to_num(np.asarray(disp, np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        valid = valid & (disp > 0) & (disp < 1e3)
        return {"img1": read_image(self.pairs[i][0]), "img2": read_image(self.pairs[i][1]), "disp": disp, "valid": valid,
                "name": self.names[i]}


def eth3d(root, noc=False):
    im0 = sorted(glob(os.path.join(root, "ETH3D/two_view_training/*/im0.png")))
    gts = sorted(glob(os.path.join(root, "ETH3D/two_view_training_gt/*/disp0GT.pfm")))
    return StereoEval([[a, a.replace("im0.png", "im1.png")] for a in im0], gts, lambda p: _pfm_with_mask(p, noc),
                      [os.path.basename(os.path.dirname(a)) for a in im0])


def kitti(root, year, noc=False):
    occ = "noc" if noc else "occ"
    d = os.path.join(root, "KITTI", year, "training")
    left, right, gt = ("colored_0", "colored_1", f"disp_{occ}") if year == "2012" else ("image_2", "image_3", f"disp_{occ}_0")
    im0 = sorted(glob(os.path.join(d, left, "*_10.png")))
    return StereoEval([[a, a.replace(f"/{left}/", f"/{right}/")] for a in im0],
                      [a.replace(f"/{left}/", f"/{gt}/") for a in im0], disp_kitti, [os.path.basename(a) for a in im0])


def middlebury(root, res="Q", noc=False):
    base = os.path.join(root, "Middlebury", "MiddEval3", f"training{res}")
    if not os.path.isdir(base):
        raise FileNotFoundError(f"{base} not found (see DATASETS.md)")
    names = sorted(n for n in os.listdir(base) if os.path.isdir(os.path.join(base, n)))
    return StereoEval([[os.path.join(base, n, "im0.png"), os.path.join(base, n, "im1.png")] for n in names],
                      [os.path.join(base, n, "disp0GT.pfm") for n in names], lambda p: _pfm_with_mask(p, noc), names)


def build(name, root, noc=False):
    if name == "eth3d":
        return eth3d(root, noc)
    if name in ("kitti2012", "kitti2015"):
        return kitti(root, name[-4:], noc)
    if name in ("middlebury_Q", "middlebury_H"):
        return middlebury(root, name[-1], noc)
    raise ValueError(name)
