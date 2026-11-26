"""Training augmentation: WAFT-Stereo's photometric augmentation and a random resized crop to the fixed training resolution.

Photometric (WAFT-Stereo bridgedepth/dataloader/transforms.py): dense-GT sets use brightness / contrast 0.4, hue 0.5 / pi,
saturation [0, 1.4], asymmetric (per-view) jitter with p 0.2; sparse-GT sets use 0.3 / 0.3 / hue 0.3 / pi, symmetric only.
Both: with p 0.5, 1-2 rectangles of the right view are filled with its mean colour.
Geometric: with p 0.2 the whole image, else a random region (area U[0.25, 1], width / height log-U[1.2, 3.5]) is resized
to the training resolution. Disparity scales with the horizontal factor; dense GT is resized nearest, sparse GT scattered.
"""
import cv2
import numpy as np
from PIL import Image
from torchvision.transforms import ColorJitter

cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)


def resize_sparse(disp, valid, fx, fy):
    """Scatter valid pixels to their rounded new positions (RAFT resize_sparse_flow_map), no blending with holes."""
    ht1, wd1 = int(round(disp.shape[0] * fy)), int(round(disp.shape[1] * fx))
    ys, xs = np.nonzero(valid >= 0.5)
    xs1, ys1 = np.round(xs * fx).astype(np.int32), np.round(ys * fy).astype(np.int32)
    keep = (xs1 >= 0) & (xs1 < wd1) & (ys1 >= 0) & (ys1 < ht1)
    out_d, out_v = np.zeros((ht1, wd1), np.float32), np.zeros((ht1, wd1), np.float32)
    out_d[ys1[keep], xs1[keep]] = disp[ys[keep], xs[keep]] * fx
    out_v[ys1[keep], xs1[keep]] = 1.0
    return out_d, out_v


class StereoAugmentor:
    def __init__(self, out_hw, sparse=False, p_full=0.2, area=(0.25, 1.0), aspect=(1.2, 3.5)):
        self.out_hw, self.sparse = tuple(out_hw), sparse
        self.p_full, self.area, self.aspect = p_full, area, aspect
        if sparse:
            self.photo_aug = ColorJitter(brightness=0.3, contrast=0.3, saturation=(0.0, 1.4), hue=0.3 / 3.14)
            self.asymmetric_prob = 0.0
        else:
            self.photo_aug = ColorJitter(brightness=0.4, contrast=0.4, saturation=(0.0, 1.4), hue=0.5 / 3.14)
            self.asymmetric_prob = 0.2
        self.eraser_prob = 0.5

    def color(self, imgs):
        if np.random.rand() < self.asymmetric_prob:
            return [np.array(self.photo_aug(Image.fromarray(i)), dtype=np.uint8) for i in imgs]
        stack = np.array(self.photo_aug(Image.fromarray(np.concatenate(imgs, 0))), dtype=np.uint8)
        return list(np.split(stack, len(imgs), axis=0))

    def eraser(self, imgs, bounds=(50, 100)):
        if np.random.rand() >= self.eraser_prob:
            return imgs
        ht, wd, _ = imgs[1].shape
        mean_color = imgs[1].reshape(-1, 3).mean(0)
        for _ in range(np.random.randint(1, 3)):
            x0, y0 = np.random.randint(0, wd), np.random.randint(0, ht)
            dx, dy = np.random.randint(*bounds), np.random.randint(*bounds)
            imgs[1][y0:y0 + dy, x0:x0 + dx, :] = mean_color
        return imgs

    def resized_crop(self, imgs, disp, valid):
        H, W = imgs[0].shape[:2]
        oh, ow = self.out_hw
        if np.random.rand() < self.p_full:
            y0, x0, ch, cw = 0, 0, H, W
        else:
            a = np.random.uniform(*self.area) * H * W
            r = np.exp(np.random.uniform(np.log(self.aspect[0]), np.log(self.aspect[1])))
            cw, ch = int(min(W, round((a * r) ** 0.5))), int(min(H, round((a / r) ** 0.5)))
            y0, x0 = np.random.randint(0, H - ch + 1), np.random.randint(0, W - cw + 1)
        imgs = [i[y0:y0 + ch, x0:x0 + cw] for i in imgs]
        disp, valid = disp[y0:y0 + ch, x0:x0 + cw], valid[y0:y0 + ch, x0:x0 + cw]
        sx, sy = ow / cw, oh / ch
        imgs = [cv2.resize(i, (ow, oh), interpolation=cv2.INTER_LINEAR) for i in imgs]
        if self.sparse:
            d, v = resize_sparse(disp, valid, sx, sy)
            disp, valid = np.zeros((oh, ow), np.float32), np.zeros((oh, ow), np.float32)
            hh, ww = min(oh, d.shape[0]), min(ow, d.shape[1])
            disp[:hh, :ww], valid[:hh, :ww] = d[:hh, :ww], v[:hh, :ww]
        else:   # nearest: bilinear would invent disparities between foreground and background at depth edges
            disp = cv2.resize(disp, (ow, oh), interpolation=cv2.INTER_NEAREST) * sx
            valid = cv2.resize(valid.astype(np.float32), (ow, oh), interpolation=cv2.INTER_NEAREST)
        return imgs, disp, valid

    def __call__(self, imgs, disp, valid):
        imgs = self.eraser(self.color(imgs))
        return self.resized_crop(imgs, disp, valid)
