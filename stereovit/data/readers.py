"""Readers -> (positive left disparity, valid). Disparity decoders copied from WAFT-Stereo frame_utils."""
import json
import os
import re

import numpy as np
from PIL import Image


def read_image(path):
    """uint8 HxWx3; grayscale is tiled to 3 channels, alpha dropped."""
    img = np.asarray(Image.open(path))
    if img.ndim == 2:
        img = np.tile(img[..., None], (1, 1, 3))
    return np.ascontiguousarray(img[..., :3]).astype(np.uint8)


def read_pfm(path):
    with open(path, "rb") as f:
        header = f.readline().rstrip()
        if header not in (b"PF", b"Pf"):
            raise ValueError(f"not a PFM file: {path}")
        dims = f.readline()
        while dims.startswith(b"#"):
            dims = f.readline()
        w, h = map(int, re.match(rb"^(\d+)\s(\d+)\s*$", dims).groups())
        scale = float(f.readline().rstrip())
        data = np.fromfile(f, ("<" if scale < 0 else ">") + "f")
    shape = (h, w, 3) if header == b"PF" else (h, w)
    return np.flipud(data.reshape(shape)).astype(np.float32)


def _dense(disp):
    disp = np.asarray(disp, dtype=np.float32)
    return disp, np.isfinite(disp) & (disp > 0)


def disp_pfm(path):
    """SceneFlow, CarlaHighres (disp0GT.pfm)."""
    d = read_pfm(path)
    return _dense(d[..., 0] if d.ndim == 3 else d)


def disp_tartan_v2(path):
    """TartanAir v2 / TartanGround: float32 depth packed in an RGBA png; f*B = 320*0.25 = 80
    (readDispTartanGround)."""
    import cv2
    depth = cv2.imread(path, cv2.IMREAD_UNCHANGED).view("<f4")[..., 0]
    return _dense(80.0 / (depth + 1e-6))


def disp_crestereo(path):
    """readDispCREStereo: uint16 png / 32."""
    return _dense(np.asarray(Image.open(path), dtype=np.float32) / 32.0)


def disp_instereo2k(path):
    """readDispInStereo2K: uint16 png / 100, 0 = invalid."""
    return _dense(np.asarray(Image.open(path), dtype=np.float32) / 100.0)


def disp_fsd(path, scale=1000.0):
    """readDispFSD: RGB-packed integer disparity / 1000."""
    a = np.asarray(Image.open(path)).astype(np.float64)
    return _dense((a[..., 0] * 255 * 255 + a[..., 1] * 255 + a[..., 2]) / scale)


def disp_sintel(path):
    """readDispSintelStereo: R*4 + G/2^6 + B/2^14."""
    a = np.asarray(Image.open(path)).astype(np.float64)
    return _dense(a[..., 0] * 4 + a[..., 1] / 2 ** 6 + a[..., 2] / 2 ** 14)


def disp_fallingthings(path):
    """readDispFallingThings: depth png (cm), baseline 6 cm, fx from _camera_settings.json."""
    a = np.asarray(Image.open(path)).astype(np.float32)
    with open(os.path.join(os.path.dirname(path), "_camera_settings.json")) as f:
        fx = json.load(f)["camera_settings"][0]["intrinsic_settings"]["fx"]
    with np.errstate(divide="ignore"):
        return _dense(fx * 6.0 * 100 / a)


def disp_vkitti2(path):
    """readDispVKITTI: depth png (cm); valid > 0.59 px (the 65535 cm far-plane value)."""
    a = np.asarray(Image.open(path)).astype(np.float32)
    disp = 725.0087 * 0.532725 * 100 / a
    return disp, np.isfinite(disp) & (disp > 0.59)


def disp_png(path):
    """Middlebury 2005 / 2006 disp1.png: 8-bit disparity, 0 = unknown (WAFT-Stereo readDispMiddlebury)."""
    return _dense(np.asarray(Image.open(path), dtype=np.float32))


def disp_npy(path):
    """UnrealStereo4K (Disp0/*.npy), WMGStereo (disparity/camera_0/*.npy), Booster (disp_00.npy, 0 = invalid)."""
    return _dense(np.load(path))


def disp_spring(path):
    """readDispSpring: dsp5 is at 2x the image resolution -> [::2, ::2]."""
    import h5py
    with h5py.File(path, "r") as f:
        disp = f["disparity"][()]
    return _dense(disp[::2, ::2])


def disp_kitti(path):
    """KITTI 16-bit png / 256; 0 = no GT."""
    disp = np.asarray(Image.open(path)).astype(np.float32) / 256.0
    return disp, (disp > 0.0) & (disp < 1e3)
