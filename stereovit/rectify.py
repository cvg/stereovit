"""Checking and, if needed, rectifying a stereo pair before running the model.

StereoViT, like every stereo matcher, assumes a rectified pair: a point appears in the same image row in both views, and
at a smaller (or equal) column in the right view. check_pair() matches SIFT features and reports the vertical offset of the
matches and the fraction with negative disparity (left / right swapped). rectify_uncalibrated() rectifies a pair without
calibration, e.g. two photos taken with a phone, and rectified_depth() / rectified_points() turn the disparity of such a
pair into a point cloud (up to scale) in the frame of the original left camera.
"""
import math

import numpy as np


def check_pair(left, right, max_dy=None):
    """left, right: uint8 RGB H x W x 3. Returns a dict with median |dy| (px), fraction of matches with negative disparity,
    the number of matches, and a list of human-readable warnings (empty if the pair looks rectified)."""
    import cv2
    g1, g2 = (cv2.cvtColor(np.ascontiguousarray(x), cv2.COLOR_RGB2GRAY) for x in (left, right))
    s = 1024 / max(g1.shape)
    if s < 1:   # matching at <= 1024 px is enough to measure a vertical offset
        g1, g2 = (cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for g in (g1, g2))
    else:
        s = 1.0
    sift = cv2.SIFT_create(4000)
    k1, d1 = sift.detectAndCompute(g1, None)
    k2, d2 = sift.detectAndCompute(g2, None)
    out = {"warnings": []}
    if d1 is None or d2 is None or len(k1) < 20 or len(k2) < 20:
        out["warnings"].append("too few features to check rectification")
        return out
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 20:
        out["warnings"].append(f"only {len(good)} reliable matches; cannot check rectification")
        return out
    p1 = np.float32([k1[m.queryIdx].pt for m in good]) / s
    p2 = np.float32([k2[m.trainIdx].pt for m in good]) / s
    dy, dx = p1[:, 1] - p2[:, 1], p1[:, 0] - p2[:, 0]
    out.update(median_abs_dy=float(np.median(np.abs(dy))), neg_disparity=float(np.mean(dx < -1.0)), matches=len(good),
               median_abs_dx=float(np.median(np.abs(dx))))
    if max_dy is None:   # 1.5 px at the models' 1680 px training width, more for larger images (which are resized to it)
        max_dy = 1.5 * max(1.0, max(left.shape[:2]) / 1680)
    out["max_dy"] = max_dy
    if out["median_abs_dy"] > max_dy:
        out["warnings"].append(f"matches differ by {out['median_abs_dy']:.1f} px vertically (median): the pair does not look "
                               "rectified (rectify it, see rectify_uncalibrated or cv2.stereoRectify)")
    if out["neg_disparity"] > 0.5:
        out["warnings"].append(f"{100 * out['neg_disparity']:.0f} % of matches have negative disparity: left and right look "
                               "swapped")
    return out


def focal_from_exif(img):
    """Focal length in pixels of a PIL image from its EXIF 35 mm-equivalent focal length (written by phones and most
    cameras), or None. Valid for the image as stored and after rotating it upright (ImageOps.exif_transpose)."""
    try:
        f35 = float(img.getexif().get_ifd(0x8769).get(0xA405) or 0)   # Exif IFD, FocalLengthIn35mmFilm
    except Exception:
        return None
    return f35 / 43.27 * math.hypot(*img.size) if f35 > 0 else None   # 43.27 mm: diagonal of a 36 x 24 mm frame


def _matches(left, right, max_side=1024):
    import cv2
    g1, g2 = (cv2.cvtColor(np.ascontiguousarray(x), cv2.COLOR_RGB2GRAY) for x in (left, right))
    s = min(1.0, max_side / max(g1.shape))
    if s < 1:
        g1, g2 = (cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for g in (g1, g2))
    sift = cv2.SIFT_create(8000)
    k1, d1 = sift.detectAndCompute(g1, None)
    k2, d2 = sift.detectAndCompute(g2, None)
    if d1 is None or d2 is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
    return (np.float32([k1[m.queryIdx].pt for m in good]) / s, np.float32([k2[m.trainIdx].pt for m in good]) / s)


def rectify_uncalibrated(left, right, focal=None, focals=(0.8, 0.6, 1.0, 1.3, 1.7), alpha=1.0):
    """Rectify a pair without calibration, e.g. two photos taken with a phone a few centimetres apart.

    The relative pose is estimated from SIFT matches (essential matrix, RANSAC; principal point at the image centre, no
    distortion) and the pair is rectified like a calibrated rig (cv2.stereoRectify: both cameras rotated, no projective
    shear). focal: the focal length in pixels if known (e.g. focal_from_exif). Otherwise f = 0.8 * max(H, W) (a typical phone
    or webcam) is used, and only if that leaves the rectified matches off their rows are the other guesses k * max(H, W)
    tried (keeping the best-aligned one); for a sideways step the alignment hardly depends on f, so the focal length cannot
    be recovered and the depth is less accurate than with the true one.

    Returns (left_rect, right_rect, H_left, info): H_left maps original left pixels to rectified ones (see to_original);
    info holds what rectified_depth / rectified_points need, and info["inside"] marks the rectified-left pixels that show
    the original image (the rest is black border). Disparities are in rectified pixels; without the true baseline
    they give depth only up to scale. Raises RuntimeError if the pair cannot be rectified (too few matches, or the camera
    did not move sideways)."""
    import cv2
    h, w = left.shape[:2]
    p1, p2 = _matches(left, right)
    if len(p1) < 30:
        raise RuntimeError(f"only {len(p1)} feature matches: cannot rectify this pair")
    best, ok_dy, not_sideways = None, 0.75 * max(1.0, max(h, w) / 1680), False
    for f in ([float(focal)] if focal else [k * max(h, w) for k in focals]):
        if best is not None and best["dy"] < ok_dy:   # the first guess aligns the rows well enough: keep it
            break
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float64)
        E, inl = cv2.findEssentialMat(p1, p2, K, cv2.RANSAC, 0.999, 1.0)
        if E is None or E.shape != (3, 3):
            continue
        _, Rot, t, inl = cv2.recoverPose(E, p1, p2, K, mask=inl)
        inl = inl.ravel() > 0
        if inl.sum() < 20:
            continue
        c2 = -Rot.T @ t.ravel()   # right camera centre in the left camera frame (unit length)
        e = K @ c2                # epipole: inside the image if the camera moved towards / away from the scene
        R1, R2, P1, P2, *_ = cv2.stereoRectify(K, None, K, None, (w, h), Rot, t, alpha=alpha)
        if (abs(e[2]) > 1e-9 and 0 <= e[0] / e[2] < w and 0 <= e[1] / e[2] < h) or abs(P2[1, 3]) > abs(P2[0, 3]):
            not_sideways = True   # moved towards / away from the scene, or up / down: not a left / right pair
            continue
        H1 = P1[:, :3] @ R1 @ np.linalg.inv(K)
        H2 = P2[:, :3] @ R2 @ np.linalg.inv(K)
        q1 = cv2.perspectiveTransform(p1[inl][:, None].astype(np.float64), H1)[:, 0]
        q2 = cv2.perspectiveTransform(p2[inl][:, None].astype(np.float64), H2)[:, 0]
        dy = float(np.median(np.abs(q1[:, 1] - q2[:, 1])))
        if np.isfinite(dy) and (best is None or dy < best["dy"]):
            best = dict(dy=dy, f=f, H1=H1, H2=H2, K_rect=P1[:, :3].copy(), R1=R1, d=q1[:, 0] - q2[:, 0], n=int(inl.sum()))
    if best is None:
        raise RuntimeError("the camera has to move sideways between the two images (e.g. 5-10 cm to the right for the "
                           "second photo)" if not_sideways else "could not estimate the relative pose of the two views")
    b, T = best, np.eye(3)
    if np.median(b["d"]) < 0:   # mirrored: flip both views horizontally so the disparity is positive
        T = np.array([[-1, 0, w - 1], [0, 1, 0], [0, 0, 1]], np.float64)
        b["H1"], b["H2"], b["d"] = T @ b["H1"], T @ b["H2"], -b["d"]
    if np.median(b["d"]) < 0.5 * max(1.0, max(h, w) / 1680):   # < 0.5 px at the model's input size: camera only turned
        raise RuntimeError("the camera has to move sideways between the two images, not only turn")
    L = cv2.warpPerspective(left, b["H1"], (w, h), flags=cv2.INTER_LINEAR)
    R = cv2.warpPerspective(right, b["H2"], (w, h), flags=cv2.INTER_LINEAR)
    inside = cv2.warpPerspective(np.full((h, w), 255, np.uint8), b["H1"], (w, h), flags=cv2.INTER_NEAREST)
    inside = cv2.erode(inside, np.ones((5, 5), np.uint8)) > 0   # rectified-left pixels that show the original image
    info = {"inliers": b["n"], "focal": b["f"], "focal_guessed": not focal, "median_abs_dy_after": b["dy"],
            "H_right": b["H2"], "K_rect": b["K_rect"], "R_left": b["R1"], "T": T, "inside": inside}
    return L, R, b["H1"], info


def to_original(disp_rect, H_left, shape):
    """Disparity on the rectified left image -> on the original left image (values stay in rectified pixels; 0 = outside)."""
    import cv2
    h, w = shape[:2]
    return cv2.warpPerspective(np.asarray(disp_rect, np.float32), H_left, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def rectified_depth(disp_rect, info, baseline=1.0):
    """Depth (along the rectified optical axis) of every pixel of the rectified left view, 0 where disparity <= 0. With
    baseline=1 the unit is the (unknown) distance between the two camera positions, i.e. depth up to scale."""
    d = np.asarray(disp_rect, np.float32)
    return np.where(d > 0, info["K_rect"][0, 0] * baseline / np.maximum(d, 1e-6), 0).astype(np.float32)


def rectified_points(depth, info, mask):
    """3-D points [N, 3] of the rectified-view pixels where mask is True, in the camera frame of the original left image
    (x right, y down, z forward), from depth = rectified_depth(...)."""
    v, u = np.nonzero(mask)
    pix = np.stack([u, v, np.ones_like(u)]).astype(np.float64)
    ray = np.linalg.inv(info["K_rect"]) @ np.linalg.inv(info["T"]) @ pix   # rectified camera frame (T: mirror), z = 1
    return (info["R_left"].T @ (ray * depth[v, u])).T.astype(np.float32)
