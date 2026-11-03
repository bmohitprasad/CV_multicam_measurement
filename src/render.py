"""Exact renderer for scenes made of textured planar quads.

Every surface in the synthetic room (floor, walls, table, boxes, markers, the
tracking cube on the phone) is a planar quad.  For a plane, the map from texture
coordinates to image pixels is a homography, and inverse depth is an affine
function of pixel coordinates.  So each quad can be rendered exactly with
cv2.warpPerspective plus an analytic per-pixel depth test.  No mesh
approximation is involved, and the ground-truth geometry is known exactly.

Pipeline per camera: supersampled pinhole render (anti-aliased edges) ->
lens distortion via cv2.remap -> area downsample -> optics/sensor model
(defocus or motion blur, vignetting, shot + read noise, JPEG).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import cv2

from geometry import project


@dataclass
class Quad:
    P0: np.ndarray            # corner (3,)
    U: np.ndarray             # edge vector along texture x (3,)
    V: np.ndarray             # edge vector along texture y (3,)
    tex: np.ndarray           # (h, w, 3) uint8
    label: int = 0            # object label (0 = background)
    two_sided: bool = False
    shade: float = 1.0        # Lambertian shading factor applied to texture
    uv_poly: np.ndarray = None  # optional convex polygon in texture coords [0,1]^2 (e.g. a disc)

    @property
    def normal(self):
        # Visible side.  With V x U as the outward normal, the texture is seen
        # un-mirrored from outside (needed so that ArUco codes decode).
        n = np.cross(self.V, self.U)
        return n / np.linalg.norm(n)

    def corners(self):
        if self.uv_poly is not None:
            return self.P0 + self.uv_poly[:, :1] * self.U + self.uv_poly[:, 1:2] * self.V
        return np.array([self.P0, self.P0 + self.U, self.P0 + self.U + self.V, self.P0 + self.V])


@dataclass
class Camera:
    K: np.ndarray
    dist: np.ndarray
    width: int
    height: int
    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    t: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @property
    def C(self):
        return -self.R.T @ self.t

    def project(self, X):
        return project(X, self.K, self.R, self.t, self.dist)


@dataclass
class SensorModel:
    noise_shot: float = 0.012      # std of noise relative to signal at full scale (shot-like)
    noise_read: float = 1.5        # std in DN (8-bit)
    blur_sigma: float = 0.6        # Gaussian defocus sigma (px, final resolution)
    motion_px: float = 0.0         # motion blur length (px)
    motion_angle: float = 0.0
    vignette: float = 0.25         # relative fall-off at the corners
    jpeg_quality: int = 92
    exposure: float = 1.0


def _clip_near(Pc, near=0.05):
    """Sutherland-Hodgman clip of a camera-frame polygon against z > near."""
    out = []
    n = len(Pc)
    for i in range(n):
        a, b = Pc[i], Pc[(i + 1) % n]
        ina, inb = a[2] > near, b[2] > near
        if ina:
            out.append(a)
        if ina != inb:
            s = (near - a[2]) / (b[2] - a[2])
            out.append(a + s * (b - a))
    return np.array(out)


class Renderer:
    def __init__(self, ss: int = 2):
        self.ss = ss
        self._map_cache = {}

    # ------------------------------------------------------------------
    def _render_K(self, cam: Camera):
        """Pinhole render camera covering the distorted field at supersampled scale."""
        key = (tuple(np.round(cam.K.ravel(), 6)), tuple(np.round(np.asarray(cam.dist, float), 8)), cam.width, cam.height, self.ss)
        if key in self._map_cache:
            return self._map_cache[key]
        ss = self.ss
        W, H = cam.width * ss, cam.height * ss
        # hi-res distorted pixel grid -> low-res coordinates -> undistorted normalised coords
        uh, vh = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        ul = (uh - (ss - 1) / 2.0) / ss
        vl = (vh - (ss - 1) / 2.0) / ss
        pts = np.stack([ul.ravel(), vl.ravel()], 1).reshape(-1, 1, 2)
        if np.any(np.asarray(cam.dist) != 0):
            xn = cv2.undistortPoints(pts, cam.K, np.asarray(cam.dist, float),
                                     criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-10)).reshape(-1, 2)
        else:
            Ki = np.linalg.inv(cam.K)
            xn = (np.c_[pts.reshape(-1, 2), np.ones(len(pts))] @ Ki.T)[:, :2]
        fx = cam.K[0, 0] * ss
        fy = cam.K[1, 1] * ss
        xmin, ymin = xn.min(0)
        xmax, ymax = xn.max(0)
        pad = 4
        cx = -xmin * fx + pad
        cy = -ymin * fy + pad
        Wr = int(np.ceil((xmax - xmin) * fx)) + 2 * pad
        Hr = int(np.ceil((ymax - ymin) * fy)) + 2 * pad
        Kr = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        mapx = (xn[:, 0] * fx + cx).reshape(H, W).astype(np.float32)
        mapy = (xn[:, 1] * fy + cy).reshape(H, W).astype(np.float32)
        self._map_cache[key] = (Kr, Wr, Hr, mapx, mapy)
        return self._map_cache[key]

    # ------------------------------------------------------------------
    def render_pinhole(self, quads, Kr, R, t, Wr, Hr, base=None):
        """Rasterise quads into a pinhole canvas. Returns color(float32), invz, label."""
        if base is None:
            color = np.zeros((Hr, Wr, 3), np.float32)
            invz = np.zeros((Hr, Wr), np.float32)
            label = np.zeros((Hr, Wr), np.int16)
        else:
            color, invz, label = (b.copy() for b in base)
        C = -R.T @ t
        Kinv = np.linalg.inv(Kr)
        for q in quads:
            n_w = q.normal
            if not q.two_sided and n_w @ (C - q.P0) <= 0:
                continue  # back-facing
            Pc = q.corners() @ R.T + t
            poly = _clip_near(Pc)
            if len(poly) < 3:
                continue
            uv = (poly[:, :2] / poly[:, 2:3]) * np.array([Kr[0, 0], Kr[1, 1]]) + Kr[:2, 2]
            uv = np.clip(uv, -3e6, 3e6)  # overflow guard only (int32 with 8 fractional bits)
            x0 = max(int(np.floor(uv[:, 0].min())) - 1, 0)
            y0 = max(int(np.floor(uv[:, 1].min())) - 1, 0)
            x1 = min(int(np.ceil(uv[:, 0].max())) + 2, Wr)
            y1 = min(int(np.ceil(uv[:, 1].max())) + 2, Hr)
            if x1 <= x0 or y1 <= y0:
                continue
            bw, bh = x1 - x0, y1 - y0
            # polygon mask with 8 bits of sub-pixel precision
            mask = np.zeros((bh, bw), np.uint8)
            pts = np.round((uv - [x0, y0]) * 256).astype(np.int32)
            cv2.fillPoly(mask, [pts], 1, lineType=cv2.LINE_8, shift=8)
            if not mask.any():
                continue
            # inverse depth (affine in pixel coords)
            n_c = R @ n_w
            d_c = n_c @ (R @ q.P0 + t)
            abc = (n_c @ Kinv) / d_c
            us = np.arange(x0, x1, dtype=np.float32)
            vs = np.arange(y0, y1, dtype=np.float32)
            iz = abc[0] * us[None, :] + abc[1] * vs[:, None] + abc[2]
            zb = invz[y0:y1, x0:x1]
            m = (mask > 0) & (iz > zb)
            if not m.any():
                continue
            # texture homography: tex (a, b) -> canvas pixel
            th, tw = q.tex.shape[:2]
            Hm = Kr @ np.c_[R @ (q.U / tw), R @ (q.V / th), R @ q.P0 + t]
            # texture pixel centres are at integer coords + 0.5 in [0, tw]
            Hm = Hm @ np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1.0]])
            Tm = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]]) @ Hm
            warped = cv2.warpPerspective(q.tex, Tm, (bw, bh), flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_REPLICATE)
            cb = color[y0:y1, x0:x1]
            cb[m] = warped[m].astype(np.float32) * q.shade
            zb[m] = iz[m]
            label[y0:y1, x0:x1][m] = q.label
        return color, invz, label

    # ------------------------------------------------------------------
    def render(self, quads, cam: Camera, sensor: SensorModel | None = None, rng=None,
               static_cache=None, return_cache=False, cover_label=None):
        """Full render. static_cache lets the static scene be reused for a fixed camera."""
        Kr, Wr, Hr, mapx, mapy = self._render_K(cam)
        if static_cache is not None:
            color, invz, label = self.render_pinhole(quads, Kr, cam.R, cam.t, Wr, Hr, base=static_cache)
        else:
            color, invz, label = self.render_pinhole(quads, Kr, cam.R, cam.t, Wr, Hr)
        if return_cache:
            return (color, invz, label)
        hi = cv2.remap(color, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        lab_hi = cv2.remap(label, mapx, mapy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        img = cv2.resize(hi, (cam.width, cam.height), interpolation=cv2.INTER_AREA)
        lab = lab_hi[(self.ss - 1) // 2::self.ss, (self.ss - 1) // 2::self.ss][:cam.height, :cam.width]
        img = apply_sensor(img, sensor, rng) if sensor is not None else np.clip(img, 0, 255).astype(np.uint8)
        if cover_label is not None:
            # sub-pixel-unbiased coverage of one label (area fraction per final pixel, 0..255)
            cov = cv2.resize((lab_hi == cover_label).astype(np.float32), (cam.width, cam.height),
                             interpolation=cv2.INTER_AREA)
            return img, lab, (cov * 255 + 0.5).astype(np.uint8)
        return img, lab


def render_rolling_shutter(renderer: Renderer, quads, cam: Camera, pose_fn, n_bands=72, sensor=None, rng=None,
                           cover_label=None):
    """Rolling-shutter image: rows of band b are exposed with pose_fn(tau_b), tau in [0,1] top->bottom.

    Each band is rendered only over the pinhole rows its distorted rows need, so the cost is close to a
    single global-shutter render."""
    ss = renderer.ss
    Kr, Wr, Hr, mapx, mapy = renderer._render_K(cam)
    H, W = cam.height, cam.width
    edges = np.linspace(0, H, n_bands + 1).astype(int)
    img = np.zeros((H, W, 3), np.float32)
    cov = np.zeros((H, W), np.float32) if cover_label is not None else None
    for b in range(n_bands):
        r0, r1 = edges[b], edges[b + 1]
        if r1 <= r0:
            continue
        R, t = pose_fn((r0 + r1) / 2.0 / H)
        my = mapy[r0 * ss:r1 * ss]
        mx = mapx[r0 * ss:r1 * ss]
        y0 = max(int(np.floor(my.min())) - 2, 0)
        y1 = min(int(np.ceil(my.max())) + 3, Hr)
        Kb = Kr.copy()
        Kb[1, 2] -= y0
        col, _, lab = renderer.render_pinhole(quads, Kb, R, t, Wr, y1 - y0)
        hi = cv2.remap(col, mx, my - y0, cv2.INTER_LINEAR)
        img[r0:r1] = cv2.resize(hi, (W, r1 - r0), interpolation=cv2.INTER_AREA)
        if cover_label is not None:
            lh = cv2.remap(lab, mx, my - y0, cv2.INTER_NEAREST)
            cov[r0:r1] = cv2.resize((lh == cover_label).astype(np.float32), (W, r1 - r0), interpolation=cv2.INTER_AREA)
    out = apply_sensor(img, sensor, rng) if sensor is not None else np.clip(img, 0, 255).astype(np.uint8)
    if cover_label is not None:
        return out, (cov * 255 + 0.5).astype(np.uint8)
    return out


def interp_pose(P0, P1, a):
    """Interpolate world->camera poses: camera centre linearly, rotation by slerp (a may be <0 or >1)."""
    from geometry import rvec_of, rodrigues
    (R0, t0), (R1, t1) = P0, P1
    C0, C1 = -R0.T @ t0, -R1.T @ t1
    dR = R1 @ R0.T
    R = rodrigues(a * rvec_of(dR)) @ R0
    C = C0 + a * (C1 - C0)
    return R, -R @ C


class StaticCamera:
    """Fixed camera (CCTV): render the static room once, then re-render only the
    window around moving objects (the tracking cube) for every frame."""

    def __init__(self, renderer: Renderer, static_quads, cam: Camera):
        self.r, self.cam = renderer, cam
        self.Kr, self.Wr, self.Hr, self.mapx, self.mapy = renderer._render_K(cam)
        self.canvas = renderer.render_pinhole(static_quads, self.Kr, cam.R, cam.t, self.Wr, self.Hr)
        hi = cv2.remap(self.canvas[0], self.mapx, self.mapy, cv2.INTER_LINEAR)
        self.static_img = cv2.resize(hi, (cam.width, cam.height), interpolation=cv2.INTER_AREA)
        lab_hi = cv2.remap(self.canvas[2], self.mapx, self.mapy, cv2.INTER_NEAREST)
        ss = renderer.ss
        self.static_lab = lab_hi[(ss - 1) // 2::ss, (ss - 1) // 2::ss][:cam.height, :cam.width]

    def render(self, dyn_quads, sensor=None, rng=None, margin=12):
        cam, ss = self.cam, self.r.ss
        img = self.static_img.copy()
        lab = self.static_lab.copy()
        corners = np.vstack([q.corners() for q in dyn_quads])
        uv, z = cam.project(corners)
        if np.all(z > 0):
            x0 = int(max(np.floor(uv[:, 0].min()) - margin, 0)); x1 = int(min(np.ceil(uv[:, 0].max()) + margin, cam.width))
            y0 = int(max(np.floor(uv[:, 1].min()) - margin, 0)); y1 = int(min(np.ceil(uv[:, 1].max()) + margin, cam.height))
            if x1 > x0 and y1 > y0:
                mx = self.mapx[y0 * ss:y1 * ss, x0 * ss:x1 * ss]
                my = self.mapy[y0 * ss:y1 * ss, x0 * ss:x1 * ss]
                px0 = max(int(np.floor(mx.min())) - 2, 0); px1 = min(int(np.ceil(mx.max())) + 3, self.Wr)
                py0 = max(int(np.floor(my.min())) - 2, 0); py1 = min(int(np.ceil(my.max())) + 3, self.Hr)
                sub = tuple(c[py0:py1, px0:px1].copy() for c in self.canvas)
                Ks = self.Kr.copy(); Ks[0, 2] -= px0; Ks[1, 2] -= py0
                col, _, labc = self.r.render_pinhole(dyn_quads, Ks, cam.R, cam.t, px1 - px0, py1 - py0, base=sub)
                hi = cv2.remap(col, mx - px0, my - py0, cv2.INTER_LINEAR)
                img[y0:y1, x0:x1] = cv2.resize(hi, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
                lh = cv2.remap(labc, mx - px0, my - py0, cv2.INTER_NEAREST)
                lab[y0:y1, x0:x1] = lh[(ss - 1) // 2::ss, (ss - 1) // 2::ss][:y1 - y0, :x1 - x0]
        img = apply_sensor(img, sensor, rng) if sensor is not None else np.clip(img, 0, 255).astype(np.uint8)
        return img, lab


def apply_sensor(img, s: SensorModel, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    x = img.astype(np.float32) * s.exposure
    if s.blur_sigma > 0:
        x = cv2.GaussianBlur(x, (0, 0), s.blur_sigma)
    if s.motion_px > 0.5:
        L = int(np.ceil(s.motion_px)) | 1
        k = np.zeros((L, L), np.float32)
        c = L // 2
        dx, dy = np.cos(np.radians(s.motion_angle)), np.sin(np.radians(s.motion_angle))
        for a in np.linspace(-s.motion_px / 2, s.motion_px / 2, 4 * L):
            k[int(round(c + a * dy)), int(round(c + a * dx))] += 1
        k /= k.sum()
        x = cv2.filter2D(x, -1, k)
    if s.vignette > 0:
        h, w = x.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        r2 = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / ((w / 2) ** 2 + (h / 2) ** 2)
        x *= (1 - s.vignette * r2)[..., None]
    if s.noise_shot > 0 or s.noise_read > 0:
        sd = np.sqrt((s.noise_shot ** 2) * 255.0 * np.maximum(x, 0) + s.noise_read ** 2)
        x = x + sd * rng.standard_normal(x.shape).astype(np.float32)
    x = np.clip(x, 0, 255).astype(np.uint8)
    if s.jpeg_quality and s.jpeg_quality < 100:
        ok, buf = cv2.imencode('.jpg', x, [cv2.IMWRITE_JPEG_QUALITY, int(s.jpeg_quality)])
        x = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return x
