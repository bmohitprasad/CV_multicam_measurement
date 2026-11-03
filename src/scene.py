"""Synthetic room, objects, markers, tracking cube and camera trajectories."""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import cv2

from render import Quad, Camera
from geometry import look_at, K_from_hfov, rodrigues, compose, random_rotation

ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)


# ----------------------------------------------------------------------------
# Procedural textures
# ----------------------------------------------------------------------------
def noise_texture(rng, h, w, base, octaves=5, amp=60, scale0=4):
    """Multi-octave value noise around a base colour."""
    img = np.zeros((h, w), np.float32)
    a = 1.0
    s = scale0
    for _ in range(octaves):
        g = rng.standard_normal((max(2, int(h / max(h, w) * s)), max(2, int(w / max(h, w) * s)))).astype(np.float32)
        img += a * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        a *= 0.55
        s *= 2.3
    img = img / (np.abs(img).max() + 1e-6)
    out = np.clip(np.asarray(base, np.float32)[None, None, :] + amp * img[..., None], 0, 255)
    return out


def printed_texture(rng, h, w, density=1.0, base=None):
    """Cardboard-like texture with printed shapes and glyphs: rich SIFT features."""
    base = rng.uniform(90, 210, 3) if base is None else np.asarray(base, float)
    t = np.clip(noise_texture(rng, h, w, base, amp=35), 0, 255).astype(np.uint8)
    n_shapes = int(density * 40 * (h * w) / 1e6) + 5
    for _ in range(n_shapes):
        col = tuple(float(c) for c in rng.uniform(0, 255, 3))
        kind = rng.integers(0, 4)
        x, y = int(rng.uniform(0, w)), int(rng.uniform(0, h))
        r = int(rng.uniform(0.01, 0.08) * max(h, w))
        if kind == 0:
            cv2.circle(t, (x, y), r, col, -1 if rng.random() < 0.6 else max(2, r // 6), cv2.LINE_AA)
        elif kind == 1:
            cv2.rectangle(t, (x, y), (x + r, y + int(r * rng.uniform(0.3, 1.5))), col, -1, cv2.LINE_AA)
        elif kind == 2:
            pts = (np.array([x, y]) + rng.normal(0, r, (5, 2))).astype(np.int32)
            cv2.fillPoly(t, [pts], col, cv2.LINE_AA)
        else:
            txt = ''.join(rng.choice(list('ABCDEFGHJKLMNPQRSTUVWXYZ0123456789'), int(rng.integers(3, 8))))
            cv2.putText(t, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, r / 30.0 + 0.5, col,
                        max(1, r // 15), cv2.LINE_AA)
    return t


def plain_texture(rng, h, w, base=None, amp=6):
    base = rng.uniform(90, 210, 3) if base is None else np.asarray(base, float)
    return np.clip(noise_texture(rng, h, w, base, amp=amp), 0, 255).astype(np.uint8)


def wood_texture(rng, h, w):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    n = noise_texture(rng, h, w, [0, 0, 0], amp=1.0, scale0=3)[..., 0]
    rings = np.sin((yy / h * 40 + 6 * n) * np.pi)
    base = np.array([60, 105, 150], np.float32)  # BGR brownish
    t = base + 25 * rings[..., None] + noise_texture(rng, h, w, [0, 0, 0], amp=18)
    return np.clip(t, 0, 255).astype(np.uint8)


def aruco_texture(marker_id, px=400, border_frac=0.25):
    """Marker image with white quiet zone; returns (tex, inner_frac)."""
    m = cv2.aruco.generateImageMarker(ARUCO_DICT, int(marker_id), px)
    b = int(round(px * border_frac))
    img = cv2.copyMakeBorder(m, b, b, b, b, cv2.BORDER_CONSTANT, value=255)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img, px / (px + 2 * b)


# ----------------------------------------------------------------------------
# Primitive builders
# ----------------------------------------------------------------------------
LIGHT_DIR = np.array([0.3, 0.5, 1.0]) / np.linalg.norm([0.3, 0.5, 1.0])


def shade_of(n, ambient=0.55):
    return float(np.clip(ambient + (1 - ambient) * max(0.0, n @ LIGHT_DIR), 0.2, 1.2))


def orient(P0, U, V, outward):
    """Return (P0, U, V) whose visible normal V x U points along `outward` (mirrors if needed)."""
    if np.cross(V, U) @ np.asarray(outward, float) < 0:
        return P0 + U, -U, V
    return P0, U, V


def box_quads(rng, centre, dims, yaw_deg, label, tex_fn, px_per_mm=3.0, bottom=True):
    """Six outward-facing quads of a box. centre = (x, y, z_bottom)."""
    L, W, H = dims
    R = rodrigues([0, 0, np.radians(yaw_deg)])
    c = np.asarray(centre, float)
    o = c + R @ np.array([-L / 2, -W / 2, 0.0])
    ex, ey, ez = R @ np.array([L, 0, 0.0]), R @ np.array([0, W, 0.0]), np.array([0, 0, H])
    faces = [
        (o + ez, ex, ey),            # top    (normal +z)
        (o + ey, ex, -ey),           # bottom (normal -z)  P0=o+ey, U=ex, V=-ey -> n = ex x -ey = -z
        (o, ex, ez),                 # front  (normal -y_obj): ex x ez = -ey dir
        (o + ex + ey, -ex, ez),      # back   (normal +y_obj)
        (o + ey, -ey, ez),           # left   (normal -x_obj)
        (o + ex, ey, ez),            # right  (normal +x_obj)
    ]
    quads = []
    ctr = c + np.array([0, 0, H / 2])
    for i, (P0, U, V) in enumerate(faces):
        if i == 1 and not bottom:
            continue
        P0, U, V = orient(P0, U, V, P0 + 0.5 * U + 0.5 * V - ctr)
        n = np.cross(V, U)
        n /= np.linalg.norm(n)
        tw = max(8, int(np.linalg.norm(U) * 1000 * px_per_mm))
        th = max(8, int(np.linalg.norm(V) * 1000 * px_per_mm))
        quads.append(Quad(P0, U, V, tex_fn(rng, th, tw), label=label, shade=shade_of(n)))
    return quads


def cylinder_quads(rng, centre, radius, height, label, px_per_mm=3.0, n_facets=128, plain=False):
    """Vertical capped cylinder from planar facets + a disc-shaped top cap (bottom hidden)."""
    c = np.asarray(centre, float)
    circ = 2 * np.pi * radius
    tw, th = max(16, int(circ * 1000 * px_per_mm)), max(8, int(height * 1000 * px_per_mm))
    wrap = plain_texture(rng, th, tw, amp=4) if plain else printed_texture(rng, th, tw, density=1.0)
    quads = []
    ang = np.linspace(0, 2 * np.pi, n_facets + 1)
    for k in range(n_facets):
        a0, a1 = ang[k], ang[k + 1]
        p0 = c + radius * np.array([np.cos(a0), np.sin(a0), 0])
        p1 = c + radius * np.array([np.cos(a1), np.sin(a1), 0])
        U, V = p1 - p0, np.array([0, 0, height])
        x0, x1 = int(k * tw / n_facets), max(int((k + 1) * tw / n_facets), int(k * tw / n_facets) + 2)
        tex = np.ascontiguousarray(wrap[::-1, x0:x1])
        mid = 0.5 * (a0 + a1)
        out = np.array([np.cos(mid), np.sin(mid), 0])
        P0, U2, V2 = orient(p0, U, V, out)
        if not np.allclose(P0, p0):
            tex = np.ascontiguousarray(tex[:, ::-1])
        quads.append(Quad(P0, U2, V2, tex, label=label, shade=shade_of(out)))
    # top cap: square texture restricted to a disc polygon
    s_ = 2 * radius
    P0 = c + np.array([-radius, radius, height])
    U, V = np.array([s_, 0, 0]), np.array([0, -s_, 0])     # visible normal V x U = +z
    t = np.linspace(0, 2 * np.pi, n_facets, endpoint=False)
    poly = np.c_[0.5 + 0.5 * np.cos(t), 0.5 - 0.5 * np.sin(t)]
    cap_px = max(16, int(s_ * 1000 * px_per_mm))
    cap = plain_texture(rng, cap_px, cap_px, amp=4) if plain else printed_texture(rng, cap_px, cap_px, density=1.0)
    quads.append(Quad(P0, U, V, cap, label=label, shade=shade_of(np.array([0, 0, 1.0])), uv_poly=poly))
    return quads


@dataclass
class ObjectSpec:
    name: str
    dims: tuple          # (L, W, H) metres
    centre: tuple        # (x, y, z_bottom)
    yaw_deg: float
    label: int
    texture: str = 'printed'   # printed | plain
    shape: str = 'box'         # box | cylinder (dims = (D, D, H))

    def corners(self):
        L, W, H = self.dims
        R = rodrigues([0, 0, np.radians(self.yaw_deg)])
        c = np.asarray(self.centre, float)
        out = []
        for z in (0, H):
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                out.append(c + R @ np.array([sx * L / 2, sy * W / 2, 0]) + [0, 0, z])
        return np.array(out)


@dataclass
class Room:
    size: tuple = (5.0, 4.0, 2.8)
    quads: list = field(default_factory=list)
    objects: list = field(default_factory=list)
    markers: dict = field(default_factory=dict)   # id -> (4,3) world corners of the black square
    table_top: float = 0.75


def build_room(rng, objects, table=True, floor_markers=True, table_marker=None, px_per_mm_obj=3.0,
               plain_objects=False):
    """Build the room quads. objects: list of ObjectSpec (bottom z set by caller)."""
    Lx, Ly, Lz = 5.0, 4.0, 2.8
    room = Room(size=(Lx, Ly, Lz))
    q = room.quads
    # floor (wood, 0.8 px/mm) and walls (painted, low texture with some posters)
    q.append(Quad(np.array([0, Ly, 0.0]), np.array([Lx, 0, 0.0]), np.array([0, -Ly, 0.0]),
                  wood_texture(rng, int(Ly * 800), int(Lx * 800)), label=0, shade=0.95))
    walls = [
        (np.array([0, 0, Lz]), np.array([Lx, 0, 0.0]), np.array([0, 0, -Lz])),      # y=0 wall, normal +y
        (np.array([Lx, Ly, Lz]), np.array([-Lx, 0, 0.0]), np.array([0, 0, -Lz])),   # y=Ly wall, normal -y
        (np.array([0, Ly, Lz]), np.array([0, -Ly, 0.0]), np.array([0, 0, -Lz])),    # x=0 wall, normal +x
        (np.array([Lx, 0, Lz]), np.array([0, Ly, 0.0]), np.array([0, 0, -Lz])),     # x=Lx wall, normal -x
    ]
    for P0, U, V in walls:
        P0, U, V = orient(P0, U, V, np.array([Lx / 2, Ly / 2, Lz / 2]) - (P0 + 0.5 * U + 0.5 * V))
        tw, th = int(np.linalg.norm(U) * 300), int(np.linalg.norm(V) * 300)
        tex = plain_texture(rng, th, tw, base=rng.uniform(170, 225, 3), amp=10)
        for _ in range(4):  # posters
            x, y = int(rng.uniform(0.1, 0.8) * tw), int(rng.uniform(0.15, 0.5) * th)
            pw, ph = int(rng.uniform(0.08, 0.18) * tw), int(rng.uniform(0.15, 0.3) * th)
            tex[y:y + ph, x:x + pw] = printed_texture(rng, ph, pw, density=3)[:tex[y:y + ph, x:x + pw].shape[0], :tex[y:y + ph, x:x + pw].shape[1]]
        q.append(Quad(P0, U, V, tex, label=0, shade=0.9))
    # ceiling (normal -z)
    q.append(Quad(np.array([0, 0, Lz]), np.array([Lx, 0, 0.0]), np.array([0, Ly, 0.0]),
                  plain_texture(rng, 400, 500, base=[235, 235, 235], amp=4), label=0, shade=0.8))
    z0 = 0.0
    if table:
        # table: top slab 1.6 x 0.9 x 0.04 m at 0.75 m with four legs
        tc = np.array([2.5, 2.0])
        top = box_quads(rng, (tc[0], tc[1], 0.71), (1.6, 0.9, 0.04), 0, 0,
                        lambda r, h, w: wood_texture(r, h, w), px_per_mm=1.0)
        q += top
        for sx in (-0.72, 0.72):
            for sy in (-0.37, 0.37):
                q += box_quads(rng, (tc[0] + sx, tc[1] + sy, 0.0), (0.05, 0.05, 0.71), 0, 0,
                               lambda r, h, w: plain_texture(r, h, w, base=[40, 40, 40]), px_per_mm=0.3, bottom=False)
        z0 = 0.75
        room.table_top = z0
    if floor_markers:
        # 6 floor markers, 200 mm black square, used as the CCTV world-frame survey
        mid = 0
        for x, y in [(1.0, 1.0), (4.0, 1.0), (1.0, 3.0), (4.0, 3.0), (2.5, 0.8), (2.5, 3.3)]:
            add_marker(room, mid, centre=(x, y, 0.0005), size=0.20, normal='z', yaw=rng.uniform(0, 90))
            mid += 1
    if table_marker is not None:
        x, y, size = table_marker
        add_marker(room, 30, centre=(x, y, z0 + 0.0003), size=size, normal='z', yaw=15)
    for o in objects:
        o.centre = (o.centre[0], o.centre[1], z0 if o.centre[2] is None else o.centre[2])
        tex_fn = (lambda r, h, w: plain_texture(r, h, w, amp=4)) if (plain_objects or o.texture == 'plain') \
            else (lambda r, h, w: printed_texture(r, h, w, density=1.0))
        if o.shape == 'cylinder':
            q += cylinder_quads(rng, o.centre, o.dims[0] / 2, o.dims[2], o.label, px_per_mm=px_per_mm_obj,
                                plain=(plain_objects or o.texture == 'plain'))
        else:
            q += box_quads(rng, o.centre, o.dims, o.yaw_deg, o.label, tex_fn, px_per_mm=px_per_mm_obj)
        room.objects.append(o)
    return room


def add_marker(room, mid, centre, size, normal='z', yaw=0.0, label=0):
    """Add a planar ArUco marker (black square of side `size`) lying on a horizontal surface."""
    tex, inner = aruco_texture(mid, px=480)
    full = size / inner
    R = rodrigues([0, 0, np.radians(yaw)])
    ex, ey = R @ np.array([full, 0, 0]), R @ np.array([0, -full, 0])  # visible normal V x U = +z
    P0 = np.asarray(centre, float) - 0.5 * ex - 0.5 * ey
    room.quads.append(Quad(P0, ex, ey, tex, label=label, shade=1.0))
    # black-square corners in OpenCV ArUco order (TL, TR, BR, BL in texture coords)
    a = (1 - inner) / 2
    tl = P0 + a * ex + a * ey
    room.markers[mid] = np.array([tl, tl + inner * ex, tl + inner * ex + inner * ey, tl + inner * ey])


# ----------------------------------------------------------------------------
# Tracking cube mounted on the phone
# ----------------------------------------------------------------------------
@dataclass
class TrackerCube:
    """A cube with ArUco markers on 5 faces, rigidly mounted above the phone camera.

    Cube frame: origin at cube centre, axes aligned with the phone camera frame
    (x right, y down, z forward).  X_cam = R_cc @ X_cube + t_cc (hand-eye).
    """
    side: float = 0.10
    marker_frac: float = 0.8
    ids: tuple = (40, 41, 42, 43, 44)
    R_cc: np.ndarray = field(default_factory=lambda: np.eye(3))
    t_cc: np.ndarray = field(default_factory=lambda: np.array([0.0, -0.11, -0.02]))  # cube centre 11 cm above, 2 cm behind the lens

    def faces_local(self):
        """(P0, U, V) per face in the cube frame, outward normals; top(-y), +x, -x, +z(front), -z(back)."""
        s = self.side / 2
        return {
            40: (np.array([-s, -s, s]), np.array([2 * s, 0, 0]), np.array([0, 0, -2 * s])),   # top (normal -y = up)
            41: (np.array([s, -s, -s]), np.array([0, 0, 2 * s]), np.array([0, 2 * s, 0])),    # +x side
            42: (np.array([-s, -s, s]), np.array([0, 0, -2 * s]), np.array([0, 2 * s, 0])),   # -x side
            43: (np.array([-s, -s, -s]), np.array([2 * s, 0, 0]), np.array([0, 2 * s, 0])),   # back (normal -z, towards the user)
            44: (np.array([s, -s, s]), np.array([-2 * s, 0, 0]), np.array([0, 2 * s, 0])),   # front (normal +z)
        }

    def marker_corners_local(self):
        out = {}
        a = (1 - self.marker_frac) / 2
        for mid, (P0, U, V) in self.faces_local().items():
            tl = P0 + a * U + a * V
            m = self.marker_frac
            out[mid] = np.array([tl, tl + m * U, tl + m * U + m * V, tl + m * V])
        return out

    def quads_world(self, R_cw, t_cw):
        """Cube quads in world, given camera->world pose (R_cw, t_cw)."""
        quads = []
        Rcc_inv = self.R_cc.T
        for mid, (P0, U, V) in self.faces_local().items():
            tex, inner = aruco_texture(mid, px=320, border_frac=(1 / self.marker_frac - 1) / 2)
            # cube frame -> camera frame -> world
            P0c = self.R_cc @ P0 + self.t_cc
            Uc, Vc = self.R_cc @ U, self.R_cc @ V
            quads.append(Quad(R_cw @ P0c + t_cw, R_cw @ Uc, R_cw @ Vc, tex, label=99, shade=1.0))
        return quads


# ----------------------------------------------------------------------------
# Cameras and trajectories
# ----------------------------------------------------------------------------
def cctv_camera(position=(0.15, 0.15, 2.6), target=(2.5, 2.0, 0.8), res=(3840, 2160), hfov=95.0,
                dist=(-0.08, 0.02, 0, 0, 0)):
    W, H = res
    K = K_from_hfov(W, H, hfov)
    R, t = look_at(position, target)
    return Camera(K=K, dist=np.array(dist, float), width=W, height=H, R=R, t=t)


def phone_intrinsics(res=(1920, 1440), hfov=66.0, dist=(0.06, -0.12, 0, 0, 0)):
    W, H = res
    K = K_from_hfov(W, H, hfov, cx=(W - 1) / 2 + 3.7, cy=(H - 1) / 2 - 2.1)
    return K, np.array(dist, float), W, H


def handheld_trajectory(rng, target, n=60, radius=(0.55, 0.85), arc_deg=(200, 300), height=(0.25, 0.65),
                        start_deg=None, jitter_deg=2.5, look_jitter=0.03):
    """Orbit-like hand-held sweep around the target with hand shake.

    Returns list of world->camera (R, t)."""
    start = rng.uniform(0, 360) if start_deg is None else start_deg
    arc = rng.uniform(*arc_deg)
    angs = np.radians(start + np.linspace(0, arc, n) + rng.normal(0, 1.5, n))
    r = rng.uniform(*radius) + 0.06 * np.sin(np.linspace(0, 3 * np.pi, n) + rng.uniform(0, 6))
    hz = np.interp(np.linspace(0, 1, n), [0, 0.5, 1], [rng.uniform(*height), rng.uniform(*height), rng.uniform(*height)])
    target = np.asarray(target, float)
    poses = []
    for a, ri, h in zip(angs, r, hz):
        C = target + np.array([ri * np.cos(a), ri * np.sin(a), h])
        tgt = target + rng.normal(0, look_jitter, 3)
        R, t = look_at(C, tgt, roll_deg=rng.normal(0, jitter_deg))
        poses.append((R, t))
    return poses
