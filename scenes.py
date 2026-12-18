"""Tabletop photos with known fruit diameters, rendered through a real camera model."""
from pathlib import Path

import cv2
import numpy as np

from sizer import CARD_MM

K = np.array([[1450.0, 0, 800], [0, 1450.0, 600], [0, 0, 1]])
DIST = np.array([-0.12, 0.05, 0, 0, 0.0])
SIZE = (1600, 1200)


def chessboards(rng, n=14, cols=9, rows=6, sq=25.0):
    """Views of a printed chessboard for the one-time calibration."""
    s = 8
    tex = np.full(((rows + 3) * 25 * s // 5, (cols + 3) * 25 * s // 5), 255, np.uint8)
    u = 25 * s // 5
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                tex[(r + 1) * u:(r + 2) * u, (c + 1) * u:(c + 2) * u] = 25
    out = []
    while len(out) < n:
        rv = np.array([rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), rng.uniform(-0.3, 0.3)])
        t = np.array([rng.uniform(-190, -60), rng.uniform(-130, -40), rng.uniform(420, 640)])
        Rm = cv2.Rodrigues(rv)[0]
        H = K @ np.c_[Rm[:, :2], t]
        S = np.diag([sq / u, sq / u, 1.0]) @ np.array([[1, 0, -2 * u], [0, 1, -2 * u], [0, 0, 1.0]])
        img = cv2.warpPerspective(tex, H @ S, SIZE, borderValue=150, flags=cv2.INTER_AREA)
        out.append(distort(cv2.GaussianBlur(img, (3, 3), 0)))
    return out


_maps = None


def distort(img):
    """Apply lens distortion to an ideal pinhole image."""
    global _maps
    if _maps is None:
        g = np.stack(np.meshgrid(np.arange(SIZE[0]), np.arange(SIZE[1])), -1).astype(np.float64).reshape(-1, 1, 2)
        u = cv2.undistortPoints(g, K, DIST, P=K).reshape(SIZE[1], SIZE[0], 2).astype(np.float32)
        _maps = u[..., 0], u[..., 1]
    return cv2.remap(img, *_maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def cutout(path):
    """Fruits-360 photo, cropped to the fruit, with an alpha mask from its white background."""
    im = cv2.resize(cv2.imread(str(path)), (400, 400), interpolation=cv2.INTER_CUBIC)
    m = (im.min(2) < 235).astype(np.uint8)
    c = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    return cv2.resize(im[y:y + h, x:x + w], (400, 400))


def render(rng, n=5):
    C = np.array([rng.uniform(60, 160), rng.uniform(-260, -140), rng.uniform(380, 520)])
    z = np.array([130.0, 90, 0]) - C
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    P = K @ np.c_[R, -R @ C]
    img = np.full((SIZE[1], SIZE[0], 3), rng.uniform(165, 205), np.float32) * (0.99, 1.0, 1.02)
    img += cv2.resize(rng.normal(0, 1, (300, 400)).astype(np.float32), SIZE)[..., None] * 4
    proj = lambda p: (np.c_[p, np.ones(len(p))] @ P.T)[:, :2] / (np.c_[p, np.ones(len(p))] @ P.T)[:, 2:]
    w, h = CARD_MM
    ox, oy = rng.uniform(-10, 20), rng.uniform(30, 60)
    q = proj(np.array([[ox, oy, 0], [ox + w, oy, 0], [ox + w, oy + h, 0], [ox, oy + h, 0]]))
    cv2.fillConvexPoly(img, np.round(q * 16).astype(np.int32), (150, 80, 30), cv2.LINE_AA, 4)
    files, spots, truth, items = sorted(Path("samples").glob("*.jpg")), [], [], []
    while len(items) < n:
        r = rng.uniform(20, 37)
        c = np.array([rng.uniform(95, 290), rng.uniform(-20, 210), r])
        if np.hypot(c[0] - ox - w / 2, c[1] - oy - h / 2) < r + 55 or any(np.hypot(*(c - o)[:2]) < r + o[2] + 12 for o in spots):
            continue
        a = proj(c[None])[0]
        if not (130 < a[0] < SIZE[0] - 130 and 130 < a[1] < SIZE[1] - 130):
            continue
        spots.append(c)
        items.append(files[rng.integers(len(files))])
    for c, f in sorted(zip(spots, items), key=lambda t: -np.linalg.norm(t[0] - C)):
        r = c[2]
        d = np.linalg.norm(c - C)
        v = (c - C) / d
        up = np.array([0, 0, 1.0]) - v[2] * v; up /= np.linalg.norm(up)
        sx = np.cross(v, up)
        # The visible rim of a sphere is a circle in front of its centre.
        cc, rr = c - v * r * r / d, r * np.sqrt(1 - (r / d) ** 2)
        th = np.linspace(0, 2 * np.pi, 90)
        sh = proj(np.c_[c[0] + 0.15 * r + r * np.cos(th), c[1] + 0.1 * r + r * np.sin(th), 0 * th])
        lay = np.ones(img.shape[:2], np.float32)
        cv2.fillPoly(lay, [np.int32(sh)], 0.62)
        img *= cv2.GaussianBlur(lay, (0, 0), 9)[..., None]
        quad = proj(np.array([cc - sx * rr + up * rr, cc + sx * rr + up * rr, cc + sx * rr - up * rr, cc - sx * rr - up * rr]))
        rim = proj(cc + rr * (np.cos(th)[:, None] * sx + np.sin(th)[:, None] * up))
        tex = cutout(f).astype(np.float32)
        M = cv2.getPerspectiveTransform(np.float32([[0, 0], [400, 0], [400, 400], [0, 400]]), np.float32(quad))
        wt = cv2.warpPerspective(tex, M, SIZE, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        al = np.zeros(img.shape[:2], np.float32)
        cv2.fillPoly(al, [np.round(rim * 16).astype(np.int32)], 1.0, cv2.LINE_AA, 4)
        # White corners of the photo are replaced by the fruit's own colour.
        bad = wt.min(2) > 215
        wt[bad] = np.median(wt[(al > 0.9) & ~bad], 0)
        img = img * (1 - al[..., None]) + wt * al[..., None]
        uv = cv2.projectPoints(c[None], cv2.Rodrigues(R)[0], -R @ C, K, DIST)[0].ravel()
        truth.append({"mm": 2 * r, "uv": uv, "kind": f.stem.split("_")[0]})
    img = distort(cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (3, 3), 0)).astype(np.float32)
    return np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8), truth
