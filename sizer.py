"""Measure round produce in millimetres from one calibrated photo with a bank card beside it."""
import cv2
import numpy as np

CARD_MM = (85.60, 53.98)


def find_card(img):
    """Blue-backed card: the largest bluish four-sided region."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (95, 90, 50), (130, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cs = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not cs:
        return None
    hull = cv2.convexHull(max(cs, key=cv2.contourArea))
    q = cv2.approxPolyDP(hull, 0.04 * cv2.arcLength(hull, True), True)
    if len(q) != 4:
        return None
    g = cv2.GaussianBlur(hsv[..., 1], (3, 3), 0)
    q = cv2.cornerSubPix(g, np.float32(q), (6, 6), (-1, -1), (3, 40, 0.01)).reshape(4, 2)
    side = np.linalg.norm(q - np.roll(q, -1, 0), axis=1)
    return q if side[0] + side[2] >= side[1] + side[3] else np.roll(q, -1, 0)


def table_pose(card, K, dist):
    """Pose of the table plane (z = 0, z up) from the four card corners."""
    w, h = CARD_MM
    best = None
    for obj in (np.float32([[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0]]), np.float32([[0, h, 0], [w, h, 0], [w, 0, 0], [0, 0, 0]])):
        for shift in (0, 2):
            q = np.roll(card, shift, 0)
            ok, r, t = cv2.solvePnP(obj, np.float32(q), K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
            R = cv2.Rodrigues(r)[0]
            C = (-R.T @ t).ravel()
            err = np.linalg.norm(cv2.projectPoints(obj, r, t, K, dist)[0].reshape(4, 2) - q, axis=1).mean()
            if ok and C[2] > 0 and (best is None or err < best[0]):
                best = (err, R, C)
    return best[1], best[2]


def segment(img, card):
    """Fruit = pixels more colourful, or much darker, than the table (a soft shadow is neither).

    GrabCut then tightens each outline, and the convex hull closes highlights, since round
    produce has a convex silhouette.
    """
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    ref = np.median(lab.reshape(-1, 3), 0)
    chroma = np.linalg.norm((lab - ref)[..., 1:], axis=2)
    cut = min(14.0, cv2.threshold(np.clip(chroma * 3, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_OTSU)[0] / 3)
    m = ((chroma > cut) | (lab[..., 0] < 0.45 * ref[0])).astype(np.uint8) * 255
    cv2.fillConvexPoly(m, np.int32(cv2.convexHull(np.float32(card) + (np.float32(card) - card.mean(0)) * 0.1)), 0)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    out = []
    for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        if cv2.contourArea(c) < 0.0008 * m.size:
            continue
        hull = cv2.convexHull(c)
        x, y, w, h = cv2.boundingRect(c)
        p = int(0.25 * max(w, h))
        x0, y0, x1, y1 = max(0, x - p), max(0, y - p), min(img.shape[1], x + w + p), min(img.shape[0], y + h + p)
        g = np.full(img.shape[:2], cv2.GC_BGD, np.uint8)
        core = np.zeros_like(m)
        cv2.fillConvexPoly(core, hull, 255)
        rim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        g[cv2.dilate(core, rim) > 0] = cv2.GC_PR_BGD
        g[core > 0] = cv2.GC_PR_FGD
        g[cv2.erode(core, rim) > 0] = cv2.GC_FGD
        g = g[y0:y1, x0:x1].copy()
        cv2.grabCut(img[y0:y1, x0:x1].copy(), g, None, np.zeros((1, 65)), np.zeros((1, 65)), 2, cv2.GC_INIT_WITH_MASK)
        f = ((g == cv2.GC_FGD) | (g == cv2.GC_PR_FGD)).astype(np.uint8)
        cs = cv2.findContours(f, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        if cs:
            out.append(cv2.convexHull(max(cs, key=cv2.contourArea)) + [x0, y0])
    return out


def is_round(contour):
    """Two touching fruits merge into one long outline: that must be reported, not measured."""
    (_, (a, b), _) = cv2.fitEllipse(contour)
    (_, r) = cv2.minEnclosingCircle(contour)
    return min(a, b) / max(a, b) > 0.8 and cv2.contourArea(contour) / (np.pi * r * r) > 0.82


def measure(contour, K, dist, R, C):
    """Two answers: naive (outline laid flat on the table) and sphere-corrected.

    The silhouette of a ball touches a cone of rays. Its half angle a and the ball centre at
    height r give r = distance * sin(a), solved by a short fixed-point loop.
    """
    pts = cv2.undistortPoints(contour.astype(np.float64).reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    rays = np.c_[pts, np.ones(len(pts))]
    rays = (rays / np.linalg.norm(rays, axis=1, keepdims=True)) @ R  # camera to table axes
    n, d = np.linalg.lstsq(rays, np.ones(len(rays)), rcond=None)[0], None
    axis = n / np.linalg.norm(n)                 # a circular cone satisfies ray . axis = cos(a)
    a = np.arccos(np.clip(np.median(rays @ axis), -1, 1))
    r = 30.0
    for _ in range(50):
        t = (C[2] - r) / -axis[2]
        r = t * np.sin(a)
    flat = C + rays * (-C[2] / rays[:, 2])[:, None]
    naive = np.sqrt(4 * cv2.contourArea(np.float32(flat[:, :2])) / np.pi)
    return 2 * float(r), float(naive)


def ripeness(img, contour):
    """Tomato grade from the median hue."""
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.drawContours(m, [contour], -1, 255, -1)
    m = cv2.erode(m, np.ones((9, 9), np.uint8))
    hue = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[m > 0]
    hue = hue[(hue[:, 1] > 60) & (hue[:, 2] > 40)]
    if len(hue) == 0:
        return "unknown"
    h = np.median((hue[:, 0].astype(int) + 20) % 180) - 20
    return "ripe" if h < 11 else "turning" if h < 24 else "unripe"


def size_grade(mm):
    return "S" if mm < 47 else "M" if mm < 57 else "L" if mm < 67 else "XL"


def analyse(img, K, dist):
    card = find_card(img)
    if card is None:
        raise ValueError("Reference card not found")
    R, C = table_pose(card, K, dist)
    items = []
    for c in segment(img, card):
        mm, naive = measure(c, K, dist, R, C)
        items.append({"mm": mm, "naive_mm": naive, "ripeness": ripeness(img, c), "grade": size_grade(mm), "contour": c, "ok": is_round(c)})
    return items, card
