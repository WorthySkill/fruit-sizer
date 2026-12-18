"""Usage:
  python main.py calibrate boards/ --square 25    your chessboard photos (9x6 inner corners), writes camera.npz
  python main.py measure photo.jpg                size and grade fruit in your photo
  python main.py eval                             calibrate and measure on rendered scenes with known sizes
  python main.py demo
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import scenes
import sizer
from utils import caption, fit, read, row, save_gif, save_results


def calibrate(images, square=25.0, size=(9, 6)):
    obj = np.zeros((size[0] * size[1], 3), np.float32)
    obj[:, :2] = np.mgrid[0:size[0], 0:size[1]].T.reshape(-1, 2) * square
    O, I, shape = [], [], None
    for im in images:
        g = im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        ok, c = cv2.findChessboardCorners(g, size)
        if ok:
            O.append(obj); I.append(cv2.cornerSubPix(g, c, (7, 7), (-1, -1), (3, 30, 0.01)))
            shape = g.shape[::-1]
    if len(O) < 5:
        raise SystemExit(f"Only {len(O)} usable chessboard photos; take at least 10")
    rms, K, d, *_ = cv2.calibrateCamera(O, I, shape, None, None, flags=cv2.CALIB_FIX_K3)
    return rms, K, d, len(O)


def draw(img, items, card):
    v = img.copy()
    cv2.polylines(v, [np.int32(card)], True, (40, 220, 255), 4, cv2.LINE_AA)
    for it in items:
        cv2.drawContours(v, [it["contour"]], -1, (60, 220, 60) if it["ok"] else (40, 140, 255), 4, cv2.LINE_AA)
        x, y, w, h = cv2.boundingRect(it["contour"])
        for i, t in enumerate((f"{it['mm']:.1f} mm  {it['grade']}", it["ripeness"]) if it["ok"] else ("touching:", "separate")):
            p = (x + w // 2 - 85, y + h // 2 + 34 * i)
            cv2.putText(v, t, p, 0, 0.95, (0, 0, 0), 6, cv2.LINE_AA)
            cv2.putText(v, t, p, 0, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
    return v


def evaluate(n=30):
    rng = np.random.default_rng(0)
    rms, K, d, used = calibrate(scenes.chessboards(rng))
    np.savez("camera.npz", K=K, dist=d)
    err, naive, total, ripe, flagged = [], [], 0, [], 0
    want = {"tomato-1": "ripe", "tomato-3": "ripe", "tomato-not-ripened": "unripe"}
    for _ in range(n):
        img, truth = scenes.render(rng)
        items, _ = sizer.analyse(img, K, d)
        total += len(truth)
        for t in truth:
            near = [i for i in items if cv2.pointPolygonTest(i["contour"], tuple(map(float, t["uv"])), False) > 0]
            if near and not near[0]["ok"]:
                flagged += 1
            elif near:
                err.append(abs(near[0]["mm"] - t["mm"])); naive.append(abs(near[0]["naive_mm"] - t["mm"]))
                if t["kind"] in want:
                    ripe.append((near[0]["ripeness"] == want[t["kind"]]))
    save_results({"calibration_rms_px": round(rms, 3), "scenes": n, "fruit_measured": f"{len(err)}/{total}", "flagged_as_touching": flagged, "mean_size_error_mm": round(float(np.mean(err)), 2),
                  "p95_size_error_mm": round(float(np.percentile(err, 95)), 2), "mean_error_flat_assumption_mm": round(float(np.mean(naive)), 2),
                  "tomato_ripeness_right_pct": round(100 * float(np.mean(ripe)), 1)})


def demo():
    rng = np.random.default_rng(5)
    _, K, d, _ = calibrate(scenes.chessboards(rng))
    fr = []
    for _ in range(5):
        img, _ = scenes.render(rng)
        fr.append(row([caption(fit(img, width=480), "Photo"), caption(fit(draw(img, *sizer.analyse(img, K, d)), width=480), "Diameter, size grade, ripeness")], 394))
    save_gif(fr, ms=1600, width=960)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["calibrate", "measure", "eval", "demo"])
    ap.add_argument("path", nargs="?")
    ap.add_argument("--square", type=float, default=25.0, help="chessboard square in mm")
    a = ap.parse_args()
    if a.cmd == "calibrate":
        rms, K, d, used = calibrate([read(p) for p in sorted(Path(a.path).iterdir())], a.square)
        np.savez("camera.npz", K=K, dist=d)
        print(f"{used} photos used, RMS {rms:.3f} px, wrote camera.npz")
    elif a.cmd == "measure":
        c = np.load("camera.npz")
        img = read(a.path)
        items, card = sizer.analyse(img, c["K"], c["dist"])
        for i in items:
            print(f"{i['mm']:.1f} mm, grade {i['grade']}, {i['ripeness']}" if i["ok"] else "not measured: fruit touching or overlapping, move them apart")
        cv2.imwrite("measured.jpg", draw(img, items, card))
    else:
        evaluate() if a.cmd == "eval" else demo()
