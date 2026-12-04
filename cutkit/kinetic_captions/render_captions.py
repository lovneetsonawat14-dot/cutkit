#!/usr/bin/env python3
"""Render the stacked 3D glow caption layer as transparent PNG frames (Chromium + GSAP), world-locked by track.json.
usage: render_captions.py captions.json track.json outdir [--frames 0-549 | 12,40,90] [--workers 2]
"""
import argparse, json, os, shutil, sys
import numpy as np
from multiprocessing import Process
from playwright.sync_api import sync_playwright

from pathlib import Path
HTML = Path(__file__).resolve().parent.joinpath("captions.html").as_uri()

ap = argparse.ArgumentParser()
ap.add_argument("caps"); ap.add_argument("track"); ap.add_argument("outdir")
ap.add_argument("--frames", default="all"); ap.add_argument("--workers", type=int, default=2)
a = ap.parse_args()
caps = json.load(open(a.caps))
trk = None if a.track == "none" else json.load(open(a.track))
FPS = caps["fps"]; N = caps["total"]
A = np.array(trk["A"]) if trk else None  # n x 6  [a,b,c,d,tx,ty]


def mat(i):
    r = A[min(i, len(A) - 1)]
    return np.array([[r[0], r[2], r[4]], [r[1], r[3], r[5]], [0, 0, 1.0]])


K = 0.6  # tracking strength: a damped world-lock keeps captions inside the platform safe zone while still riding the camera


def rel(i, f0):
    if A is None:
        return [1, 0, 0, 1, 0, 0]
    R = mat(i) @ np.linalg.inv(mat(f0))
    out = np.eye(3)
    out[0, 2] = float(np.clip(R[0, 2] * K, -90, 90)); out[1, 2] = float(np.clip(R[1, 2] * K, -90, 90))
    for (r_, c_) in ((0, 0), (1, 1)):
        out[r_, c_] = float(np.clip(1 + (R[r_, c_] - 1) * K, 0.93, 1.07))
    for (r_, c_) in ((0, 1), (1, 0)):
        out[r_, c_] = float(np.clip(R[r_, c_] * K, -0.1, 0.1))
    return [out[0, 0], out[1, 0], out[0, 1], out[1, 1], out[0, 2], out[1, 2]]


def active(t):
    return [g for g in caps["groups"] if g["t0"] - 0.002 <= t <= g["t1"] + 0.01]


def parse_frames(s):
    if s == "all":
        return list(range(N))
    out = []
    for part in s.split(","):
        if "-" in part:
            x, y = part.split("-"); out += list(range(int(x), int(y) + 1))
        else:
            out.append(int(part))
    return out


def worker(frames, wid):
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1080, "height": 1920}, device_scale_factor=1)
        pg.goto(HTML)
        pg.evaluate("Promise.all([document.fonts.load('182px Anton'),document.fonts.load('italic 700 88px PlayfairI')])")
        pg.evaluate("c => window.build(c)", caps)
        pg.evaluate("document.fonts.ready.then(()=>true)")
        pg.wait_for_timeout(400)
        blank = os.path.join(a.outdir, "_blank.png")
        if wid == 0 and not os.path.exists(blank):
            pg.evaluate("window.seek(-5, {})")
            pg.screenshot(path=blank, omit_background=True)
        for f in frames:
            t = f / FPS
            act = active(t)
            dst = os.path.join(a.outdir, f"{f:04d}.png")
            if not act:
                continue  # filled with blank later
            mats = {g["id"]: rel(f, int(round(g["t0"] * FPS))) for g in act}
            pg.evaluate("([t,m]) => window.seek(t,m)", [t, mats])
            pg.screenshot(path=dst, omit_background=True)
        b.close()


if __name__ == "__main__":
    os.makedirs(a.outdir, exist_ok=True)
    frames = parse_frames(a.frames)
    chunks = [frames[i::a.workers] for i in range(a.workers)]
    # worker 0 creates blank first
    procs = [Process(target=worker, args=(c, i)) for i, c in enumerate(chunks)]
    for p_ in procs: p_.start()
    for p_ in procs: p_.join()
    blank = os.path.join(a.outdir, "_blank.png")
    for f in frames:
        dst = os.path.join(a.outdir, f"{f:04d}.png")
        if not os.path.exists(dst):
            shutil.copy(blank, dst)
    print("rendered", len(frames), "frames ->", a.outdir)
