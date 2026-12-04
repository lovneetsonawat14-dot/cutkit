#!/usr/bin/env python3
"""Global scene-motion tracker for world-locking caption layers.
Chains LK feature motion (similarity transform, RANSAC) between consecutive frames of the 9:16 base.
Segment cuts get an identity step so layers that span a cut keep their screen position.
Output: track.json {"A": [[a,b,c,d,tx,ty] per frame]} cumulative, mapping frame-0 coords -> frame-t coords.
usage: track_motion.py base.mp4 base_meta.json track.json
"""
import json, sys
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d

video, meta_p, out_p = sys.argv[1:4]
meta = json.load(open(meta_p))
cuts = {s["out_in"] for s in meta["segments"]}
cap = cv2.VideoCapture(video)
SC = 0.25
prev = None
M_list = []
n = 0
while True:
    ok, f = cap.read()
    if not ok:
        break
    g = cv2.cvtColor(cv2.resize(f, None, fx=SC, fy=SC, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    if prev is None or n in cuts:
        M = np.array([1, 0, 0, 0, 1, 0], dtype=float)  # identity
    else:
        pts = cv2.goodFeaturesToTrack(prev, maxCorners=400, qualityLevel=0.01, minDistance=8)
        M = np.array([1, 0, 0, 0, 1, 0], dtype=float)
        if pts is not None and len(pts) >= 12:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, pts, None, winSize=(21, 21), maxLevel=3)
            good = st.ravel() == 1
            if good.sum() >= 12:
                A, inl = cv2.estimateAffinePartial2D(pts[good], nxt[good], method=cv2.RANSAC, ransacReprojThreshold=1.5)
                if A is not None and inl is not None and inl.sum() / good.sum() > 0.35:
                    A = A.astype(float)
                    A[:, 2] /= SC  # translation back to full-res px
                    if abs(A[0, 2]) < 90 and abs(A[1, 2]) < 90:
                        M = A.flatten()
    M_list.append(M)
    prev = g
    n += 1
cap.release()

# cumulative per segment-aware chain (identity at cuts => continuity), then smooth the *steps*
steps = np.array(M_list)  # n x 6
# decompose steps into tx,ty,log-scale,rot for smoothing
tx = steps[:, 2].copy(); ty = steps[:, 5].copy()
sc = np.sqrt(steps[:, 0] ** 2 + steps[:, 3] ** 2 + 1e-12)
sc = np.where(np.isfinite(sc), sc, 1.0)
rot = np.arctan2(steps[:, 3], steps[:, 0])
ls = np.log(sc)
tx, ty, rot, ls = [gaussian_filter1d(a, 1.2) for a in (tx, ty, rot, ls)]

A = np.eye(3)
cum = []
for i in range(n):
    s = np.exp(ls[i]); c, sn = np.cos(rot[i]), np.sin(rot[i])
    # similarity about frame centre: rotate/scale around (540, 960)
    cx, cy = 540.0, 960.0
    R = np.array([[s * c, -s * sn, 0], [s * sn, s * c, 0], [0, 0, 1.0]])
    T1 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.0]])
    T2 = np.array([[1, 0, cx + tx[i]], [0, 1, cy + ty[i]], [0, 0, 1.0]])
    step = T2 @ R @ T1
    A = step @ A
    cum.append([A[0, 0], A[1, 0], A[0, 1], A[1, 1], A[0, 2], A[1, 2]])
json.dump({"n": n, "A": [[round(float(v), 6) for v in r] for r in cum]}, open(out_p, "w"))
a = np.array(cum)
print("frames", n, "max |t|", round(float(np.abs(a[:, 4:]).max()), 1))
