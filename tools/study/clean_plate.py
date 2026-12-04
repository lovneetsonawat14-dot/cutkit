"""clean plate by temporal fill (what AE Content-Aware Fill does): masked pixels in frame k are taken from the nearest
frame j whose same scene point is unmasked, after aligning j->k with a RANSAC homography on features outside the masks."""
import json, subprocess, numpy as np, cv2
D = json.load(open('/home/claude/refs/out/r09/typo_full.json')); W0, H0, fps = D['W'], D['H'], D['fps']
a, b = 4.6, 10.4; f0, f1 = int(round(a * fps)), int(round(b * fps)); W, H = 960, 540; sc = W / W0
boxes = {}
for r in D['rows']:
    if f0 - 3 <= r['f'] <= f1 + 3 and r['y1'] - r['y0'] > 0.05 * H0: boxes.setdefault(r['f'], []).append([int(v * sc) for v in (r['x0'], r['y0'], r['x1'], r['y1'])])
raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{a}', '-i', '/home/claude/refs/src/r09.mp4', '-frames:v', str(f1 - f0), '-vf', f'scale={W}:{H}',
                      '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], capture_output=True).stdout
F = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3); N = len(F)
M = np.zeros((N, H, W), np.uint8)
for k in range(N):
    for g in range(f0 + k - 3, f0 + k + 4):
        for x0, y0, x1, y1 in boxes.get(g, []): cv2.rectangle(M[k], (x0 - 12, y0 - 8), (x1 + 12, y1 + 12), 255, -1)
orb = cv2.ORB_create(1500); KP = []
for k in range(N):
    kp, de = orb.detectAndCompute(cv2.cvtColor(F[k], cv2.COLOR_BGR2GRAY), 255 - M[k]); KP.append((kp, de))
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
def hom(j, k):
    (kj, dj), (kk, dk) = KP[j], KP[k]
    if dj is None or dk is None: return None
    m = bf.match(dj, dk)
    if len(m) < 30: return None
    p = np.float32([kj[x.queryIdx].pt for x in m]); q = np.float32([kk[x.trainIdx].pt for x in m])
    Hm, inl = cv2.findHomography(p, q, cv2.RANSAC, 2.5)
    return Hm if Hm is not None and inl.sum() > 25 else None
out = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(fps), '-i', '-', '-c:v', 'libx264',
                       '-crf', '12', '-pix_fmt', 'yuv420p', '/tmp/r09k/plate.mp4'], stdin=subprocess.PIPE)
left = []
for k in range(N):
    img = F[k].copy(); need = M[k] > 0
    for d in sorted(range(-45, 46), key=abs):
        j = k + d
        if d == 0 or not 0 <= j < N or not need.any(): continue
        Hm = hom(j, k)
        if Hm is None: continue
        wj = cv2.warpPerspective(F[j], Hm, (W, H)); wm = cv2.warpPerspective(M[j], Hm, (W, H), borderValue=255)
        valid = cv2.warpPerspective(np.full((H, W), 255, np.uint8), Hm, (W, H)) > 0
        take = need & (wm == 0) & valid
        img[take] = wj[take]; need &= ~take
    if need.any(): img = cv2.inpaint(img, need.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
    left.append(int(need.sum())); out.stdin.write(img.tobytes())
out.stdin.close(); out.wait(); np.save('/tmp/r09k/masks.npy', M[:, ::4, ::4] > 0)
print('frames', N, 'pixels left to spatial inpaint (max per frame)', max(left))
