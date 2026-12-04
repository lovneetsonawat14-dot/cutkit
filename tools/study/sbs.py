import sys, os, json, subprocess, numpy as np, cv2
sys.path.insert(0, 'CUTKIT')
from cutkit.transitions import zoom_through
from cutkit import study
REF = 'REFS/src/r03.mp4'; W, H, fps, _ = study.probe(REF)
D = json.load(open('REFS/recreate/r03/zoom_test.json')); p = D['fit']; pulse = tuple(D['pulse'])
P = np.load('REFS/out/r03/zoom_profile.npz'); cuts = P['cuts']; dirs = P['dirs']
def grab(f):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{f / fps:.5f}', '-i', REF, '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(H, W, 3).copy()
pick = [r['cut_t'] for r in D['results'] if r['cut_t'] in (22.35, 26.75, 9.5)]
sw, sh = 288, 312
strips = []; vid_frames = []
for t in pick:
    f = int(round(t * fps)); d = int(dirs[np.argmin(np.abs(cuts - f))])
    A, B = grab(f - 13), grab(f + 3)
    ours = zoom_through([A] * 12, [B] * 12, direction=d, pulse=pulse, drift=p['drift'], out_peak=p['out_peak'], out_g=p['out_g'], in_peak=p['in_peak'], in_d=p['in_d'])
    refs = [grab(f - 12 + i) for i in range(24)]
    row_r = [cv2.resize(refs[12 + o], (sw, sh)) for o in (-3, -2, -1, 0, 1, 2, 4)]
    row_o = [cv2.resize(ours[12 + o], (sw, sh)) for o in (-3, -2, -1, 0, 1, 2, 4)]
    def lab(im, s):
        im = im.copy(); cv2.putText(im, s, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA); return im
    strips.append(np.vstack([np.hstack([lab(x, f'REF {o:+d}') for x, o in zip(row_r, (-3, -2, -1, 0, 1, 2, 4))]),
                             np.hstack([lab(x, f'OURS {o:+d}') for x, o in zip(row_o, (-3, -2, -1, 0, 1, 2, 4))]),
                             np.full((14, sw * 7, 3), 255, np.uint8)]))
    for rep, slow in ((1, 1), (1, 4)):
        for i in range(24):
            fr = np.hstack([lab(cv2.resize(refs[i], (W // 2 * 2 // 2 * 2 // 2, H // 2)), 'reference'), lab(cv2.resize(ours[i], (W // 2 * 2 // 2 * 2 // 2, H // 2)), 'cutkit')])
            for _ in range(slow): vid_frames.append(fr)
    vid_frames += [np.zeros_like(vid_frames[-1])] * 20
cv2.imwrite('REFS/report/zoom_sbs_strip.jpg', np.vstack(strips), [cv2.IMWRITE_JPEG_QUALITY, 88])
h, w = vid_frames[0].shape[:2]
enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-r', '60', '-i', '-', '-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', 'REFS/report/zoom_sbs.mp4'], stdin=subprocess.PIPE)
for fr in vid_frames: enc.stdin.write(np.ascontiguousarray(fr).tobytes())
enc.stdin.close(); enc.wait(); print('ok', len(vid_frames))
