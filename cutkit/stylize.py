"""Frame stylizers seen in the references (verified on frames, refs/2026-12-05/CAPTIONS.md 'outside notes').
All take/return HxWx3 uint8 (BGR or RGB, colour args in the same order as the frame).

duotone_silhouette  r14 0.6-1.6 s, 3.2-3.4 s: solid red field, subject in black, cut in between graded shots
invert              r08 8.3, 8.5, 9.3, 11.0, 11.4 s: single negative frames on the beat
thermal             r08 12.6-14.1 s: false-colour heat map
halftone            r06 54.2 / 56.6 s: dot screen at the climax (with scanlines)
scanlines           r06 52-58 s
grey_snap           r01: grey holds start on bar lines (5.22, 7.83, 13.05, 18.27 s = 2.61 s bars at 92 BPM), each 2 beats long
"""
import numpy as np, cv2


def duotone_silhouette(img, field=(0, 0, 230), ink=(0, 0, 0), thresh=None, soft=12, mask=None):
    """mask (subject matte 0..1, cutkit.matte) gives r14's look on any shot: subject black, world red.
    Without a mask it keys on luminance (works when the subject is backlit against a bright sky, like r14)."""
    if mask is not None:
        a = (1 - mask)[..., None].astype(np.float32)
        return (np.array(ink, np.float32) * (1 - a) + np.array(field, np.float32) * a).astype(np.uint8)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    th = np.percentile(g, 45) if thresh is None else thresh
    a = np.clip((g - th) / soft + 0.5, 0, 1)[..., None]          # bright -> field, dark -> ink
    return (np.array(ink, np.float32) * (1 - a) + np.array(field, np.float32) * a).astype(np.uint8)


def invert(img): return 255 - img


def thermal(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(cv2.equalizeHist(g), cv2.COLORMAP_INFERNO)


def halftone(img, cell=9, ink=(30, 20, 20), paper=(250, 245, 235)):
    h, w = img.shape[:2]; g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    small = cv2.resize(g, (w // cell + 1, h // cell + 1), interpolation=cv2.INTER_AREA)
    out = np.full((h, w, 3), paper, np.uint8)
    yy, xx = np.mgrid[0:cell, 0:cell] - (cell - 1) / 2; d = np.hypot(yy, xx)
    for j in range(small.shape[0]):
        for i in range(small.shape[1]):
            r = (1 - small[j, i]) * cell * 0.62
            m = d <= r; y0, x0 = j * cell, i * cell
            blk = out[y0:y0 + cell, x0:x0 + cell]; mm = m[:blk.shape[0], :blk.shape[1]]
            blk[mm] = ink
    return out


def scanlines(img, period=4, depth=0.22):
    m = np.ones(img.shape[0], np.float32); m[::period] -= depth; m[1::period] -= depth / 2
    return np.clip(img.astype(np.float32) * m[:, None, None], 0, 255).astype(np.uint8)


def grey_snap(img, contrast=1.25):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = np.clip((g - 128) * contrast + 128, 0, 255).astype(np.uint8)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
