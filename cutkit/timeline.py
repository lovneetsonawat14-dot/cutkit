"""Timeline: the EDL as data, retime maps (speed ramps), global anchors, beat grid.

A segment is a dict:
  id, src (key into Timeline.sources, or 'black'), a, b (source in/out, s), dur (only for 'black')
  speed   : const, or [(src_t, speed), ...]  PCHIP-smoothed; output length = integral of 1/speed
  cx      : crop centre as a fraction of source width; const or [(src_t, frac), ...] (a pan only where action moves)
  y0, h   : vertical crop window in source pixels (e.g. y0=92 drops a HUD); default full height
  push    : (z0, z1) slow zoom across the segment
  shake   : [(src_t, amp_px, tau_s), ...] decaying 9.5/7.3 Hz shake + 3.5% zoom bump (impacts only)
  in_, out: transition names (see transitions.py)
  look    : grade look ('warm', 'cold', 'neutral'...) or act=1/2 (1 -> warm, 2 -> cold); sat: saturation
  band    : letterbox mode, e.g. dict(crop=(x0, y0, x1, y1), height=540, settle=0.03) for title cards
"""
import numpy as np
from scipy.interpolate import PchipInterpolator


class Timeline:
    def __init__(self, segs, fps=30, sources=None, src_fps=None, out_size=(1080, 1920)):
        self.segs = segs
        self.fps = fps
        self.sources = sources or {}        # key -> path
        self.src_fps = src_fps or {}        # key -> fps (probed if missing)
        self.W, self.H = out_size
        self.total = self._build()
        self.seg = {s['id']: s for s in segs}

    def __getitem__(self, k):
        return self.seg[k]

    def retime(self, seg):
        """array of source times, one per output frame"""
        if seg['src'] == 'black':
            return np.zeros(int(round(seg['dur'] * self.fps)))
        a, b = seg['a'], seg['b']
        sp = seg.get('speed', 1.0)
        grid = np.linspace(a, b, 4000)
        if isinstance(sp, (int, float)):
            v = np.full_like(grid, float(sp))
        else:
            v = PchipInterpolator([k[0] for k in sp], [k[1] for k in sp])(grid)
        dt = np.diff(grid) / v[:-1]
        tout = np.concatenate([[0], np.cumsum(dt)])
        n = int(round(tout[-1] * self.fps))
        to = np.arange(n) / self.fps
        return np.interp(to, tout, grid)

    def _build(self):
        t = 0.0
        for s in self.segs:
            s['ts'] = self.retime(s)
            s['n'] = len(s['ts'])
            s['t0'] = t
            s['f0'] = int(round(t * self.fps))
            t = (s['f0'] + s['n']) / self.fps
            s['t1'] = t
        return t

    def out_t(self, seg_id, src_t):
        """global output time where segment seg_id shows source time src_t (anchor sound to picture with this)"""
        s = self.seg[seg_id]
        i = np.searchsorted(s['ts'], src_t)
        return s['t0'] + i / self.fps

    def boundaries(self):
        """output times of every cut, with the transition names on each side (for QC strips)"""
        return [(s['t0'], p.get('out'), s.get('in_'), p['id'], s['id']) for p, s in zip(self.segs, self.segs[1:])]

    def table(self):
        for s in self.segs:
            print(f"{s['id']:4s} {s['t0']:6.2f}-{s['t1']:6.2f} ({s['t1'] - s['t0']:.2f}s) n={s['n']} "
                  f"in={s.get('in_')} out={s.get('out')}")
        print('TOTAL', round(self.total, 3))


class BeatGrid:
    """Lock an edit to a track: pick the drop (track seconds) and the beat it should land on in the edit.
    offset = track time playing at edit t=0.  bt(n) = edit time of beat n."""
    def __init__(self, bpm, track_drop, drop_beat):
        self.B = 60.0 / bpm
        self.track_drop = track_drop
        self.drop_beat = drop_beat
        self.offset = track_drop - drop_beat * self.B

    def bt(self, n):
        return n * self.B

    def track_t(self, edit_t):
        return self.offset + edit_t
