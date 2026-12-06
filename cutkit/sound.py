"""Sound engine: four buses (music, vo, sfx, amb) at 48 kHz, an SFX helper that lines up a sound's peak with
the picture event, tonal synths (sub glides, braam, sand, ring), music beds with automation, VO with ducking.

Rules of thumb that came out of Dune v2 (see COOKBOOK.md):
- Sound never cuts on the same frame as picture: carry tails over cuts (L-cut), pre-lap risers/reverse cymbals into them.
- One continuous score with automation (muffle, duck, vacuum, jump to the next hit) beats a new bed per shot.
- Every big moment gets weight: a sub glide/drop + a body layer (boom/drum) + a character layer (roar/crack).
- A 0.3-0.5 s vacuum (music out, one tiny sound left) before the payoff makes the payoff land twice as hard.
- Glue: a quiet ambience bed under everything (-30 dB), so silence never sounds like a dropout.
"""
import os
import numpy as np, soundfile as sf
from scipy.signal import butter, sosfiltfilt
from pedalboard import Pedalboard, PitchShift, Reverb, LowpassFilter, HighpassFilter, Compressor

HERE = os.path.dirname(os.path.abspath(__file__))
SFX_DIR = os.path.join(HERE, 'assets', 'sfx')


def db(x): return 10 ** (x / 20)


class Mixer:
    def __init__(self, total, sr=48000, sfx_dir=SFX_DIR, seed=11, pad=0.05):
        self.SR = sr
        self.N = int(round((total + pad) * sr))
        self.total = total
        self.rng = np.random.default_rng(seed)
        self.bus = {k: np.zeros((self.N, 2), np.float32) for k in ['music', 'vo', 'sfx', 'amb']}
        self.sfx_dir = sfx_dir
        self.tt = np.arange(self.N) / sr
        self.subs = []
        self._cache = {}

    # ---------- basics ----------
    def T(self, i): return int(round(i * self.SR))

    def load(self, path):
        if path not in self._cache:
            x, sr = sf.read(path, dtype='float32', always_2d=True)
            assert sr == self.SR, path
            if x.shape[1] == 1: x = np.repeat(x, 2, 1)
            self._cache[path] = x
        return self._cache[path]

    def lp(self, x, fc, order=4): return sosfiltfilt(butter(order, fc, fs=self.SR, output='sos'), x, axis=0).astype(np.float32)
    def hp(self, x, fc, order=2): return sosfiltfilt(butter(order, fc, fs=self.SR, btype='high', output='sos'), x, axis=0).astype(np.float32)

    def norm(self, x, target=-20.0):
        """RMS of the active part (above -50 dBFS) -> target dBFS, so cue gains are comparable"""
        a = np.abs(x).mean(1); act = x[a > 10 ** (-50 / 20)]
        r = np.sqrt(np.mean(act ** 2)) if len(act) else 1e-6
        return x * db(target) / max(r, 1e-6)

    def fx(self, x, *plugins): return Pedalboard(list(plugins))(x.T.copy(), self.SR).T.astype(np.float32)

    def fade(self, x, fi=0.01, fo=0.05):
        n = len(x); e = np.ones(n, np.float32)
        a = min(n, max(1, self.T(fi))); b = min(n, max(1, self.T(fo)))
        e[:a] = np.linspace(0, 1, a); e[-b:] *= np.linspace(1, 0, b)
        return x * e[:, None]

    def put(self, bus, x, t, gain=0.0):
        i0 = self.T(t)
        if i0 < 0: x = x[-i0:]; i0 = 0
        i1 = min(self.N, i0 + len(x))
        if i1 > i0: self.bus[bus][i0:i1] += x[:i1 - i0] * db(gain)

    def ramp(self, a, b, c, d):
        """envelope: 0 before a, up to 1 at b, 1 until c, down to 0 at d"""
        tt = self.tt
        return np.clip(np.minimum((tt - a) / max(b - a, 1e-3), (d - tt) / max(d - c, 1e-3)), 0, 1).astype(np.float32)

    # ---------- sfx ----------
    def sfx(self, name, t, gain, a=0.0, b=None, fi=0.003, fo=0.08, semis=0, lpf=None, hpf=None, verb=0.0, peak_at=None):
        """place sfx/<name>.wav. a/b trim the file. peak_at = time inside the file (s) that should land exactly on t."""
        T = self.T
        x = self.load(name if os.path.isabs(name) else os.path.join(self.sfx_dir, f'{name}.wav'))
        x = x[T(a):T(b) if b else len(x)]
        x = self.norm(x)
        if semis: x = self.fx(x, PitchShift(semitones=semis))
        if lpf: x = self.lp(x, lpf)
        if hpf: x = self.hp(x, hpf)
        if verb:
            x = np.concatenate([x, np.zeros((T(2.0), 2), np.float32)])
            x = self.fx(x, Reverb(room_size=0.9, wet_level=verb, dry_level=1.0, width=1.0))
        x = self.fade(x, fi, fo)
        if peak_at is not None: t = t - (peak_at - a)
        self.put('sfx', x, t, gain)

    # ---------- synths ----------
    def sine_glide(self, f0, f1, dur, tau, att=0.004):
        """sub hit / sub drop: sine gliding f0 -> f1 Hz with a little drive. 58->30 breach, 70->24 swallow."""
        SR = self.SR; n = self.T(dur); tt = np.arange(n) / SR
        f = f1 + (f0 - f1) * np.exp(-tt / (dur / 3))
        ph = 2 * np.pi * np.cumsum(f) / SR
        env = np.minimum(1, tt / att) * np.exp(-tt / tau)
        y = np.sin(ph) * env + 0.25 * np.tanh(3 * np.sin(ph)) * env
        return self.norm(np.stack([y, y], 1).astype(np.float32), -14)

    def sand(self, dur, dens=900):
        """sand trickle / debris: filtered hiss + random grains, slowly modulated"""
        n = self.T(dur); rng = self.rng
        hiss = self.hp(self.lp(rng.normal(0, 1, (n, 2)).astype(np.float32), 7000), 1800) * 0.25
        grains = np.zeros((n, 2), np.float32)
        idx = rng.integers(0, n, int(dens * dur))
        grains[idx, rng.integers(0, 2, len(idx))] = rng.uniform(0.2, 1, len(idx))
        grains = self.hp(self.lp(grains, 9000), 2500)
        mod = self.lp(rng.normal(0, 1, (n, 1)).astype(np.float32), 3); mod = 0.6 + 0.4 * mod / (np.abs(mod).max() + 1e-6)
        return self.norm((hiss + grains * 3) * mod, -20)

    def braam(self, dur=3.2):
        """trailer braam: detuned saws on D1/D2/A1/A2/D3, filter closing 2.2 kHz -> 380 Hz, drive, big reverb"""
        SR, rng = self.SR, self.rng
        n = self.T(dur); tt = np.arange(n) / SR
        out = np.zeros(n, np.float32)
        for f, g in [(36.71, 1.0), (73.42, .8), (110.0, .55), (146.83, .35), (55.0, .5)]:
            for det in (-0.006, 0.0, 0.007):
                ph = (tt * f * (1 + det) + rng.random()) % 1.0
                out += g * (2 * ph - 1)
        x = np.stack([out, np.roll(out, 37)], 1).astype(np.float32)
        bright = self.lp(x, 2200, 2); dark = self.lp(x, 380, 2)
        k = np.clip(tt / 0.9, 0, 1)[:, None]
        x = bright * (1 - k) * np.exp(-tt / 0.6)[:, None] + dark * k
        env = np.minimum(1, tt / 0.03) * np.exp(-tt / 1.4)
        x = np.tanh(2.2 * x * env[:, None] / (np.abs(x).max() + 1e-6))
        x = self.fx(np.concatenate([x, np.zeros((self.T(2.5), 2), np.float32)]), Reverb(room_size=0.95, wet_level=0.35, dry_level=0.9))
        return self.norm(x, -14)

    def tone(self, f, dur, att=0.05):
        """faint ring (e.g. 3150 Hz at -36 in a black hold: tinnitus after a hit)"""
        tt = np.arange(self.T(dur)) / self.SR
        y = np.sin(2 * np.pi * f * tt) * np.minimum(1, tt / att) * np.exp(-tt / (dur / 2.5))
        return self.norm(np.stack([y, y], 1).astype(np.float32), -20)

    def loop(self, name_or_x, dur):
        x = self.load(os.path.join(self.sfx_dir, f'{name_or_x}.wav')) if isinstance(name_or_x, str) else name_or_x
        return np.concatenate([x] * (int(np.ceil(self.T(dur) / len(x))) + 1))[:self.T(dur)]

    # ---------- music ----------
    def music(self, path, src_a, t0, t1, gain=0.0, fi=0.02, fo=0.03):
        """play path from src_a for (t1 - t0) s, placed at edit time t0. Jumping src_a to a hit = 'resume on the hit'."""
        x = self.load(path)[self.T(src_a):self.T(src_a) + self.T(t1 - t0)].copy()
        self.put('music', self.fade(x, fi, fo), t0, gain)

    def dropout(self, t, dur=0.25, depth_db=-30.0, fall=0.004, rise=0.003, bus='music'):
        """silence as punctuation: pull a bus (or a single stem bus) down depth_db for dur s from t, raised-cosine edges.
        r04 instrumental stem (refs/2026-12-05/r04_dropouts.json): 0.12-0.34 s, 12-36 dB deep (median 18), re-entry hard
        (median 8 ms) so the next hit lands on clean silence; fall either hard (1-4 ms) or a short tail (40-55 ms)."""
        tt = self.tt; g = np.ones(self.N, np.float32); lo = db(depth_db)
        def rc(u): return 0.5 - 0.5 * np.cos(np.pi * np.clip(u, 0, 1))
        a, b = t, t + dur
        m = (tt >= a - fall) & (tt <= b + rise)
        e = np.minimum(1 - rc((tt[m] - (a - fall)) / max(fall, 1e-4)), rc((tt[m] - b) / max(rise, 1e-4)))
        e = np.where((tt[m] >= a) & (tt[m] <= b), 0.0, e)
        g[m] = lo + (1 - lo) * e
        self.bus[bus] *= g[:, None]
        return self

    def muffle(self, env, fc=520, bus='music'):
        """blend toward a low-passed copy where env (0..1) is up: 'felt through the ground', slow-mo, underwater"""
        m = self.bus[bus]; e = env[:, None]
        self.bus[bus] = m * (1 - e) + self.lp(m, fc) * e

    def vo(self, path, a, b, t, text, tone, gain=2.0, duck=-6.0, sub_end_pad=0.25, duck_bus='music'):
        """isolated VO line: HPF 90 + 3:1 comp, music ducked under it; adds a subtitle [t0, t1, text, tone]"""
        x = self.load(path)[self.T(a):self.T(b)].copy()
        x = self.fx(x, HighpassFilter(90), Compressor(threshold_db=-24, ratio=3, attack_ms=5, release_ms=120))
        self.put('vo', self.fade(x, 0.04, 0.08), t, gain)
        d = self.ramp(t - 0.2, t + 0.05, t + (b - a) - 0.05, t + (b - a) + 0.3)
        self.bus[duck_bus] *= (1 - (1 - db(duck)) * d)[:, None]
        self.subs.append([round(t + 0.02, 3), round(t + (b - a) + sub_end_pad, 3), text, tone])

    # ---------- mix ----------
    def mixdown(self, gains=None, comp=(-10, 2.0, 10, 150)):
        g = {**dict(music=-1, vo=1, sfx=-3, amb=0), **(gains or {})}
        mix = self.bus['music'] * db(g['music']) + self.bus['vo'] * db(g['vo']) + self.bus['sfx'] * db(g['sfx'])
        mix = mix + (self.bus['amb'] if g['amb'] == 0 else self.bus['amb'] * db(g['amb']))
        if comp: mix = self.fx(mix, Compressor(threshold_db=comp[0], ratio=comp[1], attack_ms=comp[2], release_ms=comp[3]))
        return mix

    def write(self, mix, path):
        sf.write(path, mix.astype(np.float32), self.SR, subtype='FLOAT')
        print('mix written', mix.shape[0] / self.SR, 'peak', float(np.abs(mix).max()))
