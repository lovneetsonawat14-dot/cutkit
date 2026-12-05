"""Lanes: footage-derived defaults (cutkit/lanes/<lane>.yaml: 'measured' from member clips, 'authored' craft notes).
A job declares LANE and OVERRIDES = [dict(rule=..., value=..., why='one line')]. An override with a reason is art;
a lane rule broken without one is a mistake - cutkit.gate intent reports the difference."""
import os, glob, yaml
import numpy as np
DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lanes')
LANES = {os.path.splitext(os.path.basename(p))[0]: yaml.safe_load(open(p)) for p in sorted(glob.glob(os.path.join(DIR, '*.yaml')))}
RULES = ('ink', 'font', 'contrast', 'foreign_text', 'technique', 'pacing', 'grade')


def check(lane, overrides=()):
    assert lane in LANES, f'unknown lane {lane!r}; pick one of {list(LANES)}'
    for o in overrides:
        assert o.get('rule') in RULES, f'override {o} needs rule in {RULES}'
        assert str(o.get('why', '')).strip(), f'override {o} needs a one-line why'
    return LANES[lane]


def inks(lane):
    """allowed type colours: authored inks + measured text palette of the lane's own footage"""
    L = LANES[lane]
    return [tuple(c) for c in L['authored']['type']['ink']] + [tuple(p['rgb']) for p in L['measured'].get('text_palette', [])]


def delta_e(a, b):
    import cv2
    lab = lambda c: cv2.cvtColor(np.uint8([[c[::-1]]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32) * [100 / 255, 1, 1] - [0, 128, 128]
    return float(np.linalg.norm(lab(a) - lab(b)))
