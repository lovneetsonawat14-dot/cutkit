"""lanes.yaml loader + the one rule: a job states its lane, and anything it takes from another lane is listed with a reason."""
import os, yaml
LANES = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lanes.yaml')))


def check(lane, borrow=()):
    assert lane in LANES, f'unknown lane {lane!r}; pick one of {list(LANES)}'
    for b in borrow:
        assert len(b) == 3 and b[2].strip(), f'borrow {b!r} needs (technique, from_lane, why)'
        assert b[1] in LANES and b[1] != lane, f'borrow {b!r}: from_lane must be another lane'
    return LANES[lane]
