"""Are two ConceptGraphs maps the same objects? (run_lowmem.py against the pipeline as it is.)

Compares, object by object and in order, everything but the stored masks and the random display
colour: points, colours, boxes, CLIP and text features, detection counts and their per-detection
records.

    python check_lowmem.py <map A .pkl.gz> <map B .pkl.gz>
"""
import gzip
import pickle
import sys

import numpy as np

SKIP = {"mask", "inst_color"}


def load(path):
    with gzip.open(path, "rb") as fh:
        return pickle.load(fh)["objects"]


def same(a, b):
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b))
    return a == b


def main() -> int:
    a, b = load(sys.argv[1]), load(sys.argv[2])
    if len(a) != len(b):
        print(f"different object counts: {len(a)} vs {len(b)}")
        return 1
    diff = []
    for i, (x, y) in enumerate(zip(a, b)):
        keys = (set(x) | set(y)) - SKIP
        bad = sorted(k for k in keys if not same(x.get(k), y.get(k)))
        if bad:
            diff.append((i, bad))
    print(f"{len(a)} objects; {len(diff)} differ" + (f", e.g. {diff[:3]}" if diff else ": identical but for masks"))
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main())
