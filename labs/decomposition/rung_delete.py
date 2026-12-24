"""Physical identical-ID deletion needs no activation capture."""

import numpy as np
from tree_roots import array, matrix


def delete(sw, mask):
    counts = (~mask).sum(1)
    d = np.empty((int(counts.sum()), 2048), "f")
    skip = 0
    for start in range(0, len(mask), 8):
        old = array(matrix(sw.down_proj, start, start + 8)).transpose(0, 2, 1)
        part = old[~mask[start : start + 8]]
        d[skip : skip + len(part)] = part
        skip += len(part)
    assert skip == len(d)
    return d, np.zeros((len(mask), 2048), "f"), {}
