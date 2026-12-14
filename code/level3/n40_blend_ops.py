"""Feed-local calibration for N34/S17 score families."""

import numpy as np


TEMPERATURES = (.65, 1., 1.3, 1.6)


def probabilities(feed_z, offsets, *, temperature=.65, operator='softmax'):
    """Map a flat, feed-ordered score vector to probability mass within each feed."""
    scores = np.asarray(feed_z, dtype=np.float64)
    offsets = np.asarray(offsets)
    if (scores.ndim != 1 or offsets.ndim != 1 or offsets.dtype.kind not in 'iu' or len(offsets) < 2
            or offsets[0] != 0 or offsets[-1] != len(scores) or np.any(offsets[1:] <= offsets[:-1])
            or not np.isfinite(scores).all()):
        raise ValueError('expected finite flat scores and strictly increasing feed offsets')
    starts, lengths = offsets[:-1], np.diff(offsets)
    if operator == 'softmax' and temperature in TEMPERATURES:
        peak = np.maximum.reduceat(scores, starts)
        weights = np.exp((scores - np.repeat(peak, lengths)) / temperature)
    elif operator == 'softplus':
        weights = np.logaddexp(0., scores)
    else:
        raise ValueError('unsupported calibrated blend operator or temperature')
    mass = np.add.reduceat(weights, starts)
    if np.any(mass <= 0) or not np.isfinite(mass).all():
        raise ValueError('feed transform produced invalid probability mass')
    return weights / np.repeat(mass, lengths)
