import numpy as np
from scipy.stats import rankdata as scipy_rankdata

from sklearn.utils.extmath import stable_cumsum
from sklearn.utils.deprecation import deprecated


# Remove in sklearn 0.21
@deprecated("sklearn.utils.stats.rankdata was deprecated in version 0.19 and "
            "will be removed in 0.21. Use scipy.stats.rankdata instead.")
def rankdata(*args, **kwargs):
    return scipy_rankdata(*args, **kwargs)


def _weighted_percentile(array, sample_weight, percentile=50):
    """Compute a lower weighted percentile of one-dimensional values.

    Observations with zero weight do not affect either endpoint. For an
    all-zero set of weights, preserve the historical minimum-value result.
    """
    array = np.asarray(array)
    sample_weight = np.asarray(sample_weight, dtype=np.float64)
    if array.ndim != 1 or array.shape != sample_weight.shape or not array.size:
        raise ValueError("Expected equally sized non-empty 1D arrays")
    if not 0 <= percentile <= 100:
        raise ValueError("percentile must be in [0, 100]")
    if not np.all(np.isfinite(sample_weight)) or np.any(sample_weight < 0):
        raise ValueError("sample_weight must be finite and non-negative")

    nonzero = np.flatnonzero(sample_weight)
    if not nonzero.size:
        return np.min(array)
    if percentile == 0:
        return np.min(array[nonzero])
    if percentile == 100:
        return np.max(array[nonzero])

    sorted_idx = nonzero[np.argsort(array[nonzero])]
    weights = sample_weight[sorted_idx]
    # Scale only when summation could overflow. Keep integer frequencies
    # exact for ordinary samples, including ties at the requested quantile.
    if weights.max() > np.finfo(np.float64).max / len(weights):
        weights = weights / weights.max()
    weight_cdf = stable_cumsum(weights)
    # Multiplying before division avoids rounding 7% of 100 just above
    # seven, which would select the eighth observation.
    if weight_cdf[-1] <= np.finfo(np.float64).max / 100:
        threshold = percentile * weight_cdf[-1] / 100.
    else:
        threshold = (percentile / 100.) * weight_cdf[-1]
    percentile_idx = np.searchsorted(weight_cdf, threshold)
    return array[sorted_idx[percentile_idx]]
