from sklearn.utils.testing import assert_array_equal, ignore_warnings

from sklearn.utils.stats import rankdata


_cases = (
    # values, method, expected
    ([100], 'max', [1.0]),
    ([100, 100, 100], 'max', [3.0, 3.0, 3.0]),
    ([100, 300, 200], 'max', [1.0, 3.0, 2.0]),
    ([100, 200, 300, 200], 'max', [1.0, 3.0, 4.0, 3.0]),
    ([100, 200, 300, 200, 100], 'max', [2.0, 4.0, 5.0, 4.0, 2.0]),
)


@ignore_warnings  # Test deprecated backport to be removed in 0.21
def test_cases():

    def check_case(values, method, expected):
        r = rankdata(values, method=method)
        assert_array_equal(r, expected)

    for values, method, expected in _cases:
        yield check_case, values, method, expected


def test_weighted_percentile_zero_weights_and_endpoints():
    from sklearn.utils.stats import _weighted_percentile

    values = [10, 1, 4, -10]
    weights = [0, 1, 1, 0]
    assert _weighted_percentile(values, weights, 0) == 1
    assert _weighted_percentile(values, weights, 50) == 1
    assert _weighted_percentile(values, weights, 100) == 4
    assert _weighted_percentile(values, [0] * 4) == -10


def test_weighted_percentile_large_weights():
    from sklearn.utils.stats import _weighted_percentile

    assert _weighted_percentile([1, 2, 3], [1e308] * 3, 50) == 2
    assert _weighted_percentile([1, 2], [7, 93], 7) == 1
    assert _weighted_percentile([1, 2], [1e20, 1], 100) == 2


def test_weighted_percentile_invalid_inputs():
    from sklearn.utils.stats import _weighted_percentile
    from sklearn.utils.testing import assert_raises

    for weights in ([1], [1, -1], [1, float('nan')], [1, float('inf')]):
        assert_raises(ValueError, _weighted_percentile, [1, 2], weights)
    assert_raises(ValueError, _weighted_percentile, [], [])
    assert_raises(ValueError, _weighted_percentile, [1], [1], 110)
