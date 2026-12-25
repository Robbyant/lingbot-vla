import numpy as np

from lingbotvla.utils.normalize import RunningStats


def test_quantiles_retain_minima_when_one_feature_expands():
    # Only the first feature grows. Both have many samples at the old minimum.
    first = np.array([[0.0, 0.0]] * 99 + [[1.0, 1.0]])
    last = np.array([[2.0, 1.0]])
    stats = RunningStats()
    stats.update(first)
    stats.update(last)

    combined = RunningStats()
    combined.update(np.concatenate([first, last]))
    actual = stats.get_statistics()
    expected = combined.get_statistics()
    np.testing.assert_allclose(actual.q01, expected.q01, atol=1e-3)
    np.testing.assert_allclose(actual.q99, expected.q99, atol=1e-3)
