import numpy as np
import pytest

from podgoai.analyze.sustain_transfer import sustain_transfer


@pytest.mark.parametrize("slope,expected", [(1.0, 0.0), (.8, 20.0), (1.2, -20.0)])
def test_sustain_percentage_uses_gap_change_and_ignores_uniform_gain(slope, expected):
    levels = np.repeat([-40., -35., -30.], 10)
    off = np.repeat(10 ** (levels / 20), 480)
    on = np.repeat(10 ** ((levels * slope + 4) / 20), 480)
    result = sustain_transfer(off, off, on, 48000)
    assert result["valid"]
    for row in result["comparisons"].values():
        assert row["reduction_pct"] == pytest.approx(expected)
