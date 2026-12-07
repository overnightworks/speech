"""A sample count turns into whole milliseconds, the rest cut off."""

import pytest

from speech_service.pcm import whole_milliseconds


@pytest.mark.parametrize(
    ("samples", "rate", "expected"),
    [
        pytest.param(0, 16_000, 0, id="no-samples"),
        pytest.param(15, 16_000, 0, id="under-one-millisecond-is-cut-to-zero"),
        pytest.param(16, 16_000, 1, id="one-millisecond"),
        pytest.param(31, 16_000, 1, id="a-fraction-is-cut-not-rounded"),
        pytest.param(24_000, 24_000, 1000, id="a-second-at-another-rate"),
        pytest.param(7, 24_000, 0, id="a-sample-at-another-rate"),
    ],
)
def test_samples_become_whole_milliseconds_cut_off(
    samples: int, rate: int, expected: int
) -> None:
    assert whole_milliseconds(samples, rate) == expected
