"""Tests for signal.py (bandpass filter, window parsing, overlap-add)."""

import importlib

import numpy as np
import pytest
from conftest import PACKAGES, make_sine


@pytest.fixture(params=PACKAGES)
def sig(request):
    return importlib.import_module(f"{request.param}.signal")


def _rms(x):
    return float(np.sqrt(np.mean(x**2)))


class TestBandpass:
    def test_keeps_in_band_sine(self, sig, fs):
        x = make_sine(120, fs, duration=8)
        y = sig.bandpass(x, fs, 110, 130)
        # Ignore the edges, where the filter rings.
        core = slice(fs, -fs)
        assert _rms(y[core]) == pytest.approx(_rms(x[core]), rel=0.05)

    @pytest.mark.parametrize("freq", [10, 60, 300, 500])
    def test_rejects_out_of_band_sine(self, sig, fs, freq):
        x = make_sine(freq, fs, duration=8)
        y = sig.bandpass(x, fs, 110, 130)
        core = slice(fs, -fs)
        assert _rms(y[core]) < 0.01 * _rms(x[core])

    def test_preserves_shape_and_filters_along_axis(self, sig, fs):
        x = np.stack([make_sine(120, fs, 4), make_sine(10, fs, 4)])
        y = sig.bandpass(x, fs, 110, 130, axis=-1)
        assert y.shape == x.shape
        core = slice(fs, -fs)
        assert _rms(y[0, core]) > 0.5
        assert _rms(y[1, core]) < 0.01

    def test_default_order_matches_order_8(self, sig, fs, rng):
        x = rng.standard_normal(4 * fs)
        np.testing.assert_allclose(
            sig.bandpass(x, fs, 110, 130),
            sig.bandpass(x, fs, 110, 130, order=8),
        )


class TestParseWindow:
    def test_known_window(self, sig):
        w = sig._parse_window(256, 128, "hann")
        assert w.shape == (256,)
        assert w.max() == pytest.approx(1.0)

    def test_unknown_window_warns_and_falls_back_to_hann(self, sig):
        with pytest.warns(UserWarning, match="not recognized"):
            w = sig._parse_window(256, 128, "not-a-window")
        np.testing.assert_allclose(w, sig._parse_window(256, 128, "hann"))


class TestOverlapAdd:
    @pytest.mark.parametrize(
        "N,nperseg,noverlap", [(1, 64, 32), (5, 64, 32), (7, 100, 25)]
    )
    def test_output_length(self, sig, N, nperseg, noverlap):
        data = np.ones((N, nperseg))
        out = sig.overlap_add(data, noverlap, "hann")
        stride = nperseg - noverlap
        assert out.shape == ((N - 1) * stride + nperseg,)

    def test_hann_half_overlap_reconstructs_constant(self, sig):
        # A periodic Hann window at 50% overlap sums to 1 (COLA), so
        # constant segments should give a flat middle section.
        N, nperseg = 10, 128
        noverlap = nperseg // 2
        out = sig.overlap_add(np.ones((N, nperseg)), noverlap, "hann")
        middle = out[nperseg:-nperseg]
        np.testing.assert_allclose(middle, 1.0, atol=1e-12)

    def test_accepts_array_window(self, sig):
        data = np.arange(12, dtype=float).reshape(3, 4)
        out = sig.overlap_add(data, 2, np.ones(4))
        # stride 2: samples where two segments overlap are summed.
        expected = np.array([0, 1, 2 + 4, 3 + 5, 6 + 8, 7 + 9, 10, 11], dtype=float)
        np.testing.assert_allclose(out, expected)
