"""Tests for timeseries.py (dataset containers, windowing, IO)."""

import importlib

import numpy as np
import pytest
import torch
from conftest import PACKAGES, make_sine

FS = 256
CHANNELS = ["H1:AUX-A", "H1:AUX-B", "H1:GDS-CALIB_STRAIN", "H1:AUX-C"]
TARGET = "H1:GDS-CALIB_STRAIN"


@pytest.fixture(params=PACKAGES)
def ts(request):
    return importlib.import_module(f"{request.param}.timeseries")


def _fill(ds, n_samples=10 * FS, seed=0):
    """Put synthetic data on a dataset without touching files or the network."""
    rng = np.random.default_rng(seed)
    ds.data = rng.standard_normal((len(CHANNELS), n_samples)) * 3.0 + 5.0
    ds.channels = np.array(CHANNELS)
    ds.target_idx = CHANNELS.index(TARGET)
    ds.fs = FS
    ds.t0 = 1000.0
    return ds


class TestTimeSeriesDataset:
    def test_normalize_gives_zero_mean_unit_std(self, ts):
        ds = _fill(ts.TimeSeriesDataset())
        norm = ds.normalize()
        np.testing.assert_allclose(norm.data.mean(axis=-1), 0.0, atol=1e-10)
        np.testing.assert_allclose(norm.data.std(axis=-1), 1.0, rtol=1e-10)

    def test_normalize_with_given_stats(self, ts):
        ds = _fill(ts.TimeSeriesDataset())
        mean, std = ds.mean, ds.std
        other = _fill(ts.TimeSeriesDataset(), seed=1)
        np.testing.assert_allclose(
            other.normalize(mean, std).data, (other.data - mean) / std
        )

    def test_normalize_does_not_modify_original(self, ts):
        ds = _fill(ts.TimeSeriesDataset())
        before = ds.data.copy()
        ds.normalize()
        np.testing.assert_array_equal(ds.data, before)

    def test_normalize_raises_on_zero_std(self, ts):
        ds = _fill(ts.TimeSeriesDataset())
        ds.data[1] = 7.0
        with pytest.raises(ValueError, match="Bad std"):
            ds.normalize()

    def test_mean_std_shapes(self, ts):
        ds = _fill(ts.TimeSeriesDataset())
        assert ds.mean.shape == (len(CHANNELS), 1)
        assert ds.std.shape == (len(CHANNELS), 1)
        assert ds.n_channels == len(CHANNELS)

    def test_get_and_get_target(self, ts):
        ds = _fill(ts.TimeSeriesDataset())
        np.testing.assert_array_equal(ds.get_target(), ds.data[ds.target_idx])
        sub = ds.get(["H1:AUX-A", "H1:AUX-C"])
        np.testing.assert_array_equal(sub, ds.data[[0, 3]])

    def test_copy_is_deep(self, ts):
        ds = _fill(ts.TimeSeriesDataset())
        new = ds.copy()
        new.data[0, 0] = -999.0
        assert ds.data[0, 0] != -999.0

    @pytest.mark.parametrize("which", ["all", "target", "aux"])
    def test_bandpass_returns_copy(self, ts, which):
        ds = _fill(ts.TimeSeriesDataset())
        before = ds.data.copy()
        out = ds.bandpass(20, 40, channels=which)
        np.testing.assert_array_equal(ds.data, before)
        assert out.data.shape == before.shape

    def test_bandpass_target_only_leaves_aux_untouched(self, ts):
        ds = _fill(ts.TimeSeriesDataset())
        out = ds.bandpass(20, 40, channels="target")
        aux = [i for i in range(len(CHANNELS)) if i != ds.target_idx]
        np.testing.assert_array_equal(out.data[aux], ds.data[aux])
        assert not np.allclose(out.data[ds.target_idx], ds.data[ds.target_idx])

    def test_bandpass_channel_list(self, ts):
        ds = _fill(ts.TimeSeriesDataset())
        out = ds.bandpass(20, 40, channels=["H1:AUX-B"])
        np.testing.assert_array_equal(out.data[0], ds.data[0])
        assert not np.allclose(out.data[1], ds.data[1])

    def test_categorize_channels(self, ts):
        ds = ts.TimeSeriesDataset()
        real, fake = ds.categorize_channels(
            ["H1:AUX-A", "", "FAKE_SINE_FREQ_60HZ", "H1:AUX-B"]
        )
        assert real == ["H1:AUX-A", "H1:AUX-B"]
        assert fake == ["FAKE_SINE_FREQ_60HZ"]

    def test_add_fake_sinusoids_frequency(self, ts):
        ds = ts.TimeSeriesDataset()
        out = ds.add_fake_sinusoids({}, ["FAKE_SINE_FREQ_12POINT5HZ"], 0, 8, FS)
        x = np.asarray(out["FAKE_SINE_FREQ_12POINT5HZ"].value)
        assert x.shape == (8 * FS,)
        spectrum = np.abs(np.fft.rfft(x))
        freqs = np.fft.rfftfreq(x.size, 1 / FS)
        assert freqs[spectrum.argmax()] == pytest.approx(12.5, abs=0.25)

    def test_h5_write_read_roundtrip(self, ts, tmp_path):
        ds = _fill(ts.TimeSeriesDataset())
        fname = str(tmp_path / "data.h5")
        ds.write(fname)

        new = ts.TimeSeriesDataset()
        new.read(fname, CHANNELS)
        # read() sorts channels by name.
        order = np.argsort(CHANNELS)
        np.testing.assert_array_equal(new.channels, np.array(CHANNELS)[order])
        np.testing.assert_allclose(new.data, ds.data[order])
        assert new.fs == FS
        assert new.t0 == ds.t0

    def test_read_finds_target_from_first_listed_channel(self, ts, tmp_path):
        ds = _fill(ts.TimeSeriesDataset())
        fname = str(tmp_path / "data.h5")
        ds.write(fname)
        new = ts.TimeSeriesDataset()
        new.read(fname, [TARGET] + [c for c in CHANNELS if c != TARGET])
        assert new.channels[new.target_idx] == TARGET

    def test_read_crops_to_time_range(self, ts, tmp_path):
        ds = _fill(ts.TimeSeriesDataset())
        fname = str(tmp_path / "data.h5")
        ds.write(fname)
        new = ts.TimeSeriesDataset()
        new.read(fname, [TARGET], start_time=1002.0, end_time=1005.0)
        assert new.data.shape[-1] == 3 * FS
        assert new.t0 == 1002.0

    def test_read_npz(self, ts, tmp_path):
        fname = str(tmp_path / "data.npz")
        arrays = {c: make_sine(10 + i, FS, 4) for i, c in enumerate(CHANNELS)}
        np.savez(fname, fs=FS, t0=50.0, **arrays)
        new = ts.TimeSeriesDataset()
        new.read(fname, [TARGET, "H1:AUX-A"])
        assert new.fs == FS
        assert new.t0 == 50.0
        assert new.channels[new.target_idx] == TARGET
        np.testing.assert_allclose(new.data[new.target_idx], arrays[TARGET])

    def test_read_unsupported_format_raises(self, ts, tmp_path):
        with pytest.raises(ValueError, match="Unsupported"):
            ts.TimeSeriesDataset().read(str(tmp_path / "data.txt"), CHANNELS)


class TestTimeSeriesSegmentDataset:
    def _make(self, ts, n_samples, kernel=2.0, stride=0.5):
        ds = ts.TimeSeriesSegmentDataset(kernel=kernel, stride=stride, fs=FS)
        _fill(ds, n_samples=n_samples)
        ds.build_windows()
        return ds

    def test_window_count_without_padding(self, ts):
        # 10 s with 2 s windows and 0.5 s stride -> (10 - 2) / 0.5 + 1 = 17
        ds = self._make(ts, n_samples=10 * FS)
        assert len(ds) == 17
        assert ds.data.shape[-1] == 10 * FS

    def test_pads_to_fit_last_window(self, ts):
        n = 10 * FS + 10
        ds = self._make(ts, n_samples=n)
        k, s = ds.k_samples, ds.s_samples
        assert (ds.data.shape[-1] - k) % s == 0
        assert ds.data.shape[-1] - n < s
        assert len(ds) == (ds.data.shape[-1] - k) // s + 1

    def test_item_shapes_and_target_split(self, ts):
        ds = self._make(ts, n_samples=10 * FS)
        aux, target = ds[0]
        assert aux.shape == (len(CHANNELS) - 1, ds.k_samples)
        assert target.shape == (ds.k_samples,)
        assert aux.dtype == torch.float32
        assert ds.target_idx not in ds.aux_indices.tolist()

    def test_items_match_source_data(self, ts):
        ds = self._make(ts, n_samples=10 * FS)
        i = 3
        start = i * ds.s_samples
        aux, target = ds[i]
        expected = torch.from_numpy(ds.data[:, start : start + ds.k_samples]).float()
        torch.testing.assert_close(target, expected[ds.target_idx])
        torch.testing.assert_close(aux, expected[ds.aux_indices])

    def test_negative_index(self, ts):
        ds = self._make(ts, n_samples=10 * FS)
        torch.testing.assert_close(ds[-1][1], ds[len(ds) - 1][1])

    def test_out_of_range_raises(self, ts):
        ds = self._make(ts, n_samples=10 * FS)
        with pytest.raises(IndexError):
            ds[len(ds)]

    def test_works_with_dataloader(self, ts):
        ds = self._make(ts, n_samples=10 * FS)
        loader = torch.utils.data.DataLoader(ds, batch_size=4)
        aux, target = next(iter(loader))
        assert aux.shape == (4, len(CHANNELS) - 1, ds.k_samples)
        assert target.shape == (4, ds.k_samples)

    def test_errors_before_data_is_loaded(self, ts):
        ds = ts.TimeSeriesSegmentDataset(kernel=2, stride=0.5, fs=FS)
        with pytest.raises(ValueError):
            ds.build_windows()
        with pytest.raises(ValueError):
            len(ds)
