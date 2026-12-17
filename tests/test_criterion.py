"""Tests for criterion.py (Welch PSD and the loss functions)."""

import importlib

import numpy as np
import pytest
import scipy.signal
import torch
from conftest import PACKAGES, make_sine

FS = 2048


@pytest.fixture(params=PACKAGES)
def crit(request):
    return importlib.import_module(f"{request.param}.criterion")


@pytest.fixture
def target():
    torch.manual_seed(0)
    return torch.randn(4, 8 * FS)


def _psd_loss(crit, **kwargs):
    opts = dict(fs=FS, fl=110.0, fh=130.0, fftlength=1.0)
    opts.update(kwargs)
    return crit.PSDLoss(**opts)


class TestTorchWelch:
    def test_output_shape(self, crit, target):
        nperseg = 256
        psd = crit._torch_welch(target, fs=FS, nperseg=nperseg)
        assert psd.shape == (target.shape[0], nperseg // 2 + 1)

    def test_flattens_extra_dims(self, crit, target):
        psd2d = crit._torch_welch(target, fs=FS, nperseg=256)
        psd3d = crit._torch_welch(target.unsqueeze(1), fs=FS, nperseg=256)
        torch.testing.assert_close(psd2d, psd3d)

    def test_peak_at_sine_frequency(self, crit):
        x = torch.tensor(make_sine(120, FS, 8), dtype=torch.float32).unsqueeze(0)
        nperseg = FS  # 1 Hz resolution
        psd = crit._torch_welch(x, fs=FS, nperseg=nperseg)
        assert int(psd[0].argmax()) == 120

    def test_proportional_to_scipy_welch(self, crit, target):
        # The docstring notes a constant-factor difference from scipy.
        nperseg = 512
        x = target[:1]
        ours = crit._torch_welch(x, fs=FS, nperseg=nperseg)[0].numpy()
        _, ref = scipy.signal.welch(
            x[0].numpy(), fs=FS, nperseg=nperseg, window="hann", detrend=False
        )
        # Skip DC and Nyquist, which scipy does not double for one-sided PSDs.
        ratio = ours[1:-1] / ref[1:-1]
        np.testing.assert_allclose(ratio, ratio[0], rtol=1e-3)

    @pytest.mark.parametrize("average", ["mean", "median"])
    def test_average_modes(self, crit, target, average):
        psd = crit._torch_welch(target, fs=FS, nperseg=256, average=average)
        assert torch.isfinite(psd).all()

    def test_invalid_average_raises(self, crit, target):
        with pytest.raises(ValueError):
            crit._torch_welch(target, fs=FS, nperseg=256, average="max")


class TestMSELoss:
    def test_zero_for_identical(self, crit, target):
        assert crit.MSELoss()(target, target).item() == 0.0

    def test_known_value(self, crit):
        pred = torch.zeros(2, 4)
        tgt = torch.tensor([[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0]])
        # Per-sample means are 1 and 4.
        assert crit.MSELoss("mean")(pred, tgt).item() == pytest.approx(2.5)
        assert crit.MSELoss("sum")(pred, tgt).item() == pytest.approx(5.0)

    def test_invalid_reduction_raises(self, crit):
        with pytest.raises(ValueError):
            crit.MSELoss(reduction="median")


class TestPSDLoss:
    def test_zero_for_perfect_prediction(self, crit, target):
        assert _psd_loss(crit)(target, target).item() == pytest.approx(0.0, abs=1e-6)

    def test_one_for_zero_prediction(self, crit, target):
        # Residual equals the target, so the in-band PSD ratio is exactly 1.
        loss = _psd_loss(crit)(torch.zeros_like(target), target)
        assert loss.item() == pytest.approx(1.0, rel=1e-5)

    def test_quarter_for_half_prediction(self, crit, target):
        loss = _psd_loss(crit)(0.5 * target, target)
        assert loss.item() == pytest.approx(0.25, rel=1e-5)

    def test_asd_takes_square_root(self, crit, target):
        loss = _psd_loss(crit, asd=True)(0.5 * target, target)
        assert loss.item() == pytest.approx(0.5, rel=1e-5)

    def test_sum_reduction(self, crit, target):
        loss = _psd_loss(crit, reduction="sum")(torch.zeros_like(target), target)
        assert loss.item() == pytest.approx(target.shape[0], rel=1e-5)

    def test_ignores_out_of_band_error(self, crit):
        # A prediction error only at 400 Hz must not affect a 110-130 Hz loss.
        torch.manual_seed(1)
        tgt = torch.randn(2, 8 * FS)
        tone = torch.tensor(make_sine(400, FS, 8), dtype=torch.float32)
        loss = _psd_loss(crit)(tgt + tone, tgt)
        assert loss.item() < 1e-3

    def test_mask_covers_band(self, crit):
        loss_fn = _psd_loss(crit)
        freqs = torch.linspace(0, FS / 2, loss_fn.mask.numel())
        in_band = freqs[loss_fn.mask]
        assert in_band.min() > 110 and in_band.max() < 130

    def test_gradients_flow(self, crit, target):
        pred = torch.zeros_like(target, requires_grad=True)
        _psd_loss(crit)(pred, target).backward()
        assert pred.grad is not None
        assert torch.isfinite(pred.grad).all()
        assert pred.grad.abs().sum() > 0

    def test_invalid_reduction_raises(self, crit):
        with pytest.raises(ValueError):
            _psd_loss(crit, reduction="median")


class TestEdgeMSELoss:
    def test_zero_when_error_is_outside_edge(self, crit):
        pred = torch.zeros(2, 100)
        tgt = torch.zeros(2, 100)
        tgt[:, 50] = 1.0
        assert crit.EdgeMSELoss(edge_frac=0.1)(pred, tgt).item() == 0.0

    def test_positive_when_error_is_in_leading_edge(self, crit):
        pred = torch.zeros(2, 100)
        tgt = torch.zeros(2, 100)
        tgt[:, 0] = 1.0
        assert crit.EdgeMSELoss(edge_frac=0.1)(pred, tgt).item() > 0


class TestCompositePSDLoss:
    def test_psd_only_matches_psd_loss(self, crit, target):
        pred = 0.5 * target
        comp = crit.CompositePSDLoss(
            fs=FS, fftlength=1.0, psd_weight=1.0, mse_weight=0.0
        )
        expected = _psd_loss(crit)(pred, target)
        torch.testing.assert_close(comp(pred, target), expected)

    def test_mse_only_matches_mse_loss(self, crit, target):
        pred = 0.5 * target
        comp = crit.CompositePSDLoss(fs=FS, psd_weight=0.0, mse_weight=1.0)
        torch.testing.assert_close(comp(pred, target), crit.MSELoss()(pred, target))

    def test_accepts_channel_dim(self, crit, target):
        comp = crit.CompositePSDLoss(fs=FS, fftlength=1.0)
        pred = 0.5 * target
        torch.testing.assert_close(
            comp(pred.unsqueeze(1), target.unsqueeze(1)), comp(pred, target)
        )

    def test_weights_combine_linearly(self, crit, target):
        pred = 0.5 * target
        psd = _psd_loss(crit)(pred, target)
        mse = crit.MSELoss()(pred, target)
        comp = crit.CompositePSDLoss(
            fs=FS, fftlength=1.0, psd_weight=0.3, mse_weight=0.7
        )
        torch.testing.assert_close(comp(pred, target), 0.3 * psd + 0.7 * mse)
