"""Tests for the model architectures: shapes, input checks and trainability."""

import math

import pytest
import torch

from deepclean.model.deepclean import DeepClean
from deepcleanhybrid.model.channeltokentransformer import ChannelTokenTransformer
from deepcleanhybrid.model.hybrid import HybridTransformerCNN
from perchannelcnn.model.perchannelcnn import PerChannelCNN

B, C = 2, 4
FS = 256
WINDOW_SEC = 4
L = FS * WINDOW_SEC  # must be divisible by 128 for the PCC/hybrid models


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def _hybrid(**kwargs):
    opts = dict(C=C, fs=FS, window_sec=WINDOW_SEC, num_channel_ids=10)
    opts.update(kwargs)
    return HybridTransformerCNN(**opts)


def _overfits(model, forward, steps=40, lr=1e-3):
    """Train on one fixed batch and return (first_loss, last_loss)."""
    x = torch.randn(B, C, L)
    target = torch.randn(B, L)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    model.train()
    for _ in range(steps):
        opt.zero_grad()
        pred = forward(model, x).reshape(B, L)
        loss = torch.mean((pred - target) ** 2)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses[0], losses[-1]


class TestDeepClean:
    @pytest.mark.parametrize("length", [1024, 2048])
    def test_output_shape(self, length):
        model = DeepClean(in_channels=C)
        assert model(torch.randn(B, C, length)).shape == (B, length)

    def test_overfits_single_batch(self):
        first, last = _overfits(DeepClean(C), lambda m, x: m(x))
        assert last < 0.5 * first

    def test_eval_mode_is_deterministic(self):
        model = DeepClean(C).eval()
        x = torch.randn(B, C, L)
        torch.testing.assert_close(model(x), model(x))


class TestChannelTokenTransformer:
    def test_preserves_shape(self):
        model = ChannelTokenTransformer(d_model=32, nhead=4, num_layers=2)
        z = torch.randn(3, C, 32)
        assert model(z).shape == z.shape

    def test_saves_attention_weights(self):
        model = ChannelTokenTransformer(d_model=32, nhead=4, num_layers=2).eval()
        model(torch.randn(3, C, 32), save_attention=True)
        attn = model.get_attention()
        assert len(attn) == 2
        assert attn[0].shape[-2:] == (C, C)
        # Each row of attention weights is a probability distribution.
        torch.testing.assert_close(attn[0].sum(-1), torch.ones_like(attn[0].sum(-1)))

    def test_rejects_d_model_not_divisible_by_nhead(self):
        with pytest.raises(AssertionError):
            ChannelTokenTransformer(d_model=30, nhead=4)


class TestPerChannelCNN:
    def test_output_shape(self):
        model = PerChannelCNN(C=C)
        assert model(torch.randn(B, C, L)).shape == (B, 1, L)

    def test_wrong_channel_count_raises(self):
        with pytest.raises(ValueError, match="channels"):
            PerChannelCNN(C=C)(torch.randn(B, C + 1, L))

    def test_bad_channel_ids_shape_raises(self):
        with pytest.raises(ValueError, match="channel IDs"):
            PerChannelCNN(C=C)(torch.randn(B, C, L), torch.zeros(B, C + 1))

    def test_overfits_single_batch(self):
        first, last = _overfits(PerChannelCNN(C=C), lambda m, x: m(x))
        assert last < 0.5 * first


class TestHybridTransformerCNN:
    def test_output_shape(self):
        y = _hybrid()(torch.randn(B, C, L), channel_ids=torch.arange(C))
        assert y.shape == (B, 1, L)

    def test_accepts_per_sample_channel_ids(self):
        ids = torch.stack([torch.arange(C), torch.arange(C) + 3])
        assert _hybrid()(torch.randn(B, C, L), channel_ids=ids).shape == (B, 1, L)

    def test_channel_ids_change_output(self):
        model = _hybrid().eval()
        x = torch.randn(B, C, L)
        y1 = model(x, channel_ids=torch.arange(C))
        y2 = model(x, channel_ids=torch.arange(C) + 5)
        assert not torch.allclose(y1, y2)

    def test_requires_num_channel_ids(self):
        with pytest.raises(ValueError, match="num_channel_ids"):
            _hybrid(num_channel_ids=None)

    def test_missing_channel_ids_raises(self):
        with pytest.raises(ValueError, match="channel_ids"):
            _hybrid()(torch.randn(B, C, L))

    def test_wrong_channel_ids_shape_raises(self):
        with pytest.raises(ValueError, match="shape"):
            _hybrid()(torch.randn(B, C, L), channel_ids=torch.zeros(B, C + 1))

    def test_out_of_range_channel_id_raises(self):
        with pytest.raises(ValueError, match="out of range"):
            _hybrid()(torch.randn(B, C, L), channel_ids=torch.tensor([0, 1, 2, 10]))

    def test_alpha_schedule(self):
        model = _hybrid(
            transformer_warmup_epochs=5,
            transformer_ramp_epochs=10,
            transformer_warmup_alpha=0.01,
        )
        alphas = []
        for epoch in range(20):
            model.set_epoch(epoch)
            alphas.append(model.get_transformer_alpha())

        # Warmup: constant small alpha.
        assert alphas[:5] == [0.01] * 5
        # Ramp: strictly increasing toward 1.
        ramp = alphas[5:15]
        assert all(b > a for a, b in zip(ramp, ramp[1:]))
        # After the ramp: fully on.
        assert alphas[14:] == [pytest.approx(1.0)] * 6

    def test_alpha_jumps_to_one_without_ramp(self):
        model = _hybrid(transformer_warmup_epochs=2, transformer_ramp_epochs=0)
        model.set_epoch(1)
        assert model.get_transformer_alpha() == model.transformer_warmup_alpha
        model.set_epoch(2)
        assert model.get_transformer_alpha() == 1.0

    def test_alpha_stays_in_unit_interval(self):
        model = _hybrid()
        for epoch in range(50):
            model.set_epoch(epoch)
            alpha = model.get_transformer_alpha()
            assert 0.0 <= alpha <= 1.0 and math.isfinite(alpha)

    def test_freeze_correction_head(self):
        model = _hybrid()
        model.set_correction_head_trainable(False)
        assert all(not p.requires_grad for p in model.correction_head.parameters())
        model.set_correction_head_trainable(True)
        assert all(p.requires_grad for p in model.correction_head.parameters())

    def test_overfits_single_batch(self):
        model = _hybrid()
        model.set_epoch(20)  # transformer fully on
        first, last = _overfits(model, lambda m, x: m(x, channel_ids=torch.arange(C)))
        assert last < 0.5 * first


def test_hybrid_agg_output_shape():
    # hybrid_agg imports cls_sandbox.nanotabicl, a git submodule that is not
    # registered in .gitmodules, so it is often missing. Skip when absent.
    pytest.importorskip("cls_sandbox.nanotabicl.model")
    from deepcleanhybrid.model.hybrid_agg import HybridTransformerCNN as AggModel

    model = AggModel(C=C, fs=FS, window_sec=WINDOW_SEC, num_channel_ids=10)
    y = model(torch.randn(B, C, L), channel_ids=torch.arange(C))
    assert y.shape == (B, 1, L)
