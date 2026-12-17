"""Tests for witness-channel aggregation (mean, attention and CLS pooling)."""

import pytest
import torch

from deepcleanhybrid.model.aggregation import (
    POOLING_MODES,
    ChannelAggregator,
)
from deepcleanhybrid.model.hybrid import HybridTransformerCNN

B, C, F, TDS = 2, 5, 32, 6
FS, WINDOW_SEC = 256, 4
L = FS * WINDOW_SEC


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def _tokens():
    return torch.randn(B * TDS, C, F)


@pytest.mark.parametrize("pooling", POOLING_MODES)
@pytest.mark.parametrize("time_layers", [0, 1])
def test_output_shape(pooling, time_layers):
    agg = ChannelAggregator(F, pooling=pooling, time_layers=time_layers)
    assert agg(_tokens(), B, TDS).shape == (B, F, TDS)


def test_mean_matches_original_pooling():
    tokens = _tokens()
    out = ChannelAggregator(F, pooling="mean")(tokens, B, TDS)
    # Original hybrid.py: (B*Tds, C, F) -> (B, C, F, Tds), then mean over C.
    expected = tokens.view(B, TDS, C, F).permute(0, 2, 3, 1).mean(dim=1)
    torch.testing.assert_close(out, expected)


def test_mean_has_no_parameters_or_weights():
    agg = ChannelAggregator(F, pooling="mean")
    assert sum(p.numel() for p in agg.parameters()) == 0
    agg(_tokens(), B, TDS)
    assert agg.last_channel_weights is None


@pytest.mark.parametrize("pooling", ["attn", "cls"])
def test_channel_weights_are_a_distribution(pooling):
    agg = ChannelAggregator(F, pooling=pooling).eval()
    agg(_tokens(), B, TDS)
    w = agg.last_channel_weights
    assert w.shape == (B, TDS, C)
    assert torch.all(w >= 0)
    torch.testing.assert_close(w.sum(dim=-1), torch.ones(B, TDS))


@pytest.mark.parametrize("pooling", ["attn", "cls"])
def test_pooling_is_invariant_to_channel_order(pooling):
    # Channel identity enters through the channel embeddings upstream, not
    # through token position, so reordering channels must not change the
    # aggregate.
    agg = ChannelAggregator(F, pooling=pooling).eval()
    tokens = _tokens()
    perm = torch.randperm(C)
    torch.testing.assert_close(
        agg(tokens, B, TDS),
        agg(tokens[:, perm], B, TDS),
        atol=1e-5,
        rtol=1e-5,
    )


def test_attn_pooling_starts_as_mean_pooling():
    tokens = _tokens()
    attn = ChannelAggregator(F, pooling="attn")(tokens, B, TDS)
    mean = ChannelAggregator(F, pooling="mean")(tokens, B, TDS)
    torch.testing.assert_close(attn, mean)


def test_attn_pooling_learns_to_down_weight_a_noisy_channel():
    # Channel 0 carries large noise; the target is the mean of the others.
    agg = ChannelAggregator(F, pooling="attn")
    tokens = _tokens()
    tokens[:, 0] = 5.0 * torch.randn(B * TDS, F) + 3.0
    target = tokens[:, 1:].mean(dim=1).view(B, TDS, F).permute(0, 2, 1)
    opt = torch.optim.Adam(agg.parameters(), lr=1e-2)
    agg(tokens, B, TDS)
    before = agg.last_channel_weights[..., 0].mean().item()
    for _ in range(100):
        opt.zero_grad()
        loss = torch.mean((agg(tokens, B, TDS) - target) ** 2)
        loss.backward()
        opt.step()
    after = agg.last_channel_weights[..., 0].mean().item()
    assert before == pytest.approx(1 / C)
    assert after < 0.5 * before


def test_time_mixer_lets_time_steps_interact():
    agg = ChannelAggregator(F, pooling="mean", time_layers=1).eval()
    tokens = _tokens()
    out = agg(tokens, B, TDS)
    changed = tokens.clone()
    # Perturb only the last time step (not by a constant: LayerNorm would
    # remove a constant shift).
    changed.view(B, TDS, C, F)[:, -1] += torch.randn(B, C, F)
    out2 = agg(changed, B, TDS)
    # Earlier time steps now see the change through attention over time.
    assert not torch.allclose(out[..., 0], out2[..., 0])


def test_without_time_mixer_time_steps_are_independent():
    agg = ChannelAggregator(F, pooling="attn", time_layers=0).eval()
    tokens = _tokens()
    out = agg(tokens, B, TDS)
    changed = tokens.clone()
    changed.view(B, TDS, C, F)[:, -1] += torch.randn(B, C, F)
    out2 = agg(changed, B, TDS)
    torch.testing.assert_close(out[..., :-1], out2[..., :-1])


def test_rejects_unknown_mode():
    with pytest.raises(ValueError, match="Unknown aggregation"):
        ChannelAggregator(F, pooling="max")


def test_rejects_wrong_token_count():
    with pytest.raises(ValueError, match="B\\*Tds"):
        ChannelAggregator(F)(torch.randn(B * TDS + 1, C, F), B, TDS)


class TestHybridWithAggregation:
    def _model(self, **kwargs):
        return HybridTransformerCNN(
            C=C, fs=FS, window_sec=WINDOW_SEC, num_channel_ids=10, **kwargs
        )

    def test_default_state_dict_is_unchanged(self):
        # Mean pooling adds no parameters, so old checkpoints still load.
        keys = self._model().state_dict().keys()
        assert not any(k.startswith("aggregator.") for k in keys)

    @pytest.mark.parametrize(
        "kwargs",
        [
            dict(aggregation="attn"),
            dict(aggregation="cls", agg_layers=2),
            dict(aggregation="attn", agg_time_layers=1),
            dict(aggregation="cls", agg_time_layers=2),
        ],
    )
    def test_output_shape_and_weights(self, kwargs):
        model = self._model(**kwargs)
        y = model(torch.randn(B, C, L), channel_ids=torch.arange(C))
        assert y.shape == (B, 1, L)
        assert model.last_channel_weights.shape == (B, model.last_Tds, C)

    @pytest.mark.parametrize("aggregation", ["attn", "cls"])
    def test_overfits_single_batch(self, aggregation):
        model = self._model(aggregation=aggregation, agg_time_layers=1)
        model.set_epoch(20)
        x = torch.randn(B, C, L)
        target = torch.randn(B, L)
        ids = torch.arange(C)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        losses = []
        for _ in range(40):
            opt.zero_grad()
            loss = torch.mean((model(x, channel_ids=ids).reshape(B, L) - target) ** 2)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        assert losses[-1] < 0.5 * losses[0]

    @pytest.mark.parametrize("aggregation", ["attn", "cls"])
    def test_aggregator_gets_gradients(self, aggregation):
        model = self._model(aggregation=aggregation, agg_time_layers=1)
        y = model(torch.randn(B, C, L), channel_ids=torch.arange(C))
        y.pow(2).mean().backward()
        grads = [p.grad for p in model.aggregator.parameters()]
        assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
