"""
Witness-channel aggregation for DeepClean-Transform (DC-T).

After the per-channel CNN and the cross-channel transformer, DC-T holds one
feature vector per (witness channel, downsampled time step). The decoder needs
one vector per time step, so the channels have to be combined. This module
collects the ways of doing that so they can be swapped from the config and
compared as an ablation.

Shapes used throughout:
    B    batch size
    C    number of witness channels
    F    feature size (d_model)
    Tds  number of downsampled time steps

Two stages, mirroring the TabICL-style split the PI suggested
(column-wise -> row-wise aggregation -> across rows):

1. Channel pooling, one time step at a time: (B*Tds, C, F) -> (B*Tds, F)

    "mean"  Fixed average over channels. The original DC-T behaviour.
    "attn"  Attention pooling. A learned query scores each channel token,
            and the output is the softmax-weighted mean of the channel
            features, so each channel gets a learned, input-dependent weight.
            Starts as exactly mean pooling (uniform weights).
    "cls"   CLS token. A token (channel mean + learned offset) is prepended
            to the channel tokens and a small transformer encoder runs over
            [CLS, ch_1, ..., ch_C]. The CLS output is the aggregate. More expressive than "attn" because
            channels can also update each other before the CLS reads them.

2. Optional attention over time: (B, Tds, F) -> (B, Tds, F)

    With time_layers > 0, a transformer encoder runs over the sequence of
    pooled time steps, so each step's aggregate can draw on the rest of the
    window. With time_layers = 0 this stage is skipped.

Defaults ("mean", time_layers=0) reproduce the original model exactly.
"""

import math

import torch
import torch.nn as nn

POOLING_MODES = ("mean", "attn", "cls")


class MeanChannelPool(nn.Module):
    """Fixed mean over witness channels (original DC-T)."""

    def forward(self, tokens: torch.Tensor):
        # tokens: (N, C, F) -> (N, F); no per-channel weights to report.
        return tokens.mean(dim=1), None


class AttentionChannelPool(nn.Module):
    """
    Learned, input-dependent weighted mean over channels.

    Each head h has a learned query q_h. For every time step it scores each
    channel token, softmaxes the scores over channels, and returns the
    weighted mean of that head's slice of the channel features:

        w[c]  = softmax_c( q_h . W_k LayerNorm(x_c)_h / sqrt(d_h) )
        out_h = sum_c w[c] * x_c,h

    The values are the channel features themselves (no projection), so the
    output stays in the same feature space as mean pooling. The query starts
    at zero, which gives uniform weights: at initialisation this is exactly
    mean pooling, and training moves away from it only if that helps.

    Reported weights are averaged over heads; they sum to 1 over channels.
    """

    def __init__(self, d_model: int, nhead: int = 4):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.norm = nn.LayerNorm(d_model)
        self.key = nn.Linear(d_model, d_model)
        self.query = nn.Parameter(torch.zeros(nhead, self.head_dim))

    def forward(self, tokens: torch.Tensor):
        N, C, F = tokens.shape
        H, D = self.nhead, self.head_dim
        k = self.key(self.norm(tokens)).view(N, C, H, D)
        scores = torch.einsum("nchd,hd->nhc", k, self.query) / math.sqrt(D)
        weights = scores.softmax(dim=-1)  # (N, H, C)
        v = tokens.view(N, C, H, D)
        pooled = torch.einsum("nhc,nchd->nhd", weights, v).reshape(N, F)
        return pooled, weights.mean(dim=1)


class CLSChannelPool(nn.Module):
    """
    Prepend a learned CLS token and run a transformer encoder over channels.

    The CLS token is initialised from the channel mean (plus a learned
    offset), so it starts close to mean pooling and the encoder learns what
    to add to it.

    Uses its own encoder rather than reusing the correction transformer, so
    the correction path and the aggregation path can learn different things.
    Reported weights are the CLS token's attention over channels in the last
    layer (averaged over heads, renormalised to exclude CLS attending to
    itself).
    """

    def __init__(
        self,
        d_model: int,
        nhead: int = 4,
        num_layers: int = 1,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, mean=0.0, std=0.02)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, tokens: torch.Tensor):
        N = tokens.shape[0]
        # The CLS input starts from the channel mean plus a learned offset, and
        # the pre-norm layers only add to it, so the output stays in the same
        # feature space the decoder saw with mean pooling.
        cls = tokens.mean(dim=1, keepdim=True) + self.cls_token
        h = torch.cat([cls, tokens], dim=1)
        for layer in self.layers[:-1]:
            h = layer(h)

        # Run the last layer by hand once to read the CLS attention weights.
        last = self.layers[-1]
        hn = last.norm1(h)
        _, attn = last.self_attn(
            hn[:, :1], hn, hn, need_weights=True, average_attn_weights=True
        )
        h = last(h)

        weights = attn[:, 0, 1:]
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return h[:, 0], weights


def sinusoidal_positions(T: int, d_model: int, device, dtype) -> torch.Tensor:
    """Standard sinusoidal position encoding, (T, d_model)."""
    pos = torch.arange(T, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, d_model, 2, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / d_model)
    )
    pe = torch.zeros(T, d_model, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
    return pe.to(dtype)


class TemporalTransformer(nn.Module):
    """
    Transformer encoder over downsampled time steps, (B, Tds, F) -> same.

    Non-causal: DeepClean cleans offline, so each step may look both ways.
    Pre-norm residual layers, so the pooled features always reach the
    decoder through the skip connection and attention adds to them.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int = 4,
        num_layers: int = 1,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        _, T, F = z.shape
        h = z + sinusoidal_positions(T, F, z.device, z.dtype)
        for layer in self.layers:
            h = layer(h)
        # Drop the position encoding again so the output is the pooled
        # features plus the layer updates, without a fixed positional offset.
        return h - sinusoidal_positions(T, F, z.device, z.dtype)


class ChannelAggregator(nn.Module):
    """
    Combine witness-channel features into one feature vector per time step.

    Input:  tokens (B*Tds, C, F), plus B and Tds
    Output: (B, F, Tds), ready for the upsampler

    After each forward pass, ``last_channel_weights`` holds the per-channel
    weights as (B, Tds, C) for "attn" and "cls" (None for "mean"), for
    inspecting which witness channels the model relies on.
    """

    def __init__(
        self,
        d_model: int,
        pooling: str = "mean",
        nhead: int = 4,
        num_layers: int = 1,
        time_layers: int = 0,
        time_nhead: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        if pooling not in POOLING_MODES:
            raise ValueError(
                f"Unknown aggregation pooling {pooling!r}; "
                f"choose one of {POOLING_MODES}"
            )
        if time_layers < 0:
            raise ValueError("time_layers must be >= 0")

        self.pooling = pooling
        self.time_layers = time_layers

        if pooling == "mean":
            self.channel_pool = MeanChannelPool()
        elif pooling == "attn":
            self.channel_pool = AttentionChannelPool(d_model, nhead=nhead)
        else:
            self.channel_pool = CLSChannelPool(
                d_model,
                nhead=nhead,
                num_layers=num_layers,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
            )

        self.time_mixer = (
            TemporalTransformer(
                d_model,
                nhead=time_nhead,
                num_layers=time_layers,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
            )
            if time_layers > 0
            else None
        )

        self.last_channel_weights = None

    def forward(self, tokens: torch.Tensor, B: int, Tds: int) -> torch.Tensor:
        N, C, F = tokens.shape
        if N != B * Tds:
            raise ValueError(
                f"Expected {B * Tds} token sequences (B*Tds), got {N}"
            )

        pooled, weights = self.channel_pool(tokens)  # (B*Tds, F)
        self.last_channel_weights = (
            None if weights is None else weights.detach().view(B, Tds, C)
        )

        z = pooled.view(B, Tds, F)
        if self.time_mixer is not None:
            z = self.time_mixer(z)

        return z.permute(0, 2, 1).contiguous()  # (B, F, Tds)
