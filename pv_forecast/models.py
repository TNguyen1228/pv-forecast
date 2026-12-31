"""The four models of Table 3. Each maps [batch, 24, features] to [batch, 24]."""

import torch
import torch.nn.functional as F
from torch import nn

from .data import HOURS


def dense_block(n_in: int, n_out: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(n_in, n_out), nn.BatchNorm1d(n_out), nn.ReLU(), nn.Dropout(dropout)
    )


class LinearModel(nn.Module):
    """LR: linear regression without bias, applied to each hour."""

    def __init__(self, n_features: int):
        super().__init__()
        self.linear = nn.Linear(n_features, 1, bias=False)

    def forward(self, x):
        return self.linear(x).squeeze(-1)


class MLPModel(nn.Module):
    """MLP: 512, 256 and 128 hidden units, applied to each hour."""

    def __init__(self, n_features: int, hidden=(512, 256, 128), dropout: float = 0.2):
        super().__init__()
        sizes = [n_features, *hidden]
        self.net = nn.Sequential(
            *(dense_block(a, b, dropout) for a, b in zip(sizes, sizes[1:])),
            nn.Linear(sizes[-1], 1),
        )

    def forward(self, x):
        batch, hours, features = x.shape
        return self.net(x.reshape(batch * hours, features)).reshape(batch, hours)


class SelfAttention(nn.Module):
    """Multi-head attention whose total width is independent of the input width."""

    def __init__(self, width: int, units: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.query_key_value = nn.Linear(width, 3 * units)
        self.output = nn.Linear(units, width)

    def forward(self, x):
        batch, hours, _ = x.shape
        projected = self.query_key_value(x).reshape(batch, hours, 3, self.heads, -1)
        query, key, value = projected.permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(
            query, key, value, dropout_p=self.dropout if self.training else 0.0
        )
        return self.output(attended.transpose(1, 2).reshape(batch, hours, -1))


class LSTMModel(nn.Module):
    """LSTM: bidirectional encoder, attention, bidirectional decoder."""

    def __init__(self, n_features: int, dropout: float = 0.025):
        super().__init__()
        self.encoder = nn.LSTM(n_features, 500, batch_first=True, bidirectional=True)
        self.encoder_dense = nn.Linear(1000, 250)
        self.attention = SelfAttention(250, units=256, heads=4, dropout=dropout)
        self.decoder = nn.LSTM(250, 250, batch_first=True, bidirectional=True)
        self.decoder_dense = nn.Linear(500, 250)
        self.output = nn.Linear(250, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        encoded = self.dropout(self.encoder(x)[0])
        attended = self.attention(torch.relu(self.encoder_dense(encoded)))
        decoded = self.dropout(self.decoder(attended)[0])
        return self.output(torch.relu(self.decoder_dense(decoded))).squeeze(-1)


class EncoderLayer(nn.Module):
    def __init__(self, width: int, units: int, heads: int, feed_forward: int, dropout: float):
        super().__init__()
        self.attention = SelfAttention(width, units, heads, dropout)
        self.attention_norm = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, feed_forward), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(feed_forward, width),
        )
        self.feed_forward_norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.attention_norm(x + self.dropout(self.attention(x)))
        return self.feed_forward_norm(x + self.dropout(self.feed_forward(x)))


class TransformerModel(nn.Module):
    """TRN: four encoder layers, then a 2048-1024-512-256-128 feed-forward block.

    The hour of day is an input feature and the head sees the flattened day, so no
    separate positional encoding is added.
    """

    def __init__(
        self, n_features: int, layers: int = 4, heads: int = 2, units: int = 256,
        feed_forward: int = 512, hidden=(2048, 1024, 512, 256, 128), dropout: float = 0.225,
    ):
        super().__init__()
        self.encoder = nn.Sequential(
            *(EncoderLayer(n_features, units, heads, feed_forward, dropout) for _ in range(layers))
        )
        sizes = [HOURS * n_features, *hidden]
        self.head = nn.Sequential(
            *(dense_block(a, b, dropout) for a, b in zip(sizes, sizes[1:])),
            nn.Linear(sizes[-1], HOURS),
        )

    def forward(self, x):
        return self.head(self.encoder(x).flatten(1))


MODELS = {"lr": LinearModel, "mlp": MLPModel, "lstm": LSTMModel, "trn": TransformerModel}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
