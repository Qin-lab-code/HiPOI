import torch
from torch import nn

from .geometry import haversine


class SpatioTemporalAttention(nn.Module):
    def __init__(self, width, heads, dropout, bins=30):
        super().__init__()
        self.heads = heads
        self.bins = bins
        self.time_bias = nn.Embedding(2 * bins - 1, heads)
        self.distance_bias = nn.Embedding(bins, heads)
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.attention_norm = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, 1024), nn.GELU(), nn.Dropout(dropout), nn.Linear(1024, width)
        )
        self.output_norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)
        nn.init.zeros_(self.time_bias.weight)
        nn.init.zeros_(self.distance_bias.weight)

    def forward(self, nodes, hours, locations, valid):
        minutes = 60.0 * (hours[:, :, None] - hours[:, None, :])
        time_magnitude = (2 * torch.log2(minutes.abs() + 1))
        time_buckets = self.bins - 1 + (time_magnitude.floor().clamp_max(self.bins - 1) * minutes.sign()).long()
        km = haversine(locations[:, :, None], locations[:, None, :])
        distance_buckets = (3 * torch.log2(km + 1)).floor().long().clamp_max(self.bins - 1)
        bias = self.time_bias(time_buckets) + self.distance_bias(distance_buckets)
        bias = bias.permute(0, 3, 1, 2).masked_fill(~valid[:, None, None, :], float("-inf"))
        bias = bias.flatten(0, 1)
        update, _ = self.attention(nodes, nodes, nodes, attn_mask=bias, need_weights=False)
        nodes = self.attention_norm(nodes + self.dropout(update))
        nodes = self.output_norm(nodes + self.dropout(self.feed_forward(nodes)))
        return nodes.masked_fill(~valid.unsqueeze(-1), 0)
