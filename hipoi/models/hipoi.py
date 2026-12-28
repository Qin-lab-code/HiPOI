import torch
from torch import nn
from torch.nn import functional as F

from hipoi.layers.attention import SpatioTemporalAttention
from hipoi.layers.gcn import GCN
from hipoi.layers.geometry import haversine
from hipoi.layers.quantizer import ResidualQuantizer
from .intent_tree import padded_tree_batch


class HiPOI(nn.Module):
    def __init__(self, data, features, present, width=128, heads=2, dropout=0.1,
                 poi_id_features=0, gcn_depth=2, tie_poi_weights=False, last_visit_readout=False,
                 history_mode="none", history_strength=1.0):
        super().__init__()
        for name in ("coordinates", "categories", "node_features", "incoming", "outgoing"):
            self.register_buffer(name, getattr(data, name), persistent=False)
        self.register_buffer("modalities", features, persistent=False)
        self.register_buffer("available", present, persistent=False)
        graph_width = data.node_features.shape[1] + poi_id_features
        self.poi_ids = nn.Embedding(len(data.poi_ids), poi_id_features) if poi_id_features else None
        if self.poi_ids is not None:
            nn.init.normal_(self.poi_ids.weight, std=0.25)
        hidden_widths = [width] * (gcn_depth - 1)
        self.in_gcn = GCN(graph_width, hidden_widths, width, dropout)
        self.out_gcn = GCN(graph_width, hidden_widths, width, dropout)
        self.quantizer = ResidualQuantizer(features.shape[-1], width)
        self.attention = nn.ModuleList(SpatioTemporalAttention(width, heads, dropout) for _ in range(3))
        poi_output = nn.Linear(width, len(data.poi_ids))
        if tie_poi_weights:
            if self.poi_ids is None or self.poi_ids.embedding_dim != width:
                raise ValueError(f"Weight tying requires {width} POI identity features")
            poi_output.weight = self.poi_ids.weight
        self.poi_head = nn.Sequential(nn.Linear(width, width), nn.GELU(), poi_output)
        num_categories = int(data.categories.max()) + 1
        self.category_head = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, num_categories))
        self.last_visit_gate = nn.Linear(2 * width, width) if last_visit_readout else None
        if self.last_visit_gate is not None:
            nn.init.zeros_(self.last_visit_gate.weight)
            nn.init.constant_(self.last_visit_gate.bias, -1.4)
        self.history_mode = history_mode
        self.history_strength = history_strength
        self.register_buffer("history_weights", torch.tensor([1.6, 0.1, 0.05, 0.1, 0.28]),
                             persistent=history_mode != "none")
        self.history_gate = nn.Linear(width, len(self.history_weights)) if history_mode == "learned" else None
        if self.history_gate is not None:
            nn.init.zeros_(self.history_gate.weight)
            with torch.no_grad():
                self.history_gate.bias.copy_(self.history_weights.expm1().log())

    @torch.no_grad()
    def refresh_semantic_ids(self):
        usable = self.available.any(dim=1)
        ids = torch.full((len(usable), 4), -1, dtype=torch.long, device=usable.device)
        ids[usable], _ = self.quantizer(self.modalities[usable], self.available[usable], compute_loss=False)
        return ids.cpu()

    def quantizer_indices(self, sessions):
        unique = sorted({poi for session in sessions for poi in session.pois})
        indices = torch.tensor(unique, dtype=torch.long, device=self.available.device)
        return indices[self.available[indices].any(dim=1)]

    def rq_loss(self, sessions):
        indices = self.quantizer_indices(sessions)
        if indices.numel() == 0:
            return self.quantizer.fusion_logits.sum() * 0
        _, loss = self.quantizer(self.modalities[indices], self.available[indices])
        return loss

    def forward(self, sessions, trees, history_features=None):
        scores, category_scores, history_scores = self.score_components(sessions, trees, history_features)
        if history_scores is not None:
            scores = scores + self.history_strength * history_scores
        return scores, category_scores

    def score_components(self, sessions, trees, history_features=None):
        device = self.coordinates.device
        poi, hours, leaves, subs, coarse, poi_to_sub, sub_to_coarse = padded_tree_batch(
            sessions, trees, device
        )
        graph_features = self.node_features
        if self.poi_ids is not None:
            graph_features = torch.cat((graph_features, self.poi_ids.weight), dim=1)
        embeddings = self.in_gcn(graph_features, self.incoming) + self.out_gcn(
            graph_features, self.outgoing
        )
        nodes = embeddings[poi]
        locations = self.coordinates[poi]
        last_positions = leaves.sum(dim=1, keepdim=True) - 1
        last_visit = None
        stages = zip(self.attention, (leaves, subs), (poi_to_sub, sub_to_coarse))
        for layer, (attention, visible, pooling) in enumerate(stages):
            nodes = attention(nodes, hours, locations, visible)
            if layer == 0 and self.last_visit_gate is not None:
                batch_indices = torch.arange(poi.shape[0], device=device)
                last_visit = nodes[batch_indices, last_positions.squeeze(1)]
            nodes = pooling.bmm(nodes)
            hours = pooling.bmm(hours.unsqueeze(-1)).squeeze(-1)
            locations = pooling.to(locations.dtype).bmm(locations)
        intentions = self.attention[2](nodes, hours, locations, coarse)
        root = intentions.sum(dim=1) / coarse.sum(dim=1, keepdim=True)
        if self.last_visit_gate is not None:
            gate = self.last_visit_gate(torch.cat((root, last_visit), dim=-1)).sigmoid()
            root = root.lerp(last_visit, gate)
        raw_scores = self.poi_head(root)
        final_pois = poi.gather(1, last_positions).squeeze(1)
        distances = haversine(self.coordinates[final_pois, None], self.coordinates[None])
        nearest = distances.amin(dim=1, keepdim=True)
        spread = distances.amax(dim=1, keepdim=True) - nearest
        spatial_weights = 1 - (distances - nearest) / spread.clamp_min(1e-12)
        scores = raw_scores * spatial_weights.to(raw_scores.dtype)
        history_scores = None
        if self.history_mode != "none":
            if history_features is None:
                raise ValueError("The selected model requires training-history candidate features")
            weights = (F.softplus(self.history_gate(root)) if self.history_gate is not None
                       else self.history_weights.unsqueeze(0))
            preference_scores = (history_features * weights[:, None, :-1]).sum(dim=-1)
            distance_penalty = weights[:, -1:] * distances.log1p().to(raw_scores.dtype)
            history_scores = preference_scores - distance_penalty
        return scores, self.category_head(root), history_scores
