import torch
from torch import nn
from torch.nn import functional as F


class ResidualQuantizer(nn.Module):
    def __init__(self, input_width, width, num_codes=4):
        super().__init__()
        self.fusion_logits = nn.Parameter(torch.tensor([0.4, 0.2, 0.4]).log())
        self.encoder = nn.Sequential(nn.Linear(input_width, width), nn.GELU(), nn.Linear(width, width))
        self.decoder = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, input_width))
        self.codebooks = nn.Parameter(torch.empty(4, num_codes, width))
        nn.init.normal_(self.codebooks, std=0.05)

    def fuse(self, modalities, present):
        weights = self.fusion_logits.softmax(dim=0) * present
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return (modalities * weights.unsqueeze(-1)).sum(dim=1)

    @staticmethod
    def code_distances(points, codes):
        return (points[:, None, :] - codes[None, :, :]).square().sum(dim=-1)

    def forward(self, modalities, present, compute_loss=True):
        fused = self.fuse(modalities, present)
        residual = self.encoder(fused)
        latent = residual
        quantized_sum = torch.zeros_like(latent)
        ids, fitting_losses, balancing_losses = [], [], []
        for codebook in self.codebooks:
            distances = self.code_distances(residual, codebook)
            selected = distances.argmin(dim=-1)
            quantized = codebook[selected]
            ids.append(selected)
            if compute_loss:
                code_fit = F.mse_loss(quantized, residual.detach())
                commitment = F.mse_loss(residual, quantized.detach())
                fitting_losses.append(code_fit + 0.25 * commitment)
                hard = F.one_hot(selected, num_classes=len(codebook)).to(distances.dtype)
                soft = (-distances).softmax(dim=-1)
                usage = (hard + (soft - soft.detach())).mean(dim=0)
                balancing_losses.append((usage - 1 / len(codebook)).square().mean())
            quantized_sum = quantized_sum + quantized
            residual = residual - quantized.detach()
        if not compute_loss:
            return torch.stack(ids, dim=-1), None
        reconstruction_input = latent + (quantized_sum - latent).detach()
        reconstruction = F.mse_loss(self.decoder(reconstruction_input), fused.detach())
        loss = reconstruction + torch.stack(fitting_losses).mean() + torch.stack(balancing_losses).mean()
        return torch.stack(ids, dim=-1), loss
