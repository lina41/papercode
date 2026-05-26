import math
import torch
from torch import nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer


class TransformerLayers(nn.Module):
    def __init__(self, hidden_dim, nlayers, mlp_ratio, num_heads=4, dropout=0.1, causal=False):
        super().__init__()
        self.d_model = hidden_dim
        self.causal = causal
        encoder_layers = TransformerEncoderLayer(hidden_dim, num_heads, hidden_dim*mlp_ratio, dropout)
        self.transformer_encoder = TransformerEncoder(encoder_layers, nlayers)

    def forward(self, src):
        B, N, L, D = src.shape
        src = src * math.sqrt(self.d_model)
        src = src.contiguous()
        src = src.view(B*N, L, D)
        src = src.transpose(0, 1) # [L, B*N, D]

        mask = None
        if self.causal:
            # Generate causal mask (Upper triangular matrix with -inf)
            mask = torch.triu(torch.ones(L, L) * float('-inf'), diagonal=1).to(src.device)

        output = self.transformer_encoder(src, mask=mask)
        output = output.transpose(0, 1).view(B, N, L, D)
        return output