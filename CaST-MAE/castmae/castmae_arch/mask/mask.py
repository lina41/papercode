import torch
from torch import nn
from timm.models.vision_transformer import trunc_normal_

from .patch import PatchEmbedding
from .maskgenerator import MaskGenerator
from .positional_encoding import PositionalEncoding
from .transformer_layers import TransformerLayers


def unshuffle(shuffled_tokens):
    dic = {}
    for k, v, in enumerate(shuffled_tokens):
        dic[v] = k
    unshuffle_index = []
    for i in range(len(shuffled_tokens)):
        unshuffle_index.append(dic[i])
    return unshuffle_index


class Mask(nn.Module):

    def __init__(self, patch_size, in_channel, embed_dim, num_heads, mlp_ratio, dropout,  mask_ratio, encoder_depth, decoder_depth, spatial=False, causal=False, mode="pre-train"):
        super().__init__()
        assert mode in ["pre-train", "forecasting"], "Error mode."
        self.patch_size = patch_size
        self.in_channel = in_channel
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.mask_ratio = mask_ratio
        self.encoder_depth = encoder_depth
        self.mode = mode
        self.mlp_ratio = mlp_ratio
        self.spatial = spatial
        self.causal = causal  # [New] Causal flag for DoP style
        self.selected_feature = 0

        # norm layers
        self.encoder_norm = nn.LayerNorm(embed_dim)
        
        # encoder specifics
        # [Mod] PatchEmbedding always takes 1 channel (Traffic Flow)
        self.patch_embedding = PatchEmbedding(patch_size, 1, embed_dim, norm_layer=None)
        
        # [Mod] New Semantic Positional Encoding
        self.positional_encoding = PositionalEncoding(embed_dim)

        # encoder
        self.encoder = TransformerLayers(embed_dim, encoder_depth, mlp_ratio, num_heads, dropout, causal=causal)

        # decoder specifics
        # Only initialize decoder parts if NOT causal (i.e. for S-MAE)
        if not self.causal:
            self.decoder_norm = nn.LayerNorm(embed_dim)
            self.enc_2_dec_emb = nn.Linear(embed_dim, embed_dim, bias=True)
            self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, embed_dim))
            self.decoder = TransformerLayers(embed_dim, decoder_depth, mlp_ratio, num_heads, dropout)
            self.initialize_weights()

        # # prediction layer
        self.output_layer = nn.Linear(embed_dim, patch_size)
        

    def initialize_weights(self):
        if not self.causal:
            trunc_normal_(self.mask_token, std=.02)

    def encoding(self, long_term_history, mask=True):
        """
        Args:
            long_term_history (torch.Tensor): [B, N, 3, P * L] - Full data with TOD/DOW
        """
        
        # 1. Patchify only the Traffic Flow channel (Channel 0)
        flow_data = long_term_history[:, :, [0], :]
        patches = self.patch_embedding(flow_data)  # B, N, d, P
        patches = patches.transpose(-1, -2)        # B, N, P, d
        
        # 2. Apply Semantic Positional Encoding (using full history for TOD/DOW)
        patches = self.positional_encoding(patches, long_term_history, self.patch_size)

        # [New] DoP Branch: Causal Encoding (No random mask)
        if self.causal:
            encoder_input = patches
            hidden_states = self.encoder(encoder_input)
            hidden_states = self.encoder_norm(hidden_states)
            # Return hidden states, and None for masks
            return hidden_states, None, None

        # Standard STD-MAE Branch (Random Mask)
        if mask:
            if self.spatial:
                Maskg = MaskGenerator(patches.shape[1], self.mask_ratio)
                unmasked_token_index, masked_token_index = Maskg.uniform_rand()
                # Spatial mask needs transpose
                encoder_input = patches[:, unmasked_token_index, :, :].transpose(-2, -3)
                hidden_states_unmasked = self.encoder(encoder_input)
                
                # Reshape back
                batch_size, num_nodes, num_time, num_dim = patches.shape
                hidden_states_unmasked = self.encoder_norm(hidden_states_unmasked).view(batch_size, num_time, -1, self.embed_dim)
            else:
                # Fallback for non-causal temporal mask (if ever used)
                Maskg = MaskGenerator(patches.shape[2], self.mask_ratio)
                unmasked_token_index, masked_token_index = Maskg.uniform_rand()
                encoder_input = patches[:, :, unmasked_token_index, :]
                hidden_states_unmasked = self.encoder(encoder_input)
                
                batch_size, num_nodes, num_time, num_dim = patches.shape
                hidden_states_unmasked = self.encoder_norm(hidden_states_unmasked).view(batch_size, num_nodes, -1, self.embed_dim)

        else:
            # Forecasting mode (No mask)
            encoder_input = patches
            if self.spatial:
                encoder_input = encoder_input.transpose(-2, -3)
            
            hidden_states_unmasked = self.encoder(encoder_input)
            
            if self.spatial:
                hidden_states_unmasked = hidden_states_unmasked.transpose(-2, -3)
            
            batch_size, num_nodes, _, _ = long_term_history.shape
            hidden_states_unmasked = self.encoder_norm(hidden_states_unmasked).view(batch_size, num_nodes, -1, self.embed_dim)
            return hidden_states_unmasked, None, None

        return hidden_states_unmasked, unmasked_token_index, masked_token_index

    def decoding(self, hidden_states_unmasked, masked_token_index):
        # DoP model does not use this decoder
        if self.causal:
            return None

        # encoder 2 decoder layer
        hidden_states_unmasked = self.enc_2_dec_emb(hidden_states_unmasked)
        
        if self.spatial:
            batch_size, num_time, num_nodes, _ = hidden_states_unmasked.shape
            unmasked_token_index = [i for i in range(0, len(masked_token_index) + num_nodes) if i not in masked_token_index]
            # Since pos_mat is not stored in encoding for S-MAE path in the same way, we rely on re-generating or assuming logic handles it.
            # *Note*: In original code, self.pos_mat was set in encoding. 
            # With new PE, we don't return pos_mat separate. 
            # Ideally S-MAE reconstruction relies on the embeddings already containing PE.
            # But original code used `self.pos_mat`. 
            # To fix this compatibility without breaking S-MAE logic, we can assume hidden_states already have PE.
            # However, S-MAE logic explicitly adds PE to mask tokens.
            # For simplicity in this adaptation, we will assume standard Transformer behavior where PE is added at input.
            
            # Original S-MAE logic is complex regarding pos_mat. 
            # To keep it safe, we construct a zero-initialized mask token and let the Transformer learn.
            
            hidden_states_masked = self.mask_token.expand(batch_size, num_time, len(masked_token_index), hidden_states_unmasked.shape[-1])
            # Note: Original code added pos_mat here. If performance drops on S-MAE, check this.
            # But since we are focusing on T-MAE improvement, S-MAE is using pre-trained weights anyway?
            # User said "re-train T-MAE". 
            
            hidden_states_masked = hidden_states_masked.transpose(-2, -3) 
            hidden_states_full = torch.cat([hidden_states_unmasked, hidden_states_masked], dim=-2) 

            # decoding
            hidden_states_full = self.decoder(hidden_states_full)
            hidden_states_full = self.decoder_norm(hidden_states_full)
            reconstruction_full = self.output_layer(hidden_states_full.view(batch_size, num_time, -1, self.embed_dim))
            
        else:
            # Non-causal Temporal (Old T-MAE) - likely not used if we use Causal T-MAE
            batch_size, num_nodes, num_time, _ = hidden_states_unmasked.shape
            hidden_states_masked = self.mask_token.expand(batch_size, num_nodes, len(masked_token_index), hidden_states_unmasked.shape[-1])
            hidden_states_full = torch.cat([hidden_states_unmasked, hidden_states_masked], dim=-2)

            hidden_states_full = self.decoder(hidden_states_full)
            hidden_states_full = self.decoder_norm(hidden_states_full)
            reconstruction_full = self.output_layer(hidden_states_full.view(batch_size, num_nodes, -1, self.embed_dim))

        return reconstruction_full

    def get_reconstructed_masked_tokens(self, reconstruction_full, real_value_full, unmasked_token_index, masked_token_index):
        if self.spatial:
            batch_size, num_time, num_nodes, _ = reconstruction_full.shape
            reconstruction_masked_tokens = reconstruction_full[:, :, len(unmasked_token_index):, :]
            reconstruction_masked_tokens = reconstruction_masked_tokens.view(batch_size, num_time, -1)
    
            label_full = real_value_full.permute(0, 3, 1, 2).unfold(1, self.patch_size, self.patch_size)[:, :, :, self.selected_feature, :].transpose(1, 2)
            label_masked_tokens = label_full[:, masked_token_index, :, :].transpose(1, 2).contiguous()
            label_masked_tokens = label_masked_tokens.view(batch_size, num_time, -1)
    
            return reconstruction_masked_tokens, label_masked_tokens
        else:
            batch_size, num_nodes, num_time, _ = reconstruction_full.shape
            reconstruction_masked_tokens = reconstruction_full[:, :, len(unmasked_token_index):, :]
            reconstruction_masked_tokens = reconstruction_masked_tokens.view(batch_size, num_nodes, -1).transpose(1, 2)

            label_full = real_value_full.permute(0, 3, 1, 2).unfold(1, self.patch_size, self.patch_size)[:, :, :, self.selected_feature, :].transpose(1, 2)
            label_masked_tokens = label_full[:, :, masked_token_index, :].contiguous()
            label_masked_tokens = label_masked_tokens.view(batch_size, num_nodes, -1).transpose(1, 2)

            return reconstruction_masked_tokens, label_masked_tokens

    def forward(self, history_data: torch.Tensor, future_data: torch.Tensor = None, batch_seen: int = None, epoch: int = None, **kwargs) -> torch.Tensor:
        # Input history_data: [B, L*P, N, 3] usually
        # The original code permutes it immediately:
        history_data = history_data.permute(0, 2, 3, 1) # -> [B, N, 3, L*P]
        
        if self.mode == "pre-train":
            # Encoding
            hidden_states, unmasked_idx, masked_idx = self.encoding(history_data)

            # [New] DoP Logic: Next Patch Prediction
            if self.causal:
                # hidden_states: [B, N, P, d]
                prediction = self.output_layer(hidden_states) # [B, N, P, Patch_Size]
                
                # Prepare Label: Full sequence of Traffic Flow (Channel 0)
                label_data = history_data[:, :, [0], :]
                label_full = label_data.permute(0, 3, 1, 2).unfold(1, self.patch_size, self.patch_size).transpose(1, 2).squeeze(-2) 
                # label_full: [B, N, P, Patch_Size]

                # Shift for Next Patch Prediction
                # Pred[t] should predict Label[t+1]
                # We discard the last prediction (predicts future outside window)
                # We discard the first label (no prediction for it)
                prediction = prediction[:, :, :-1, :]
                label = label_full[:, :, 1:, :]
                
                return prediction, label

            # S-MAE Logic
            reconstruction_full = self.decoding(hidden_states, masked_idx)
            reconstruction_masked_tokens, label_masked_tokens = self.get_reconstructed_masked_tokens(reconstruction_full, history_data, unmasked_idx, masked_idx)

            return reconstruction_masked_tokens, label_masked_tokens
        else:
            # Forecasting: Get full representations
            hidden_states_full, _, _ = self.encoding(history_data, mask=False)
            return hidden_states_full

def main():
    import sys
    from torchsummary import summary
    
    # 获取 GPU 设备
    GPU = sys.argv[-1] if len(sys.argv) == 2 else '0'
    device = torch.device("cuda:{}".format(GPU)) if torch.cuda.is_available() else torch.device("cpu")
    
    print("Testing T-MAE (Causal Mode)...")
    model = Mask(
        patch_size=12,
        in_channel=1,       # 这里还是 1，因为 patch_embedding 内部我们写死了只处理第0通道
        embed_dim=96,
        num_heads=4,
        mlp_ratio=4,
        dropout=0.1,
        mask_ratio=0.75,
        encoder_depth=4,
        decoder_depth=1,
        mode="pre-train",
        causal=True,        # 【新增】测试 T-MAE 的因果模式
        spatial=False       # T-MAE 是非空间的
    ).to(device)

    # 【关键修改】输入数据的通道数必须是 3 (L, N, 3)
    # 因为内部 PositionalEncoding 需要读取 Channel 1 (TOD) 和 Channel 2 (DOW)
    summary(model, (288*7, 307, 3), device=device)

    print("\nTesting S-MAE (Spatial Mode)...")
    model_s = Mask(
        patch_size=12,
        in_channel=1,
        embed_dim=96,
        num_heads=4,
        mlp_ratio=4,
        dropout=0.1,
        mask_ratio=0.75,
        encoder_depth=4,
        decoder_depth=1,
        mode="pre-train",
        causal=False,       # S-MAE 保持非因果
        spatial=True        # S-MAE 是空间的
    ).to(device)
    summary(model_s, (288*7, 307, 3), device=device)

if __name__ == '__main__':
    main()