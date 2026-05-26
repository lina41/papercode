import torch
from torch import nn
from positional_encodings.torch_encodings import PositionalEncoding1D

class PositionalEncoding(nn.Module):
    """
    DoP-style Semantic Positional Encoding.
    Combines:
    1. Relative Temporal Position (1D PE)
    2. Time of Day (TOD) Embedding
    3. Day of Week (DOW) Embedding
    """

    def __init__(self, embed_dim, steps_per_day=288):
        super().__init__()
        self.embed_dim = embed_dim
        self.steps_per_day = steps_per_day
        
        # 1. Base Temporal PE
        self.pe1d = PositionalEncoding1D(embed_dim)
        
        # 2. Semantic Embeddings
        self.tod_pe = nn.Embedding(steps_per_day, embed_dim) 
        self.dow_pe = nn.Embedding(7, embed_dim)

    def get_temporal_pe(self, input_data):
        # input_data: [B, N, P, d]
        batch_size, num_nodes, num_patches, num_feat = input_data.shape
        # Apply 1D PE to the patch sequence
        pe = self.pe1d(input_data.view(batch_size * num_nodes, num_patches, num_feat))
        return pe.view(batch_size, num_nodes, num_patches, num_feat)

    def get_tod_pe(self, tod_data, patch_size):
        """
        tod_data: [B, N, 1, L_original] - Normalized 0~1
        """
        # Downsample to patch level (take the first time point of each patch)
        batch_size, num_nodes, _, num_points = tod_data.shape
        
        # Slice to get start time of each patch
        time_point = tod_data[:, :, :, ::patch_size].squeeze(-2) # [B, N, P]
        
        # Denormalize to indices (0 ~ steps_per_day-1)
        time_point = (time_point * self.steps_per_day).round().long()
        time_point = torch.clamp(time_point, 0, self.steps_per_day - 1)
        
        # 【关键点1】保持你刚才改好的，不要加 unsqueeze，确保维度对齐
        return self.tod_pe(time_point)

    def get_dow_pe(self, dow_data, patch_size):
        """
        dow_data: [B, N, 1, L_original] - Indices 0~6
        """
        time_point = dow_data[:, :, :, ::patch_size].squeeze(-2).long() # [B, N, P]
        return self.dow_pe(time_point)

    def forward(self, patches, history_data, patch_size):
        """
        Args:
            patches: [B, N, P, d] - The patch embeddings
            history_data: [B, N, C, L_total] - The original raw data
            patch_size: int
        """
        # 1. Temporal Position (基础位置编码，谁都要加)
        pe_temp = self.get_temporal_pe(patches)
        
        # 【关键点2】新增判断逻辑，解决 S-MAE 报错问题
        # 只有当输入数据的通道数 >= 3 时 (即 T-MAE)，才去读取 TOD/DOW
        if history_data.shape[2] >= 3:
            tod_data = history_data[:, :, [1], :] 
            dow_data = history_data[:, :, [2], :]
            
            pe_tod = self.get_tod_pe(tod_data, patch_size) # [B, N, P, d]
            pe_dow = self.get_dow_pe(dow_data, patch_size) # [B, N, P, d]
            
            # 3. Summation (流量Patch + 基础PE + 时刻PE + 星期PE)
            return patches + pe_temp + pe_tod + pe_dow
        
        else:
            # S-MAE 只有 1 个通道，只加基础 PE，避免越界，也避免加错噪声
            return patches + pe_temp