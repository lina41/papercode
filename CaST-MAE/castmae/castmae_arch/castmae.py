import torch
from torch import nn

from .mask import Mask
from .graphwavenet import GraphWaveNet


class CaSTMAE(nn.Module):

    def __init__(self, dataset_name, pre_trained_tmae_path, pre_trained_smae_path, mask_args, backend_args):
        super().__init__()
        self.dataset_name = dataset_name
        self.pre_trained_tmae_path = pre_trained_tmae_path
        self.pre_trained_smae_path = pre_trained_smae_path
        
        tmae_args = mask_args.copy()
        tmae_args['spatial'] = False
        tmae_args['causal'] = True 
        self.tmae = Mask(**tmae_args)

        smae_args = mask_args.copy()
        smae_args['spatial'] = True
        smae_args['causal'] = False 
        self.smae = Mask(**smae_args)

        self.backend = GraphWaveNet(**backend_args)


    def load_pre_trained_model(self):
        checkpoint_dict = torch.load(self.pre_trained_tmae_path)
        self.tmae.load_state_dict(checkpoint_dict["model_state_dict"])
        
        checkpoint_dict = torch.load(self.pre_trained_smae_path)
        
        self.smae.load_state_dict(checkpoint_dict["model_state_dict"], strict=False) 
        
        self.smae.spatial=True
        
        for param in self.tmae.parameters():
            param.requires_grad = False
        for param in self.smae.parameters():
            param.requires_grad = False
            
    def forward(self, history_data: torch.Tensor, long_history_data: torch.Tensor, future_data: torch.Tensor, batch_seen: int, epoch: int, **kwargs) -> torch.Tensor:
        short_term_history = history_data   
        hidden_states_t = self.tmae(long_history_data) 
        
        hidden_states_s = self.smae(long_history_data[..., [0]]) 
        
        hidden_states = torch.cat((hidden_states_t, hidden_states_s), -1)
        
        out_len = 1
        hidden_states = hidden_states[:, :, -out_len, :]
        
        y_hat = self.backend(short_term_history, hidden_states=hidden_states).transpose(1, 2).unsqueeze(-1)

        return y_hat