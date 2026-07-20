"""Two-layer BiLSTM baseline for VSL isolated sign recognition."""
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self, num_class=472, num_point=76, in_channels=3,
                 hidden_size=256, dropout=0.3, **kwargs):
        super().__init__()
        self.input_size = num_point * in_channels
        self.lstm = nn.LSTM(self.input_size, hidden_size, num_layers=2,
                            batch_first=True, bidirectional=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_class)

    def forward(self, x):
        if x.ndim == 5:  # [N,C,T,V,M] -> [N,T,C*V]
            x = x.squeeze(-1).permute(0, 2, 3, 1).flatten(2)
        if x.ndim != 3 or x.shape[-1] != self.input_size:
            raise ValueError(f"Expected [N,T,{self.input_size}], got {tuple(x.shape)}")
        sequence, _ = self.lstm(x)
        return self.fc(self.dropout(sequence.mean(dim=1)))
