"""
Defines the LSTM autoencoder used for anomaly detection and is called in src/train.py to train the model

Documentation: https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html
"""

import torch
from torch import nn


class LSTMAutoencoder(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, latent_size: int, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.to_latent = nn.Linear(hidden_size, latent_size)
        self.from_latent = nn.Linear(latent_size, hidden_size)
        self.decoder = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.output = nn.Linear(hidden_size, input_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded_seq, _ = self.encoder(x)
        encoded_last = encoded_seq[:, -1, :]
        latent = self.to_latent(encoded_last)
        decoder_seed = self.from_latent(latent).unsqueeze(1).repeat(1, x.size(1), 1)
        decoded_seq, _ = self.decoder(decoder_seed)
        return self.output(decoded_seq)
