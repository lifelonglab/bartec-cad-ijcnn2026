from typing import Dict
import tqdm, math
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from pytorch_lightning.utilities.types import OptimizerLRScheduler
import pytorch_lightning as pl


class LSTMADModule(pl.LightningModule):
    def __init__(
        self,
        # window_size,
        feats,
        hidden_dim,
        pred_len,
        num_layers,
        # batch_size,
        lr: float = 1e-3,
    ) -> None:
        super().__init__()
        self.pred_len = pred_len
        self.feats = feats
        self.lr = lr

        self.lstm_encoder = nn.LSTM(
            input_size=feats,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.lstm_decoder = nn.LSTM(
            input_size=feats,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )

        self.relu = nn.GELU()
        self.fc = nn.Linear(hidden_dim, feats)

        self.train_loss = nn.MSELoss(reduction="none")
        self.val_loss = nn.MSELoss()

    def forward(self, x):
        _, decoder_hidden = self.lstm_encoder(x)

        cur_batch_size = x.shape[0]
        cur_seq_len = x.shape[1]

        decoder_input = torch.zeros(cur_batch_size, cur_seq_len, self.feats).to(
            self.device
        )
        decoder_output, _ = self.lstm_decoder(decoder_input, decoder_hidden)
        decoder_output = self.relu(decoder_output)
        decoder_output = self.fc(decoder_output)

        return decoder_output

    def training_step(self, batch, batch_idx):
        (x, weights) = batch
        x_hat = self(x)
        loss = self.train_loss(x_hat, x)
        loss = loss.mean(dim=(1, 2))  # Mean over sequence length and features
        loss = (loss * weights).mean()
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x = batch[0]
        x_hat = self(x)
        loss = self.val_loss(x_hat, x)
        self.log("val_loss", loss, on_step=True, on_epoch=True, prog_bar=True)

    def on_test_start(self) -> None:
        self.test_outputs = []

    def test_step(self, batch, batch_idx):
        x = batch[0]
        x_hat = self(x)
        self.test_outputs.append(((x - x_hat) ** 2).cpu().numpy().mean(axis=2))

    def configure_optimizers(self) -> OptimizerLRScheduler:
        return optim.AdamW(self.parameters(), lr=self.lr)
