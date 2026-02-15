from typing import Dict
import tqdm, math
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from pytorch_lightning.utilities.types import OptimizerLRScheduler
import pytorch_lightning as pl
from models.xLSTM import xLSTM


class XLSTMADModule(pl.LightningModule):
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
        self.num_layers = num_layers

        self.xlstm_encoders = nn.ModuleList(
            [
                xLSTM(
                    input_size=feats if i == 0 else hidden_dim,
                    hidden_size=hidden_dim,
                    seq_len=pred_len,
                )
                for i in range(num_layers)
            ]
        )

        self.xlstm_decoders = nn.ModuleList(
            [
                xLSTM(
                    input_size=feats if i == 0 else hidden_dim,
                    hidden_size=hidden_dim,
                    seq_len=pred_len,
                )
                for i in range(num_layers)
            ]
        )

        self.relu = nn.GELU()
        self.fc = nn.Linear(64, feats)

        self.train_loss = nn.MSELoss(reduction="none")
        self.val_loss = nn.MSELoss()

    def forward(self, x):
        cur_batch_size = x.shape[0]
        cur_seq_len = x.shape[1]

        xlstm_encoder_states = [None] * self.num_layers
        for i in range(self.num_layers):
            x, xlstm_encoder_states[i] = self.xlstm_encoders[i](x)

        xlstm_decoder_input = torch.zeros(cur_batch_size, cur_seq_len, self.feats).to(
            self.device
        )

        for i in range(self.num_layers):
            xlstm_decoder_input, xlstm_encoder_states[i] = self.xlstm_decoders[i](
                xlstm_decoder_input, xlstm_encoder_states[i]
            )

        xlstm_decoder_input = self.relu(xlstm_decoder_input)
        xlstm_outputs = self.fc(xlstm_decoder_input)

        return xlstm_outputs

    def training_step(self, batch, batch_idx):
        x, weights = batch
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
        return loss

    def on_test_start(self) -> None:
        self.test_outputs = []

    def test_step(self, batch, batch_idx):
        x = batch[0]
        x_hat = self(x)
        self.test_outputs.append(((x - x_hat) ** 2).cpu().numpy().mean(axis=2))

    def configure_optimizers(self) -> OptimizerLRScheduler:
        return torch.optim.Adam(self.parameters(), lr=self.lr)
