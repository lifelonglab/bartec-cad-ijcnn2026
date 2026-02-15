import torch
from torch import nn
import pytorch_lightning as pl


class TimeSeriesCNN(pl.LightningModule):
    def __init__(self, feats):
        super().__init__()
        self.K = 0
        self.feats = feats
        self.model = nn.Sequential(
            nn.Conv1d(self.feats, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, self.K),
        )
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, x):
        x = x.permute(0, 2, 1)  # Change shape to (B, F, S) for Conv1d
        weights = self.model(x)
        return weights

    def add_expert(self):
        self.K += 1
        self.model[-1] = nn.Linear(64, self.K)
        for layer in self.model:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()

    def training_step(self, batch, batch_idx):
        x, y, weights = batch
        cur_batch_size = x.shape[0]
        cur_seq_len = x.shape[1]
        gate_weights = self(x)  # shape: (B,K)

        loss = nn.CrossEntropyLoss(reduction="none")(gate_weights, y)
        loss = (loss * weights).mean()
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1e-3)

    def reset_parameters(self):
        for layer in self.model:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
