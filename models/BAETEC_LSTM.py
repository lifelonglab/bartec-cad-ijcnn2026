import torch
from torch import nn
from pytorch_lightning.utilities.types import OptimizerLRScheduler
import pytorch_lightning as pl

from models.time_series_cnn import TimeSeriesCNN


class BARTEC_LSTM(pl.LightningModule):
    def __init__(
        self,
        feats,
        hidden_dim,
        pred_len,
        num_layers,
        lr: float = 1e-3,
    ) -> None:
        super().__init__()
        self.pred_len = pred_len
        self.feats = feats
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lr = lr
        self.K = 0

        self.lstm_encoders = nn.ModuleList(
            [
                nn.LSTM(
                    input_size=self.feats,
                    hidden_size=self.hidden_dim,
                    num_layers=self.num_layers,
                    batch_first=True,
                )
                for _ in range(self.K)
            ]
        )
        self.lstm_decoders = nn.ModuleList(
            [
                nn.LSTM(
                    input_size=self.feats,
                    hidden_size=self.hidden_dim,
                    num_layers=self.num_layers,
                    batch_first=True,
                )
                for _ in range(self.K)
            ]
        )

        self.relus = nn.ModuleList([nn.GELU() for _ in range(self.K)])
        self.fcs = nn.ModuleList(
            [nn.Linear(self.hidden_dim, self.feats) for _ in range(self.K)]
        )

        self.train_loss = nn.MSELoss()
        self.val_loss = nn.MSELoss()

        # self.router = Router(feats, hidden_dim, lr=lr)
        self.router = TimeSeriesCNN(feats)

    def forward(self, x, train=False):
        cur_batch_size = x.shape[0]
        cur_seq_len = x.shape[1]
        if train:
            expert_index = (len(self.lstm_encoders) - 1) * torch.ones(
                cur_batch_size, dtype=torch.long
            ).to(
                self.device
            )  # shape : (B,)
        else:
            gate_weights = self.router(x)  # shape: (B,K)
            expert_index = torch.argmax(gate_weights, dim=1)  # shape: (B,)

        # run for every expert and weight outputs
        expert_outputs = torch.zeros(
            cur_batch_size, len(self.lstm_decoders), cur_seq_len, self.feats
        ).to(self.device)

        for i in range(len(self.lstm_decoders)):
            if i not in expert_index:
                continue
            expert_outputs[:, i], _ = self.run_expert(x, i)

        gate_weights = nn.functional.one_hot(
            expert_index, num_classes=len(self.lstm_decoders)
        ).float()  # shape: (B,K)

        gate_weights = gate_weights.unsqueeze(-1).unsqueeze(-1)  # shape: (B,K,1,1)
        expert_outputs = expert_outputs * gate_weights  # shape: (B,K,S,F)

        expert_outputs = torch.sum(expert_outputs, dim=1)
        return expert_outputs

    def run_expert(self, x, expert_idx):

        lstm_encoder = self.lstm_encoders[expert_idx]
        lstm_decoder = self.lstm_decoders[expert_idx]
        relu = self.relus[expert_idx]
        fc = self.fcs[expert_idx]

        _, expert_hidden = lstm_encoder(x)

        decoder_input = torch.zeros(x.shape[0], x.shape[1], self.feats).to(self.device)

        decoder_output, (expert_latent, _) = lstm_decoder(decoder_input, expert_hidden)
        decoder_output = relu(decoder_output)
        decoder_output = fc(decoder_output)

        return decoder_output, expert_hidden[0].squeeze(0)

    def add_expert(self):
        self.K += 1
        self.lstm_encoders.append(
            nn.LSTM(
                input_size=self.feats,
                hidden_size=self.hidden_dim,
                num_layers=self.num_layers,
                batch_first=True,
            )
        )
        self.lstm_decoders.append(
            nn.LSTM(
                input_size=self.feats,
                hidden_size=self.hidden_dim,
                num_layers=self.num_layers,
                batch_first=True,
            )
        )
        self.relus.append(nn.GELU())
        self.fcs.append(nn.Linear(self.hidden_dim, self.feats))
        self.router.add_expert()

    def training_step(self, batch, batch_idx):
        if self.training_mode == "autoencoder":
            return self.autoencoder_training_step(batch, batch_idx)
        elif self.training_mode == "router":
            return self.router_training_step(batch, batch_idx)
        else:
            raise ValueError("Invalid training mode")

    def autoencoder_training_step(self, batch, batch_idx):
        (x, weights) = batch
        x_hat = self(x, train=True)

        recon_loss = self.train_loss(x_hat, x)

        loss = (recon_loss * weights).mean()
        self.log_dict(
            {
                "recon_loss": recon_loss,
                "train_loss": loss,
            },
            on_step=True,
            on_epoch=True,
            prog_bar=True,
        )
        return loss

    def router_training_step(self, batch, batch_idx):
        # Ensure all LSTM modules are in training mode
        for encoder in self.lstm_encoders:
            encoder.train()
        for decoder in self.lstm_decoders:
            decoder.train()

        x, y, weights = batch
        cur_batch_size = x.shape[0]
        cur_seq_len = x.shape[1]
        gate_weights = self.router(x)  # shape: (B,K)

        # run for every expert and weight outputs
        expert_outputs = torch.zeros(
            cur_batch_size, len(self.lstm_decoders), cur_seq_len, self.feats
        ).to(self.device)
        with torch.no_grad():
            for i in range(len(self.lstm_decoders)):
                expert_outputs[:, i], _ = self.run_expert(x, i)

        recon_errors = torch.mean(
            (expert_outputs - x.unsqueeze(1)) ** 2, dim=(2, 3)
        )  # shape: (B,K)
        min_errors_index = torch.argmin(recon_errors, dim=1)  # shape: (B,)
        loss = nn.CrossEntropyLoss(reduction="none")(gate_weights, min_errors_index)
        loss = (loss * weights).mean()

        # loss = self.loss_fn(logits, y)
        self.log("train_loss", loss, on_step=False, on_epoch=True)
        return loss

    def switch_training_mode(self, mode: str):
        self.training_mode = mode

    def get_best_expert_for_data(self, data: torch.Tensor) -> torch.Tensor:
        dataset = torch.utils.data.TensorDataset(data)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False)
        min_errors_index = torch.zeros(len(data), dtype=torch.long).to(self.device)
        for data in dataloader:
            data = data[0]
            cur_batch_size = data.shape[0]
            cur_seq_len = data.shape[1]

            # run for every expert and weight outputs
            expert_outputs = torch.zeros(
                cur_batch_size, len(self.lstm_decoders), cur_seq_len, self.feats
            ).to(self.device)
            with torch.no_grad():
                for i in range(len(self.lstm_decoders)):
                    expert_outputs[:, i], _ = self.run_expert(data, i)

            recon_errors = torch.mean(
                (expert_outputs - data.unsqueeze(1)) ** 2, dim=(2, 3)
            )  # shape: (B,K)
            batch_min_errors_index = torch.argmin(recon_errors, dim=1)  # shape: (B,)
            min_errors_index[:cur_batch_size] = batch_min_errors_index  # shape: (B,)

        return min_errors_index

    def validation_step(self, batch, batch_idx):
        x = batch[0]
        x_hat = self(x, train=False)
        loss = self.val_loss(x_hat, x)
        self.log("val_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def on_test_start(self) -> None:
        self.test_outputs = []

    def test_step(self, batch, batch_idx):
        x = batch[0]
        x_hat = self(x, train=False)
        self.test_outputs.append(((x - x_hat) ** 2).cpu().numpy().mean(axis=2))

    def configure_optimizers(self) -> OptimizerLRScheduler:
        return torch.optim.Adam(self.parameters(), lr=self.lr)
