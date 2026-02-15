import torch
from torch import nn
from pytorch_lightning.utilities.types import OptimizerLRScheduler
import pytorch_lightning as pl
from models.xLSTM import xLSTM

from models.time_series_cnn import TimeSeriesCNN


class BARTEC_XLSTM(pl.LightningModule):
    def __init__(
        self,
        feats,
        hidden_dim,
        pred_len,
        num_layers,
        lr: float = 1e-3,
    ) -> None:
        super().__init__()
        self.K = 0

        self.pred_len = pred_len
        self.feats = feats
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lr = lr

        self.xlstm_encoders = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        xLSTM(
                            input_size=feats if i == 0 else hidden_dim,
                            hidden_size=hidden_dim,
                            seq_len=pred_len,
                        )
                        for i in range(num_layers)
                    ]
                )
                for _ in range(self.K)
            ]
        )
        self.xlstm_decoders = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        xLSTM(
                            input_size=feats if i == 0 else hidden_dim,
                            hidden_size=hidden_dim,
                            seq_len=pred_len,
                        )
                        for i in range(num_layers)
                    ]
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

        self.expert_usage = {0: 0}

        self.router = TimeSeriesCNN(feats)

    def forward(self, x, train=False):

        cur_batch_size = x.shape[0]
        cur_seq_len = x.shape[1]
        if train:
            expert_index = (len(self.xlstm_encoders) - 1) * torch.ones(
                cur_batch_size, dtype=torch.long
            ).to(
                self.device
            )  # shape : (B,)
        else:
            gate_weights = self.router(x)  # shape: (B,K)
            expert_index = torch.argmax(gate_weights, dim=1)

        expert_outputs = torch.zeros(
            cur_batch_size, len(self.xlstm_decoders), cur_seq_len, self.feats
        ).to(self.device)

        for i in range(self.K):
            if i not in expert_index:
                continue
            expert_output, _ = self.run_expert(x, i)
            expert_outputs[:, i] = expert_output

        gate_weights = nn.functional.one_hot(
            expert_index, num_classes=len(self.xlstm_decoders)
        ).float()  # shape: (B,K)

        gate_weights = gate_weights.unsqueeze(-1).unsqueeze(-1)  # shape: (B,K,1,1)
        expert_outputs = expert_outputs * gate_weights  # shape: (B,K,S,F)

        expert_outputs = torch.sum(expert_outputs, dim=1)
        return expert_outputs

    def run_expert(self, x, expert_idx):
        xlstm_encoder = self.xlstm_encoders[expert_idx]
        xlstm_decoder = self.xlstm_decoders[expert_idx]
        relu = self.relus[expert_idx]
        fc = self.fcs[expert_idx]

        xlstm_encoder_states = [None] * self.num_layers
        for i in range(self.num_layers):
            _, xlstm_encoder_states[i] = xlstm_encoder[i](x)

        decoder_input = torch.zeros(x.shape[0], x.shape[1], self.feats).to(self.device)

        for i in range(self.num_layers):
            xlstm_decoder_input, xlstm_encoder_states[i] = xlstm_decoder[i](
                decoder_input, xlstm_encoder_states[i]
            )

        xlstm_decoder_input = relu(xlstm_decoder_input)
        decoder_output = fc(xlstm_decoder_input)
        expert_latent = xlstm_encoder_states[0]["slstm_state"].mean(0)
        return decoder_output, expert_latent

    def add_expert(self):
        self.K += 1
        self.xlstm_encoders.append(
            nn.ModuleList(
                [
                    xLSTM(
                        input_size=self.feats if i == 0 else self.hidden_dim,
                        hidden_size=self.hidden_dim,
                        seq_len=self.pred_len,
                    )
                    for i in range(self.num_layers)
                ]
            )
        )
        self.xlstm_decoders.append(
            nn.ModuleList(
                [
                    xLSTM(
                        input_size=self.feats if i == 0 else self.hidden_dim,
                        hidden_size=self.hidden_dim,
                        seq_len=self.pred_len,
                    )
                    for i in range(self.num_layers)
                ]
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
        x = batch[0]
        x_hat = self(x, train=True)

        recon_loss = self.train_loss(x_hat, x)

        loss = recon_loss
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
        # Ensure all xLSTM modules are in training mode
        for encoder_layers in self.xlstm_encoders:
            for layer in encoder_layers:
                layer.train()
        for decoder_layers in self.xlstm_decoders:
            for layer in decoder_layers:
                layer.train()

        x, y, weights = batch
        cur_batch_size = x.shape[0]
        cur_seq_len = x.shape[1]
        gate_weights = self.router(x)  # shape: (B,K)

        # run for every expert and weight outputs
        expert_outputs = torch.zeros(
            cur_batch_size, self.K, cur_seq_len, self.feats
        ).to(self.device)
        with torch.no_grad():
            for i in range(self.K):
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

    def validation_step(self, batch, batch_idx):
        x = batch[0]
        x_hat = self(x, train=False)
        loss = self.val_loss(x_hat, x)
        self.log("val_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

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
                cur_batch_size, len(self.xlstm_decoders), cur_seq_len, self.feats
            ).to(self.device)
            with torch.no_grad():
                for i in range(len(self.xlstm_decoders)):
                    expert_outputs[:, i], _ = self.run_expert(data, i)

            recon_errors = torch.mean(
                (expert_outputs - data.unsqueeze(1)) ** 2, dim=(2, 3)
            )  # shape: (B,K)
            batch_min_errors_index = torch.argmin(recon_errors, dim=1)  # shape: (B,)
            min_errors_index[:cur_batch_size] = batch_min_errors_index  # shape: (B,)

        return min_errors_index

    def on_test_start(self) -> None:
        self.test_outputs = []

    def test_step(self, batch, batch_idx):
        x = batch[0]
        x_hat = self(x, train=False)
        self.test_outputs.append(((x - x_hat) ** 2).cpu().numpy().mean(axis=2))

    def test_step(self, batch, batch_idx):
        x = batch[0]

        streams = [torch.cuda.Stream(device=self.device) for _ in range(self.K)]
        results = [None] * self.K

        for i in range(self.K):
            with torch.cuda.stream(streams[i]):
                results[i], _ = self.run_expert(x, i)

        torch.cuda.synchronize()  # wait for all streams to finish
        expert_outputs = torch.stack(results, dim=1)

        best_expert_indices = torch.argmin(
            torch.mean((expert_outputs - x.unsqueeze(1)) ** 2, dim=(2, 3)), dim=1
        )  # shape: (B,)

        idx = best_expert_indices.view(-1, 1, 1, 1)  # (B,1,1,1)
        idx = idx.expand(-1, 1, expert_outputs.size(2), expert_outputs.size(3))

        output = torch.gather(expert_outputs, dim=1, index=idx).squeeze(1)

        self.test_outputs.append(((x - output) ** 2).cpu().numpy().mean(axis=2))

    def configure_optimizers(self) -> OptimizerLRScheduler:
        return torch.optim.Adam(self.parameters(), lr=self.lr)
