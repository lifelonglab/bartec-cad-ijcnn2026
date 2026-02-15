import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset
import pytorch_lightning as pl
from pyclad.models.model import Model
from pytorch_lightning.callbacks import EarlyStopping
from pytorch_lightning.loggers import CSVLogger


class TemporalAutoencoder(Model):
    def __init__(
        self,
        module: nn.Module,
        lr: float = 1e-2,
        threshold: float = 0.5,
        epochs: int = 20,
        seq_len: int = 10,
        seq_step: int = 1,
        device: torch.device = torch.device("mps"),
        filename: str = None,
    ):
        self.module = module
        self.threshold = threshold
        self.epochs = epochs
        self.seq_len = seq_len
        self.seq_step = seq_step
        self.device = device
        self.logger = CSVLogger("csv_logs", name=filename) if filename else None
        self.trainer = None

    def fit(
        self, train_data: np.ndarray, validation_data: np.ndarray = None, weights=None
    ) -> None:
        train_data = train_data.to(self.device)
        if weights is not None:
            weights = torch.Tensor(weights).to(self.device)
        else:
            weights = torch.ones(len(train_data)).to(self.device)
        if len(train_data) % 32 == 1:
            train_data = train_data[:-1]  # to avoid batch size 1 due to mps bug
            weights = weights[:-1]
        train_dataset = TensorDataset(train_data, weights)
        train_dataloader = torch.utils.data.DataLoader(
            train_dataset, batch_size=32, shuffle=False
        )

        if validation_data is not None:
            validation_data = torch.Tensor(validation_data).to(self.device)
            val_dataset = TensorDataset(validation_data)
            if len(val_dataset) % 32 == 1:
                val_dataset = val_dataset[:-1]  # to avoid batch size 1 due to mps
            val_dataloader = torch.utils.data.DataLoader(
                val_dataset, batch_size=32, shuffle=False
            )

            early_stop_callback = EarlyStopping(
                monitor="val_loss", patience=5, verbose=True, mode="min"
            )
        else:
            early_stop_callback = EarlyStopping(
                monitor="train_loss", patience=5, verbose=True, mode="min"
            )

        self.trainer = pl.Trainer(
            callbacks=[early_stop_callback],
            max_epochs=self.epochs,
            accelerator=self.device.type,
            logger=self.logger,
        )
        if hasattr(self.module, "add_expert"):
            self.module.add_expert()  # initialize with one expert
            self.module.switch_training_mode("autoencoder")
        self.module.train()  # Ensure module is in training mode
        self.trainer.fit(
            self.module,
            train_dataloader,
            val_dataloaders=val_dataloader if validation_data is not None else None,
        )

    def fit_on_replay(self, replay_data: list[np.ndarray], weights=None) -> None:

        if replay_data is None:
            print("No replay data provided.")
            return

        self.module.switch_training_mode("router")
        per_concept_sequences = []
        per_concpet_weights = []
        concept_ids = []
        for i, concept_sequences in enumerate(replay_data):
            per_concept_sequences.append(torch.Tensor(concept_sequences))
            concept_ids.append(
                torch.full(
                    (len(concept_sequences),),
                    i,
                    dtype=torch.long,
                )
            )
        per_concept_sequences = torch.cat(per_concept_sequences).to(self.device)
        if weights is not None:
            for concept_weight in weights:
                per_concpet_weights.append(torch.Tensor(concept_weight))
            per_concpet_weights = torch.cat(per_concpet_weights).to(self.device)
        else:
            per_concpet_weights = torch.ones(len(per_concept_sequences)).to(self.device)

        self.module.to(self.device)  # this is needed!!!
        router_dataset = torch.utils.data.TensorDataset(
            per_concept_sequences,
            torch.cat(concept_ids).to(self.device),
            per_concpet_weights,
        )

        router_dataloader = torch.utils.data.DataLoader(
            router_dataset, batch_size=32, shuffle=True
        )
        early_stoping_router = EarlyStopping(
            monitor="train_loss", patience=5, verbose=True, mode="min"
        )
        router_trainer = pl.Trainer(
            callbacks=[early_stoping_router],
            max_epochs=self.epochs,
            accelerator=self.device.type,
            logger=self.logger,
        )
        self.module.train()  # Ensure module is in training mode
        router_trainer.fit(self.module, router_dataloader)

    def predict(self, data: np.ndarray) -> (np.ndarray, np.ndarray):
        self.module.to(self.device)  # this is needed!!!
        sequences = self.create_sequences(data, self.seq_len, self.seq_step).to(
            self.device
        )
        dataset = TensorDataset(sequences)
        if len(dataset) % 32 == 1:
            dataset = dataset[:-1]  # to avoid batch size 1 due to mps
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False)
        all_rec_errors = np.array([])

        trainer = pl.Trainer(
            accelerator=self.device.type,
        )
        trainer.test(self.module, dataloader)

        all_rec_errors = np.concatenate(self.module.test_outputs, axis=0)

        go_back_preds = self.go_back_to_original_shape(
            all_rec_errors, len(data), self.seq_step
        )

        binary_predictions = (go_back_preds > self.threshold).astype(int)
        return binary_predictions, go_back_preds

    @staticmethod
    def create_sequences(data: np.ndarray, seq_len: int, step: int = 1) -> np.ndarray:
        return (
            torch.Tensor(data.astype(np.float32))
            .unfold(0, seq_len, step)
            .permute(0, 2, 1)
        )

    @staticmethod
    def go_back_to_original_shape(
        predictions: np.ndarray, original_data_len: int, seq_step: int = 1
    ) -> np.ndarray:
        seq_len = predictions.shape[1]
        aggregated_preds = np.zeros((original_data_len))
        counts = np.zeros((original_data_len))
        print(f"Predictions shape: {predictions.shape}")

        for start_idx in range(0, original_data_len - seq_len, seq_step):
            end_idx = start_idx + seq_len
            aggregated_preds[start_idx:end_idx] += predictions[start_idx]
            counts[start_idx:end_idx] += 1

        # Avoid division by zero
        counts[counts == 0] = 1
        averaged_preds = aggregated_preds / counts
        return averaged_preds

    def name(self) -> str:
        return "TemporalAutoencoder"

    def additional_info(self):
        return {
            "threshold": self.threshold,
            # "encoder": str(self.module.encoder),
            # "decoder": str(self.module.decoder),
            "lr": self.module.lr,
            "epochs": self.epochs,
        }
