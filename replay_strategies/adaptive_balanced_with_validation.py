import math
from typing import Any, Dict

import numpy as np

from pyclad.strategies.replay.buffers.buffer import ReplayBuffer
from pyclad.strategies.replay.selection.selection import SelectionMethod
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping
import copy


class AdaptiveBalancedReplayBufferWithValidation(ReplayBuffer):
    def __init__(self, selection_method: SelectionMethod, max_size: int):
        self._selection_method = selection_method
        self._max_size = max_size
        self._train_max_size = max_size * 0.8
        self._val_max_size = max_size * 0.2
        self._train_buffers = []
        self._val_buffers = []

    def update(self, data: np.ndarray, **kwargs) -> None:
        train_data = data[: int(len(data) * 0.8)]
        val_data = data[int(len(data) * 0.8) :]
        train_seq = self.create_sequences(train_data, 25)
        val_seq = self.create_sequences(val_data, 25)
        train_weight = np.ones(len(train_seq))
        val_weight = np.ones(len(val_seq))
        self._train_buffers.append((train_seq, train_weight))
        self._val_buffers.append((val_seq, val_weight))

        # resize buffers
        new_single_train_buffer_size = math.floor(
            self._train_max_size / len(self._train_buffers)
        )
        self._train_buffers = [
            self._selection_method.select_by_number(
                buffer[0], new_single_train_buffer_size
            )
            for buffer in self._train_buffers
        ]

        new_single_val_buffer_size = math.floor(
            self._val_max_size / len(self._val_buffers)
        )
        self._val_buffers = [
            self._selection_method.select_by_number(
                buffer[0], new_single_val_buffer_size
            )
            for buffer in self._val_buffers
        ]

    def data(self) -> np.ndarray:
        if len(self._train_buffers) == 0:
            return np.array([]), np.array([])
        return np.concatenate(
            [buffer[0] for buffer in self._train_buffers]
        ), np.concatenate([buffer[1] for buffer in self._train_buffers])

    def validation_data(self) -> np.ndarray:
        if len(self._val_buffers) == 0:
            return None
        return np.concatenate([buffer[0] for buffer in self._val_buffers])

    def train_buffers(self) -> list:
        return self._train_buffers

    def name(self) -> str:
        return "AdaptiveBalancedReplayBuffer"

    def additional_info(self) -> Dict[str, Any]:
        return {
            "max_size": self._max_size,
            "selection_method": self._selection_method.name(),
            "current_size": len(self.data()),
        }

    def create_sequences(self, data: np.ndarray, step: int) -> np.ndarray:
        return (
            torch.Tensor(data.astype(np.float32))
            .unfold(0, 50, step)
            .permute(0, 2, 1)
            .numpy()
        )


class AdaptiveBalancedReplayBufferWithValidationGradientMatching(ReplayBuffer):
    def __init__(self, selection_method: SelectionMethod, max_size: int):
        self._selection_method = selection_method
        self._max_size = max_size
        self._train_max_size = max_size * 0.8
        self._val_max_size = max_size * 0.2
        self._train_buffers = []
        self._val_buffers = []

    def update(self, data: np.ndarray, model, **kwargs) -> None:
        train_data = data[: int(len(data) * 0.8)]
        val_data = data[int(len(data) * 0.8) :]
        train_seq = self.create_sequences(train_data, 25)
        train_weight = np.ones(len(train_seq))
        val_seq = self.create_sequences(val_data, 25)
        val_weight = np.ones(len(val_seq))
        self._train_buffers.append((train_seq, train_weight))
        self._val_buffers.append((val_seq, val_weight))

        # resize buffers
        new_single_train_buffer_size = math.floor(
            self._train_max_size / len(self._train_buffers)
        )
        self._train_buffers = [
            self._selection_method.select_by_number(
                buffer[0], new_single_train_buffer_size, model
            )
            for buffer in self._train_buffers
        ]

        new_single_val_buffer_size = math.floor(
            self._val_max_size / len(self._val_buffers)
        )
        self._val_buffers = [
            self._selection_method.select_by_number(
                buffer[0], new_single_val_buffer_size, model
            )
            for buffer in self._val_buffers
        ]

    def update_with_learing(self, data: np.ndarray, router, model, **kwargs) -> None:
        train_data = data[: int(len(data) * 0.8)]
        val_data = data[int(len(data) * 0.8) :]
        train_seq = self.create_sequences(train_data, 1)
        train_weight = np.ones(len(train_seq))
        val_seq = self.create_sequences(val_data, 1)
        val_weight = np.ones(len(val_seq))
        self._train_buffers.append((train_seq, train_weight))
        self._val_buffers.append((val_seq, val_weight))

        early_stop_callback = EarlyStopping(
            monitor="train_loss", patience=5, verbose=True, mode="min"
        )

        new_single_train_buffer_size = math.floor(
            self._train_max_size / len(self._train_buffers)
        )

        new_single_val_buffer_size = math.floor(
            self._val_max_size / len(self._val_buffers)
        )
        for i, (buffer, weight) in enumerate(self._train_buffers):
            router_copy = copy.deepcopy(router)
            router_copy.reset_parameters()

            with torch.no_grad():
                best_expert_indices = model.get_best_expert_for_data(
                    torch.Tensor(buffer.astype(np.float32))
                )

            dataset = torch.utils.data.TensorDataset(
                torch.Tensor(buffer.astype(np.float32)),
                best_expert_indices,
                torch.Tensor(weight.astype(np.float32)),
            )
            dataloader = torch.utils.data.DataLoader(
                dataset, batch_size=32, shuffle=True
            )

            trainer = pl.Trainer(
                callbacks=[early_stop_callback], max_epochs=50, accelerator="auto"
            )

            trainer.fit(router_copy, dataloader)

            self._train_buffers[i] = self._selection_method.select_by_number(
                buffer,
                new_single_train_buffer_size,
                router_copy,
                y=best_expert_indices.numpy(),
            )
            self._val_buffers[i] = self._selection_method.select_by_number(
                self._val_buffers[i][0],
                new_single_val_buffer_size,
                router_copy,
                y=best_expert_indices.numpy(),
            )

    def data(self) -> np.ndarray:
        if len(self._train_buffers) == 0:
            return np.array([]), np.array([])
        return np.concatenate(
            [buffer[0] for buffer in self._train_buffers]
        ), np.concatenate([buffer[1] for buffer in self._train_buffers])

    def validation_data(self) -> np.ndarray:
        if len(self._val_buffers) == 0:
            return None
        return np.concatenate([buffer[0] for buffer in self._val_buffers])

    def train_buffers(self) -> list:
        return self._train_buffers

    def name(self) -> str:
        return "AdaptiveBalancedReplayBuffer"

    def additional_info(self) -> Dict[str, Any]:
        return {
            "max_size": self._max_size,
            "selection_method": self._selection_method.name(),
            "current_size": len(self.data()),
        }

    def create_sequences(self, data: np.ndarray, step: int) -> np.ndarray:
        return (
            torch.Tensor(data.astype(np.float32))
            .unfold(0, 50, step)
            .permute(0, 2, 1)
            .numpy()
        )
