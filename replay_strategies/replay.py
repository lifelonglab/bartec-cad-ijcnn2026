from typing import Dict

import numpy as np

from pyclad.models.model import Model
from pyclad.strategies.replay.buffers.buffer import ReplayBuffer
from pyclad.strategies.strategy import (
    ConceptAgnosticStrategy,
    ConceptAwareStrategy,
    ConceptIncrementalStrategy,
)
import torch
from replay_strategies.adaptive_balanced_with_validation import (
    AdaptiveBalancedReplayBufferWithValidationGradientMatching,
)
from models.BAETEC_LSTM import BARTEC_LSTM
from models.BARTEC_XLSTM import BARTEC_XLSTM
import copy


class ReplayOnlyStrategy(ConceptIncrementalStrategy, ConceptAwareStrategy):
    def __init__(self, model: Model, buffer: ReplayBuffer):
        self._model = model
        self._buffer = buffer

    def learn(self, data: np.ndarray, **kwargs) -> None:
        print(f"Learning with data of shape: {data.shape}")
        self._buffer.update(data, **kwargs)
        if kwargs.get("concept_id") is not None:
            self._model.fit(
                self._buffer.multimodal_data(),
                self._buffer.get_concept_ids(),
                validation_data=self._buffer.multimodal_validation_data(),
            )
        else:
            self._model.fit(
                self._buffer.data(), validation_data=self._buffer.validation_data()
            )

    def predict(self, data: np.ndarray, **kwargs) -> (np.ndarray, np.ndarray):
        return self._model.predict(data, **kwargs)

    def name(self) -> str:
        return "ReplayOnly"

    def additional_info(self) -> Dict:
        return {"replay_buffer": self._buffer.info()}


class ReplayEnhancedStrategy(
    ConceptAgnosticStrategy, ConceptIncrementalStrategy, ConceptAwareStrategy
):
    def __init__(self, model: Model, buffer: ReplayBuffer):
        self._model = model
        self._buffer = buffer

    def learn(self, data: np.ndarray, **kwargs) -> None:
        sequences = create_sequences(data, seq_len=50, step=1)
        train_sequences = sequences[: int(0.8 * len(sequences))]
        train_seq_weights = np.ones(len(train_sequences))
        val_sequences = sequences[int(0.8 * len(sequences)) :]
        train_sequences = (
            torch.cat([train_sequences, torch.Tensor(self._buffer.data()[0])])
            if self._buffer.data() is not None
            else train_sequences
        )
        train_seq_weights = (
            np.concatenate([train_seq_weights, self._buffer.data()[1]])
            if self._buffer.data() is not None
            else train_seq_weights
        )
        val_sequences = (
            torch.cat([val_sequences, torch.Tensor(self._buffer.validation_data())])
            if self._buffer.validation_data() is not None
            else val_sequences
        )

        self._model.fit(
            train_sequences, validation_data=val_sequences, weights=train_seq_weights
        )
        if isinstance(
            self._buffer, AdaptiveBalancedReplayBufferWithValidationGradientMatching
        ):
            self._buffer.update(data, model=self._model.module)
        else:
            self._buffer.update(data)

    def predict(self, data: np.ndarray, **kwargs) -> (np.ndarray, np.ndarray):
        return self._model.predict(data)

    def name(self) -> str:
        return "ReplayEnhanced"

    def additional_info(self) -> Dict:
        return {"replay_buffer": self._buffer.info()}


class ReplaySeprateStrategy(
    ConceptAgnosticStrategy, ConceptIncrementalStrategy, ConceptAwareStrategy
):
    def __init__(self, model: Model, buffer: ReplayBuffer):
        self._model = model
        self._buffer = buffer

    def learn(self, data: np.ndarray, **kwargs) -> None:

        train_sequences = create_sequences(data, seq_len=50, step=1)

        # Train only on new data
        self._model.fit(train_sequences)

        if isinstance(
            self._buffer, AdaptiveBalancedReplayBufferWithValidationGradientMatching
        ):
            if isinstance(self._model.module, BARTEC_LSTM) or isinstance(
                self._model.module, BARTEC_XLSTM
            ):
                # learn router on whole data
                router = copy.deepcopy(self._model.module.router)
                router.reset_parameters()

                self._buffer.update_with_learing(
                    data, router, model=self._model.module, **kwargs
                )

            else:
                self._buffer.update(data, model=self._model.module, **kwargs)
        else:
            self._buffer.update(data, **kwargs)

        list_of_buffers = self._buffer.train_buffers()
        buffers = [buf[0] for buf in list_of_buffers]
        weights = [buf[1] for buf in list_of_buffers]
        self._model.fit_on_replay(buffers, weights=weights)

    def predict(self, data: np.ndarray, **kwargs) -> (np.ndarray, np.ndarray):
        return self._model.predict(data)

    def name(self) -> str:
        return "ReplaySeparate"

    def additional_info(self) -> Dict:
        return {"replay_buffer": self._buffer.info()}


def create_sequences(data: np.ndarray, seq_len: int, step: int = 1) -> np.ndarray:
    return (
        torch.Tensor(data.astype(np.float32)).unfold(0, seq_len, step).permute(0, 2, 1)
    )
