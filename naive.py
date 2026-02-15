import numpy as np

from pyclad.models.model import Model
from pyclad.strategies.strategy import ConceptAwareStrategy, ConceptIncrementalStrategy
import torch


class NaiveStrategy(ConceptIncrementalStrategy, ConceptAwareStrategy):

    def __init__(self, model: Model):
        self._model = model

    def learn(self, data: np.ndarray, **kwargs) -> None:
        self._model.fit(create_sequences(data, seq_len=50, step=1))

    def predict(self, data: np.ndarray, **kwargs) -> (np.ndarray, np.ndarray):
        return self._model.predict(data)

    def name(self) -> str:
        return "Naive"


def create_sequences(data: np.ndarray, seq_len: int, step: int = 1) -> np.ndarray:
    return (
        torch.Tensor(data.astype(np.float32)).unfold(0, seq_len, step).permute(0, 2, 1)
    )
