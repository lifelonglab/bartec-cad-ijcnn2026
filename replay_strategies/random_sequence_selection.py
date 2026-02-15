import random

import numpy as np

from pyclad.strategies.replay.selection.selection import SelectionMethod
import torch
import math


class RandomSequenceSelection(SelectionMethod):
    def __init__(self, seq_len: int = 50, step: int = 1):
        self.seq_len = seq_len
        self.step = step

    def select(self, sequences: np.ndarray, percent: int = 0.1) -> np.ndarray:
        sequence_amount = int(len(sequences) * percent)
        step = max(1, len(sequences) // sequence_amount)
        selected_sequences = sequences[::step]
        np.random.shuffle(selected_sequences)
        return selected_sequences, np.ones(len(selected_sequences))

    def select_by_number(
        self, sequences: np.ndarray, number_of_sequences: int
    ) -> np.ndarray:
        sequence_amount = min(number_of_sequences, len(sequences))
        step = max(1, len(sequences) // sequence_amount)
        selected_sequences = sequences[::step]
        np.random.shuffle(selected_sequences)
        return selected_sequences, np.ones(len(selected_sequences))

    def name(self) -> str:
        return "RandomSelection"
