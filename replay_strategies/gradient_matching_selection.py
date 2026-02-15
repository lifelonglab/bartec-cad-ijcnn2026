import math
from typing import Any, Dict

import numpy as np
import torch

from pyclad.strategies.replay.selection.selection import SelectionMethod
from scipy.optimize import nnls
from sklearn.linear_model import LinearRegression


class GradientMatchingSelection(SelectionMethod):
    def __init__(self, seq_len: int = 50, step: int = 1):
        """
        Initialize Gradient Matching Coreset Selection Method.

        Args:
            seq_len: Length of sequences to create
            step: Step size for sequence creation
        """
        self.seq_len = seq_len
        self.step = step

    def _compute_gradients(self, sequences: np.ndarray, model, y) -> np.ndarray:
        """
        Compute gradients for each sequence using the model.

        Args:
            sequences: Input sequences (n_sequences x seq_len x n_features)
            model: The model to compute gradients with

        Returns:
            Array of gradients for each sequence
        """
        # Convert to torch tensor
        data_tensor = torch.FloatTensor(sequences)

        gradients = []
        was_training = model.training
        model.eval()

        for i in range(len(data_tensor)):
            sample = data_tensor[i : i + 1]

            # Forward pass
            if hasattr(model, "reconstruct"):
                output = model.reconstruct(sample)
            else:
                output = model(sample)

            # Compute loss (reconstruction error)
            if y is not None:
                target = torch.LongTensor([y[i]])
                loss_fn = torch.nn.CrossEntropyLoss()
                loss = loss_fn(output, target)
            else:
                loss = torch.mean((output - sample) ** 2)

            # Backward pass to get gradients
            model.zero_grad()
            loss.backward()

            # Collect gradients from all layers
            grad_vec = []
            for param in model.parameters():
                if param.grad is not None:
                    grad_vec.append(param.grad.view(-1).detach().cpu().numpy())

            if grad_vec:
                # Concatenate all gradients
                full_grad = np.concatenate(grad_vec)
                gradients.append(full_grad)
            else:
                raise ValueError("No gradients found for the model parameters.")

        # Restore training mode
        if was_training:
            model.train()

        return np.array(gradients)

    def _select_coreset_omp(
        self, data: np.ndarray, gradients: np.ndarray, k: int
    ) -> np.ndarray:
        """
        Select coreset using Orthogonal Matching Pursuit (OMP).

        OMP iteratively selects samples whose gradients best represent the
        gradient space, choosing samples that are most orthogonal to
        already selected ones while minimizing reconstruction error.

        Args:
            data: All available data
            gradients: Gradient vectors for each sample (n_samples x gradient_dim)
            k: Number of samples to select

        Returns:
            Selected subset of data
        """
        if len(data) <= k:
            return data

        n_samples = len(gradients)

        # Compute mean gradient of all data (target to approximate)
        target_gradient = np.sum(gradients, axis=0)

        selected_indices = []
        selected_gradients_list = np.empty((k, gradients.shape[1]))
        residual = target_gradient.copy()

        linear_reg = LinearRegression(positive=True, fit_intercept=False)

        # OMP iterations
        for iteration in range(k):

            # Compute inner products (correlations) with residual
            correlations = np.dot(gradients, residual)

            # Mask already selected indices
            # for idx in selected_indices:
            correlations[selected_indices] = -np.inf

            # Select sample with highest correlation to residual
            best_idx = np.argmax(correlations)
            selected_indices.append(best_idx)
            selected_gradients_list[iteration] = gradients[best_idx]

            selected_gradients = selected_gradients_list[: iteration + 1].T

            # weights = nnls(selected_gradients, target_gradient)[0]
            weights = linear_reg.fit(selected_gradients, target_gradient).coef_
            approximation = selected_gradients @ weights
            residual = target_gradient - approximation

            # Normalize residual
            residual_norm = np.linalg.norm(residual)
            print(f"Iteration {iteration + 1}, Residual Norm: {residual_norm:.4f}")
            if residual_norm > 1e-8:
                continue
            else:
                # Residual is too small, remaining selection can be random
                remaining = [i for i in range(n_samples) if i not in selected_indices]
                np.random.shuffle(remaining)
                selected_indices.extend(remaining[: k - len(selected_indices)])
                break

        # calculate findal weights
        selected_gradients = selected_gradients_list[: len(selected_indices)].T
        weights = nnls(selected_gradients, target_gradient)[0]

        return data[selected_indices], weights

    def select_by_number(
        self, sequences: np.ndarray, number_of_sequences: int, model=None, y=None
    ) -> np.ndarray:
        """
        Select a specific number of sequences using Orthogonal Matching Pursuit.

        Args:
            sequences: Input sequences
            number_of_sequences: Number of sequences to select
            model: Model for computing gradients (required)

        Returns:
            Selected sequences
        """

        if len(sequences) == 0:
            return sequences

        # Limit to available sequences
        sequence_amount = min(number_of_sequences, len(sequences))

        if sequence_amount >= len(sequences):
            np.random.shuffle(sequences)
            return sequences, np.ones(len(sequences))

        # Compute gradients using model
        if model is None:
            raise ValueError("Model is required for gradient-based selection")

        gradients = self._compute_gradients(sequences, model, y)

        # Select using OMP
        selected_sequences, weights = self._select_coreset_omp(
            sequences, gradients, sequence_amount
        )

        return selected_sequences, weights

    def select(
        self, sequences: np.ndarray, precent: int = 0.1, model=None, y=None
    ) -> np.ndarray:
        raise NotImplementedError("Use select_by_number instead.")

    def name(self) -> str:
        return "GradientMatchingCoresetOMP"
