import random

import numpy as np

from pyclad.strategies.replay.selection.selection import SelectionMethod
from pyclad.strategies.replay.buffers.buffer import ReplayBuffer
from sklearn.cluster import KMeans
from sktime.clustering.k_means import TimeSeriesKMeans
from sktime.distances import dtw_distance, euclidean_distance
import torch
import math


class KMeansSelection(SelectionMethod):
    def __init__(self, seq_len: int = 50, step: int = 1):
        self.seq_len = seq_len
        self.step = step

    def select(self, sequences: np.ndarray, percent: int = 0.1) -> np.ndarray:
        sequence_amount = int(len(sequences) * percent)

        sequences = np.array(sequences).transpose(
            0, 2, 1
        )  # shape for TimeSeriesKMeans (n_sequences, n_features, seq_len)

        n_clusters = min(sequence_amount, int(np.sqrt(len(sequences))))

        kmeans = TimeSeriesKMeans(
            n_clusters=n_clusters,
            metric="dtw",
            max_iter=25,
        )
        cluster_labels = kmeans.fit_predict(sequences)
        cluster_centers = kmeans.cluster_centers_

        distances = np.array(
            [
                # dtw_distance(sequences[i], cluster_centers[cluster_labels[i]])
                dtw_distance(sequences[i], cluster_centers[cluster_labels[i]])
                for i in range(len(sequences))
            ]
        )

        selected_indices = []
        cur_cluster = 0
        while len(selected_indices) < sequence_amount:
            # Get indices of sequences in this cluster
            cluster_indices = np.where(cluster_labels == cur_cluster)[0]

            if len(cluster_indices) == 0:
                cur_cluster = (cur_cluster + 1) % n_clusters
                continue

            # Select the sequence closest to center (most representative)
            cluster_distances = distances[cluster_indices]
            closest_idx = cluster_indices[np.argmin(cluster_distances)]

            if distances[closest_idx] == np.inf:
                cur_cluster = (cur_cluster + 1) % n_clusters
                continue

            selected_indices.append(closest_idx)

            # Remove selected sequence from consideration
            distances[closest_idx] = np.inf

            cur_cluster = (cur_cluster + 1) % n_clusters

        selected_sequences = [sequences[i] for i in selected_indices]

        selected_sequences = np.array(selected_sequences)
        selected_sequences = np.random.shuffle(selected_sequences)
        return selected_sequences, np.ones(len(selected_sequences))

    def select_by_number(
        self, sequences: np.ndarray, number_of_sequences: int
    ) -> np.ndarray:
        sequence_amount = min(number_of_sequences, len(sequences))

        sequences = np.array(sequences).transpose(
            0, 2, 1
        )  # shape for TimeSeriesKMeans (n_sequences, n_features, seq_len)

        n_clusters = min(sequence_amount, int(np.sqrt(len(sequences))))

        kmeans = TimeSeriesKMeans(
            n_clusters=n_clusters, metric="euclidean", verbose=True
        )
        cluster_labels = kmeans.fit_predict(sequences)
        cluster_centers = kmeans.cluster_centers_

        distances = np.array(
            [
                dtw_distance(sequences[i], cluster_centers[cluster_labels[i]])
                for i in range(len(sequences))
            ]
        )

        selected_indices = []
        cur_cluster = 0
        while len(selected_indices) < sequence_amount:
            # Get indices of sequences in this cluster
            cluster_indices = np.where(cluster_labels == cur_cluster)[0]

            if len(cluster_indices) == 0:
                cur_cluster = (cur_cluster + 1) % n_clusters
                continue

            # Select the sequence closest to center (most representative)
            cluster_distances = distances[cluster_indices]
            closest_idx = cluster_indices[np.argmin(cluster_distances)]

            if distances[closest_idx] == np.inf:
                cur_cluster = (cur_cluster + 1) % n_clusters
                continue

            selected_indices.append(closest_idx)

            # Remove selected sequence from consideration
            distances[closest_idx] = np.inf

            cur_cluster = (cur_cluster + 1) % n_clusters

        selected_sequences = [sequences[i] for i in selected_indices]

        selected_sequences = np.array(selected_sequences)
        selected_sequences = selected_sequences.transpose(
            0, 2, 1
        )  # back to (n_sequences, seq_len, n_features)
        np.random.shuffle(selected_sequences)
        return selected_sequences, np.ones(len(selected_sequences))

    def name(self) -> str:
        return "KMeansSelection"
