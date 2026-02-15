import numpy as np


def calculate_performance_degradation(metric_matrix) -> float:
    n_concepts = metric_matrix.shape[0]
    performance_degradation = 0.0
    for row in range(1, n_concepts):
        for col in range(0, n_concepts):
            best_result_so_far = np.max(metric_matrix[: row + 1, col])
            performance_degradation += metric_matrix[row, col] - best_result_so_far

    performance_degradation /= (n_concepts - 1) * n_concepts
    return performance_degradation
