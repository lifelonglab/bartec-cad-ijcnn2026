from sklearn.metrics import precision_recall_curve
from sklearn.metrics import auc
from pyclad.metrics.base.base_metric import BaseMetric


class PrAuc(BaseMetric):
    def compute(self, anomaly_scores, y_pred, y_true) -> float:
        precision, recall, _ = precision_recall_curve(
            y_true=y_true, y_score=anomaly_scores
        )
        pr_auc = auc(recall, precision)
        return pr_auc

    def name(self) -> str:
        return "PR-AUC"
