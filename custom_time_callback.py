import time
from collections import defaultdict
from typing import Any, Dict

from pyclad.callbacks.callback import Callback
from pyclad.data.concept import Concept
from pyclad.output.output_writer import InfoProvider
import torch


class LastEvalTimeCallback(Callback, InfoProvider):
    def __init__(self):
        self._time_by_concept = defaultdict(
            lambda: dict({"train_time": 0, "eval_time": 0})
        )
        self._train_start = 0
        self._eval_start = 0
        self._train_time_total = 0
        self._eval_time_total = 0
        self._counter = 0

    def before_evaluation(self, *args, **kwargs):
        self._counter += 1
        if self._counter > 20:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elif torch.mps.is_available():
                torch.mps.synchronize()
            self._eval_start = time.time()

    def after_evaluation(self, evaluated_concept: Concept, *args, **kwargs):
        if self._counter <= 20:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elif torch.mps.is_available():
            torch.mps.synchronize()
        eval_time = time.time() - self._eval_start
        self._eval_time_total = self._eval_time_total + eval_time
        self._time_by_concept[evaluated_concept.name]["eval_time"] += eval_time

    def info(self) -> Dict[str, Any]:
        return {
            "LastEvalTime": {
                "time_by_concept": self._time_by_concept,
                "train_time_total": self._train_time_total,
                "eval_time_total": self._eval_time_total,
            }
        }
