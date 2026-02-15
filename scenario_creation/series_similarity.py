import logging
from dataset import read_dataset, create_concepts
import torch

from models.LSTMAD import LSTMADModule
from naive import NaiveStrategy

from pyclad.metrics.continual.backward_transfer import BackwardTransfer
from pyclad.metrics.continual.average_continual import ContinualAverage
from pyclad.data.datasets.concepts_dataset import ConceptsDataset
from pyclad.metrics.base.roc_auc import RocAuc
from pyclad.metrics.continual.forward_transfer import ForwardTransfer
from pyclad.callbacks.evaluation.concept_metric_evaluation import ConceptMetricCallback
from pyclad.callbacks.evaluation.time_evaluation import TimeEvaluationCallback

from concept_agnostic import ConceptAgnosticScenario
import pathlib
from pyclad.output.json_writer import JsonOutputWriter
from models.XLSTMAD import XLSTMADModule

from autoencoder import TemporalAutoencoder

logging.basicConfig(
    level=logging.DEBUG,
    handlers=[logging.FileHandler("debug.log")],
)
logging.basicConfig(
    level=logging.INFO,
    handlers=[logging.StreamHandler()],
)


def get_dataset_similarity(dataset_name, concept_num, epochs=5, model_type="LSTM"):
    seq_len = 50
    dataset_dict = read_dataset(dataset_name)
    print(dataset_dict.keys())

    n_features = dataset_dict[next(iter(dataset_dict))][0].shape[1]

    concept_dict = create_concepts(dataset_dict)
    concept_dict = dict(sorted(concept_dict.items()))
    device = torch.device("cuda" if torch.cuda.is_available() else "mps")

    filename, (concept_train, _) = list(concept_dict.items())[concept_num]

    print(f"Training on concept: {filename}")
    if model_type == "XLSTM":
        lstmad = XLSTMADModule(
            n_features,  # feats,
            32,  # hidden_dim,
            seq_len,  # pred_len,
            1,  # num_layers,
        )
    elif model_type == "LSTM":
        lstmad = LSTMADModule(
            n_features,  # feats,
            32,  # hidden_dim,
            seq_len,  # pred_len,
            1,  # num_layers,
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    autoencoder = TemporalAutoencoder(
        module=lstmad,
        epochs=epochs,
        seq_len=seq_len,
        device=device,
    )

    strategy = NaiveStrategy(autoencoder)
    callbacks = [
        ConceptMetricCallback(
            base_metric=RocAuc(),
            metrics=[ContinualAverage(), BackwardTransfer(), ForwardTransfer()],
        ),
        TimeEvaluationCallback(),
    ]

    test_concepts = []
    for _, (_, concept_test) in concept_dict.items():
        test_concepts.append(concept_test)

    dataset = ConceptsDataset(
        name=f"Trained_on_{filename}",
        train_concepts=[concept_train],
        test_concepts=test_concepts,
    )

    scenario = ConceptAgnosticScenario(
        dataset=dataset, strategy=strategy, callbacks=callbacks
    )

    scenario.run()

    # Save the results
    pathlib.Path(f"dataset_similarity_{dataset_name}").mkdir(
        parents=True, exist_ok=True
    )
    output_writer = JsonOutputWriter(
        pathlib.Path(
            f"scenario_creation_{dataset_name}/{model_type}_trained_on_{filename}.json"
        )
    )
    output_writer.write([autoencoder, dataset, strategy, *callbacks])


import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dataset similarity evaluation")
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of epochs to train each autoencoder",
    )
    parser.add_argument(
        "--tensor_cores",
        type=bool,
        default=False,
        help="Use tensor cores if available",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="LSTM",
        help="Type of model to use: LSTM or XLSTM",
    )
    parser.add_argument(
        "--experiment_number",
        type=int,
        default=0,
    )

    args = parser.parse_args()

    if args.tensor_cores:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("medium")
    datasets = ["SMD"]
    experiments = {}
    i = 0
    for dataset in datasets:
        for concept_num in range(32):
            experiments[i] = (dataset, concept_num)
            i += 1

    dataset, concept_num = experiments[args.experiment_number]

    get_dataset_similarity(
        dataset,
        concept_num,
        epochs=args.epochs,
        model_type=args.model,
    )
