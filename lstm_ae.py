import logging
from dataset import create_concepts, read_specific_dataset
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

from metrics.pr_auc import PrAuc

logging.basicConfig(
    level=logging.DEBUG,
    handlers=[logging.FileHandler("debug.log")],
)
logging.basicConfig(
    level=logging.INFO,
    handlers=[logging.StreamHandler()],
)

from autoencoder import TemporalAutoencoder


def run_LSTM_autoencoder(
    train_concepts, test_concepts, model="LSTM", epochs=5, output_file="output.json"
):
    seq_len = 50  # if you change this you have to change something else also
    dataset_dict_for_train = read_specific_dataset(train_concepts)
    dataset_dict_for_test = read_specific_dataset(test_concepts)
    dataset_dict = {}
    train_concepts = []
    test_concepts = []
    for key in dataset_dict_for_train.keys():
        train_data, _, _ = dataset_dict_for_train[key]
        train_concepts.append(train_data)

    for key in dataset_dict_for_test.keys():
        _, test_data, test_labels = dataset_dict_for_test[key]
        dataset_dict[key] = (train_data, test_data, test_labels)
        test_concepts.append((test_data, test_labels))

    dataset_dict = {}
    for i in range(len(train_concepts)):
        dataset_dict[f"concept_{i}"] = (
            train_concepts[i],
            test_concepts[i][0],
            test_concepts[i][1],
        )

    n_features = dataset_dict[next(iter(dataset_dict))][0].shape[1]

    concept_dict = create_concepts(dataset_dict)

    test_concepts = []
    train_concepts = []

    for filename, (concept_train, concept_test) in concept_dict.items():
        test_concepts.append(concept_test)
        train_concepts.append(concept_train)

    dataset_str = train_concepts[0].name.split("_")[0]

    dataset = ConceptsDataset(
        name=f"{model}_on_{dataset_str}",
        train_concepts=train_concepts,
        test_concepts=test_concepts,
    )

    if model == "LSTM":
        lstmad = LSTMADModule(
            n_features,  # feats,
            64,  # hidden_dim,
            seq_len,  # pred_len,
            1,  # num_layers,
        )
    elif model == "XLSTM":
        from models.XLSTMAD import XLSTMADModule

        lstmad = XLSTMADModule(
            n_features,  # feats,
            64,  # hidden_dim,
            seq_len,  # pred_len,
            1,  # num_layers,
        )
    else:
        raise ValueError(f"Unknown model type: {model}")

    device = torch.device("cuda" if torch.cuda.is_available() else "mps")
    logger_filename = output_file[:-5] + "_logs"
    autoencoder = TemporalAutoencoder(
        module=lstmad,
        epochs=epochs,
        seq_len=seq_len,
        device=device,
        filename=logger_filename,
    )

    strategy = NaiveStrategy(autoencoder)
    callbacks = [
        ConceptMetricCallback(
            base_metric=RocAuc(),
            metrics=[ContinualAverage(), BackwardTransfer(), ForwardTransfer()],
        ),
        ConceptMetricCallback(
            base_metric=PrAuc(),
            metrics=[ContinualAverage(), BackwardTransfer(), ForwardTransfer()],
        ),
        TimeEvaluationCallback(),
    ]

    # Execute the concept agnostic scenario
    scenario = ConceptAgnosticScenario(
        dataset=dataset, strategy=strategy, callbacks=callbacks
    )

    print(f"Concept shape train: {dataset.train_concepts()[0].data.shape}")
    print(f"Concept shape test: {[c.data.shape for c in dataset.test_concepts()]}")
    scenario.run()

    # check the output path
    pathlib.Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    # Save the results
    output_writer = JsonOutputWriter(pathlib.Path(output_file))
    output_writer.write([autoencoder, dataset, strategy, *callbacks])

    print(f"Results saved to {output_file}")


# read arguments from command line
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="SMD", help="Dataset name")
    parser.add_argument(
        "--output", type=str, default="moe_lstm_output.json", help="Output file name"
    )
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs")
    parser.add_argument(
        "--tensor_cores", type=bool, default=False, help="Use tensor cores"
    )
    parser.add_argument(
        "--model", type=str, default="LSTM", help="Type of autoencoder model"
    )
    args = parser.parse_args()
    print(f"Running LSTM autoencoder on dataset: {args.dataset}")
    print(f"Using tensor cores: {args.tensor_cores}")
    if args.tensor_cores:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("medium")

    model = args.model
    if model not in ["LSTM", "XLSTM", "BARTEC_LSTM", "BARTEC_XLSTM"]:
        raise ValueError(f"Unknown model type: {model}")
    run_LSTM_autoencoder(
        ["MSL_id_4", "MSL_id_2", "MSL_id_11", "MSL_id_3", "MSL_id_5"],
        model=model,
        epochs=args.epochs,
        output_file=args.output,
    )
