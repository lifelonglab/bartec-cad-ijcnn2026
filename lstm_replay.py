import logging
from dataset import create_concepts, read_specific_dataset
import torch

from models.LSTMAD import LSTMADModule
from models.XLSTMAD import XLSTMADModule
from replay_strategies.replay import (
    ReplayEnhancedStrategy,
    ReplaySeprateStrategy,
)
from pyclad.metrics.continual.backward_transfer import BackwardTransfer
from pyclad.metrics.continual.average_continual import ContinualAverage
from pyclad.data.datasets.concepts_dataset import ConceptsDataset
from pyclad.metrics.base.roc_auc import RocAuc
from pyclad.metrics.continual.forward_transfer import ForwardTransfer
from pyclad.callbacks.evaluation.concept_metric_evaluation import ConceptMetricCallback
from pyclad.callbacks.evaluation.time_evaluation import TimeEvaluationCallback

from concept_agnostic import ConceptAgnosticScenario
from concept_aware import ConceptAwareScenario
import pathlib
from pyclad.output.json_writer import JsonOutputWriter
from replay_strategies.random_sequence_selection import RandomSequenceSelection
from replay_strategies.k_means_selection import KMeansSelection
from replay_strategies.adaptive_balanced_with_validation import (
    AdaptiveBalancedReplayBufferWithValidation,
    AdaptiveBalancedReplayBufferWithValidationGradientMatching,
)
from replay_strategies.gradient_matching_selection import (
    GradientMatchingSelection,
)
from metrics.pr_auc import PrAuc
from custom_time_callback import LastEvalTimeCallback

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
    train_concepts,
    test_concepts,
    model,
    epochs=5,
    output_file="output.json",
    replay_type="random_sequences",
    replay_seq_len=50,
):
    seq_len = 50  # if you change this you have to change something else also
    dataset_dict_for_train = read_specific_dataset(train_concepts)
    dataset_dict_for_test = read_specific_dataset(test_concepts)
    dataset_dict = {}
    train_concepts = []
    test_concepts = []
    train_data_len = 0
    for key in dataset_dict_for_train.keys():
        train_data, _, _ = dataset_dict_for_train[key]
        train_concepts.append(train_data)
        train_data_len += len(train_data) - seq_len + 1

    replay_buffer_size = int(0.1 * train_data_len)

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
        lstmad = XLSTMADModule(
            n_features,  # feats,
            64,  # hidden_dim,
            seq_len,  # pred_len,
            1,  # num_layers,
        )
    elif model == "BARTEC_LSTM":
        from models.BAETEC_LSTM import BARTEC_LSTM

        lstmad = BARTEC_LSTM(
            n_features,  # feats,
            64,  # hidden_dim,
            seq_len,  # pred_len,
            1,  # num_layers,
        )
    elif model == "BARTEC_XLSTM":
        from models.BARTEC_XLSTM import BARTEC_XLSTM

        lstmad = BARTEC_XLSTM(
            n_features,  # feats,
            64,  # hidden_dim,
            seq_len,  # pred_len,
            1,  # num_layers,
        )
    else:
        raise ValueError(f"Invalid model type")

    device = torch.device("cuda" if torch.cuda.is_available() else "mps")
    logger_filename = output_file[:-5] + "_logs"
    autoencoder = TemporalAutoencoder(
        module=lstmad,
        epochs=epochs,
        seq_len=seq_len,
        device=device,
        filename=logger_filename,
    )

    if replay_type == "random_sequences":
        selection_method = RandomSequenceSelection(seq_len=replay_seq_len, step=1)
        replay_buffer = AdaptiveBalancedReplayBufferWithValidation(
            selection_method, max_size=replay_buffer_size
        )
    elif replay_type == "k_means":
        selection_method = KMeansSelection(seq_len=replay_seq_len, step=1)
        replay_buffer = AdaptiveBalancedReplayBufferWithValidation(
            selection_method, max_size=replay_buffer_size
        )
    elif replay_type == "gradient_matching":
        selection_method = GradientMatchingSelection(seq_len=replay_seq_len, step=1)
        replay_buffer = AdaptiveBalancedReplayBufferWithValidationGradientMatching(
            selection_method, max_size=replay_buffer_size
        )
    else:
        raise ValueError("Invalid replay type. Supported types: random_sequences")

    callbacks = [
        ConceptMetricCallback(
            base_metric=PrAuc(),
            metrics=[ContinualAverage(), BackwardTransfer(), ForwardTransfer()],
        ),
        ConceptMetricCallback(
            base_metric=RocAuc(),
            metrics=[ContinualAverage(), BackwardTransfer(), ForwardTransfer()],
        ),
        LastEvalTimeCallback(),
        TimeEvaluationCallback(),
    ]

    # Execute the concept agnostic scenario
    if "aware" in model:
        strategy = ReplaySeprateStrategy(autoencoder, replay_buffer)
        scenario = ConceptAwareScenario(
            dataset=dataset, strategy=strategy, callbacks=callbacks
        )
    else:
        strategy = ReplayEnhancedStrategy(autoencoder, replay_buffer)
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
