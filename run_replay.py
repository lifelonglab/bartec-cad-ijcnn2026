from lstm_replay import run_LSTM_autoencoder as run_LSTM_autoencoder_replay
from lstm_ae import run_LSTM_autoencoder as run_LSTM_autoencoder_base
import argparse
import torch
import itertools
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment_num", type=int, default=0, help="Experiment number"
    )
    parser.add_argument(
        "--tensor_cores", type=bool, default=False, help="Use tensor cores"
    )
    args = parser.parse_args()

    datasets = {
        "MSL": {
            "train_concepts": [
                "MSL_id_4",
                "MSL_id_2",
                "MSL_id_11",
                "MSL_id_3",
                "MSL_id_5",
            ],
            "test_concepts": [
                "MSL_id_4",
                "MSL_id_2",
                "MSL_id_11",
                "MSL_id_3",
                "MSL_id_5",
            ],
        },
        # "SMD": {
        #     "train_concepts": [
        #         "SMD_id_14",
        #         "SMD_id_2",
        #         "SMD_id_1",
        #         "SMD_id_16",
        #         "SMD_id_22",
        #     ],
        #     "test_concepts": [
        #         "SMD_id_14",
        #         "SMD_id_2",
        #         "SMD_id_1",
        #         "SMD_id_16",
        #         "SMD_id_22",
        #     ],
        # },
        # "SVDB": {
        #     "train_concepts": [
        #         "SVDB_id_25",
        #         "SVDB_id_7",
        #         "SVDB_id_11",
        #         "SVDB_id_14",
        #         "SVDB_id_18",
        #     ],
        #     "test_concepts": [
        #         "SVDB_id_25",
        #         "SVDB_id_7",
        #         "SVDB_id_11",
        #         "SVDB_id_14",
        #         "SVDB_id_18",
        #     ],
        # },
    }
    models = [
        "LSTM",
        "XLSTM",
        "BARTEC_LSTM",
        "BARTEC_XLSTM",
    ]
    replays = [
        None,
        "random_sequences",
        "gradient_matching",
        "k_means",
    ]
    attempts = range(1)

    parameter_combinations = list(
        itertools.product(
            datasets.items(),
            models,
            replays,
            attempts,
        )
    )
    if args.tensor_cores:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # torch.set_float32_matmul_precision('medium' | 'high')
        torch.set_float32_matmul_precision("medium")
    print(f"Total experiments: {len(parameter_combinations)}")
    experiment_num = args.experiment_num
    if experiment_num >= len(parameter_combinations):
        raise ValueError("Invalid experiment number")
    (
        (dataset_name, datasets_dict),
        model,
        replay_type,
        attempt,
    ) = parameter_combinations[experiment_num]
    output_file = Path(f"results/{model}_{dataset_name}_{attempt}_{replay_type}.json")
    if replay_type is None:
        output_file = Path(f"results/{model}_{dataset_name}_{attempt}_no_replay.json")
    print(f"Output file: {output_file}")
    if output_file.exists():
        print(f"Skipping experiment {experiment_num} since output file exists.")
        exit(0)
    train_concepts = datasets_dict["train_concepts"]
    test_concepts = datasets_dict["test_concepts"]
    if replay_type is None:
        print(
            f"Running experiment {experiment_num}: {dataset_name}, {model}, {replay_type}, attempt {attempt}"
        )
        if "aware" in model:
            print(
                f"Skipping experiment {experiment_num} since aware model without replay doesn't make sense."
            )
            exit(0)

        run_LSTM_autoencoder_base(
            train_concepts=train_concepts,
            test_concepts=test_concepts,
            epochs=1,
            output_file=f"results/{model}_{dataset_name}_{attempt}_no_replay.json",
            model=model,
        )
    else:
        run_LSTM_autoencoder_replay(
            train_concepts=train_concepts,
            test_concepts=test_concepts,
            epochs=1,
            output_file=f"results/{model}_{dataset_name}_{attempt}_{replay_type}.json",
            replay_type=replay_type,
            replay_seq_len=50,
            model=model,
        )
