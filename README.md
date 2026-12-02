# BARTEC: Replay-based Adaptive Routing for Time Series Continual Anomaly Detection

Code for the paper *BARTEC: Replay-based Adaptive Routing for Time Series Continual Anomaly Detection*, published at the International Joint Conference on Neural Networks (IJCNN) 2026 ([doi:10.1109/IJCNN69854.2026.11728411](https://doi.org/10.1109/IJCNN69854.2026.11728411)).

## Running Experiments

This project was designed for an HPC environment using `sbatch`.

To run an experiment:

```bash
python run_replay.py --experiment_num <n>
```

Where:

- `<n>` is the experiment index.
- The total number of experiments is:

```
number_of_datasets × number_of_models × number_of_replays × number_of_attempts
```

---

## Directories

- **`tirex_slstm`**  
  SLSTM model from the Tirex library.  
  - Added the ability to return layer state  
  - Improved parameter initialization for better stability  

- **`xlstm_mlstm`**  
  MLSTM model from the original XLSTM repository.  
  - Fixed in-place modification of `conv_state`  

- **`scenario_creation`**  
  Tools for creating experimental scenarios.

- **`metrics`**  
  Performance degradation calculations and other evaluation metrics.

- **`models`**  
  Model implementations.

---

## Citation

If you use this code or find our work useful, please cite:

```bibtex
@inproceedings{tempka2026bartec,
  title     = {{BARTEC}: Replay-based Adaptive Routing for Time Series Continual Anomaly Detection},
  author    = {Tempka, Bartlomiej and Corizzo, Roberto and Faber, Kamil},
  booktitle = {2026 International Joint Conference on Neural Networks (IJCNN)},
  year      = {2026},
  pages     = {1--8},
  doi       = {10.1109/IJCNN69854.2026.11728411}
}
```
