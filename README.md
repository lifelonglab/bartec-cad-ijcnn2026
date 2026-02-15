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
