# RainBalance

**RainBalance** is a meteorological-regime-aware framework for GNSS-PWV-based precipitation nowcasting under **dual imbalance**, where precipitation time series are dominated by excessive zero values while rare and extreme rainfall events are severely underrepresented.

RainBalance learns a continuous latent evolution space for zero-inflated precipitation sequences, helping forecasting models better capture transitions from non-rainfall states to rare and extreme precipitation events.

> Paper: **[Title to be added]**  
> Venue: **[Conference / Journal to be added]**

---

## Overview

Precipitation nowcasting is challenging because rainfall observations often exhibit two types of imbalance at the same time:

1. **Zero-value dominance**: most timestamps correspond to no rainfall.
2. **Extreme-event scarcity**: heavy precipitation events are rare but highly important.

This dual imbalance makes standard forecasting models biased toward frequent non-rainfall states and less effective at predicting rare and high-impact precipitation events. RainBalance addresses this problem by introducing a latent rebalancing framework for GNSS-PWV-based precipitation forecasting.

---

## Key Contributions

- **Dual-Imbalance Time-Series Forecasting**  
  We identify and formalize a forecasting setting where the target distribution is simultaneously dominated by excessive zeros and scarce extreme events. This setting goes beyond conventional magnitude-based imbalance and introduces unique challenges for reliable temporal representation learning.

- **RainBalance: Regime-Aware Latent Rebalancing**  
  We propose RainBalance, a meteorological-regime-aware framework that transforms sparse, zero-inflated precipitation labels into a continuous latent evolution space. This design helps forecasting models capture rare state transitions from non-rainfall to precipitation and extreme rainfall.

- **Model-Agnostic Integration**  
  RainBalance can be integrated with different time-series forecasting backbones, improving their ability to forecast rare and extreme events without requiring major architectural changes.

- **Comprehensive Evaluation**  
  We evaluate RainBalance across multiple GNSS stations and global precipitation datasets under diverse climatic conditions, demonstrating improvements in accuracy, rare-event detection, and cross-region generalization.

---

## Repository Structure

The current repository is organized as follows:

```text
RainBalance/
├── data/                 # Dataset files or symbolic links
├── exp/                  # Experiment pipeline, training, validation, and testing logic
├── layers/               # Neural network layers and reusable model components
├── models/               # Forecasting backbones and RainBalance model definitions
├── scripts/              # Running scripts for training and evaluation
├── utils/                # Utility functions, metrics, data processing, and helper modules
├── main_zero_vae.py      # Main entry point for RainBalance / zero-VAE experiments
└── README.md
```

A typical workflow starts from `main_zero_vae.py`, which loads the experiment configuration, initializes the model, and calls the corresponding training or evaluation logic in `exp/`.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/RainBalance.git
cd RainBalance
```

### 2. Create a virtual environment

Using `conda`:

```bash
conda create -n rainbalance python=3.9
conda activate rainbalance
```

Or using `venv`:

```bash
python -m venv rainbalance
source rainbalance/bin/activate
```

### 3. Install dependencies

If a `requirements.txt` file is provided:

```bash
pip install -r requirements.txt
```

Otherwise, install the commonly used dependencies manually:

```bash
pip install numpy pandas scipy scikit-learn matplotlib tqdm
pip install torch
```

Please adjust the dependency list according to your local environment and implementation.

---

## Data Preparation

Place the required GNSS-PWV and precipitation datasets under the `data/` directory.

A recommended structure is:

```text
data/
├── station_1/
│   ├── pwv.csv
│   └── precipitation.csv
├── station_2/
│   ├── pwv.csv
│   └── precipitation.csv
└── ...
```

Each file should contain timestamped observations. A typical format is:

```text
timestamp,pwv,precipitation
2020-01-01 00:00:00,32.15,0.00
2020-01-01 00:05:00,32.47,0.20
...
```

If your dataset uses a different format, please modify the data loading functions in `utils/` or the corresponding experiment files in `exp/`.

---

## Training

The main training entry is:

```bash
python main_zero_vae.py
```

If `main_zero_vae.py` supports command-line arguments, a typical training command may look like:

```bash
python main_zero_vae.py \
  --is_training 1 \
  --model RainBalance \
  --data_path data/ \
  --des experiment_1
```

You can also place frequently used commands in the `scripts/` directory, for example:

```bash
bash scripts/run_rainbalance.sh
```

> Please update the command-line arguments according to the actual parser in `main_zero_vae.py`.

---

## Evaluation

A typical evaluation command may look like:

```bash
python main_zero_vae.py \
  --is_training 0 \
  --model RainBalance \
  --data_path data/ \
  --checkpoints ./checkpoints/
```

Depending on the implementation, the evaluation results may be saved under `results/`, `test_results/`, or another output directory defined in the code.

Recommended evaluation metrics include:

- MAE
- RMSE
- CSI
- POD
- FAR
- F1-score
- Rare-event and extreme-event forecasting performance

---

## Main Components

### `main_zero_vae.py`

The main executable file for running RainBalance experiments. It is responsible for parsing arguments, setting up the experiment, and launching training or testing.

### `exp/`

Contains experiment-level logic, including training loops, validation, testing, checkpoint loading, and result saving.

### `models/`

Contains the main model architectures, including RainBalance modules and forecasting backbones.

### `layers/`

Contains reusable neural network layers used by models in `models/`.

### `utils/`

Contains utility functions such as data preprocessing, metric calculation, logging, early stopping, and other helper functions.

### `scripts/`

Contains shell scripts or command templates for running experiments.

### `data/`

Stores datasets or symbolic links to external dataset locations.

---

## Configuration

If your project uses command-line arguments, please check:

```bash
python main_zero_vae.py --help
```

Commonly used options may include:

```text
--is_training      Whether to train or evaluate the model
--model            Model name
--data_path        Path to the dataset
--seq_len          Input sequence length
--pred_len         Prediction length
--batch_size       Batch size
--learning_rate    Learning rate
--train_epochs     Number of training epochs
--checkpoints      Path for saving or loading checkpoints
```

Please update this section according to the actual arguments in your implementation.

---

## Results

Experimental results will be added after publication.

| Dataset | Backbone | MAE ↓ | RMSE ↓ | CSI ↑ | F1 ↑ |
|---|---:|---:|---:|---:|---:|
| Dataset-1 | Baseline | - | - | - | - |
| Dataset-1 | RainBalance + Baseline | - | - | - | - |
| Dataset-2 | Baseline | - | - | - | - |
| Dataset-2 | RainBalance + Baseline | - | - | - | - |

---

## Reproducibility

To make experiments reproducible, we recommend reporting:

- Dataset name and station list
- Train / validation / test split
- Input sequence length
- Forecast horizon
- Precipitation thresholds
- Forecasting backbone
- Random seed
- Hardware environment

If supported by the code, set a fixed random seed when running experiments.

---

## Citation

If you find this repository useful, please cite our work:

```bibtex
@article{zhang2026rainbalance,
  title={RainBalance: Alleviating Dual Imbalance in GNSS-based Precipitation Nowcasting via Continuous Probability Modeling},
  author={Zhang, Yifang and Xiong, Shengwu and Wang, Henan and Yin, Wenjie and Peng, Jiawang and Zhou, Duan and Zhang, Yuqiang and Zhou, Chen and Chen, Hua and Zhao, Qile and others},
  journal={arXiv preprint arXiv:2601.06137},
  year={2026}
}
```

Please update the citation after the paper is accepted or published.

---

## License

This project is released under the **MIT License**.

Please replace this section if your project uses a different license.

---

## Contact

For questions or issues, please open an issue in this repository or contact:

```text
<your-name>
<your-email>
```
