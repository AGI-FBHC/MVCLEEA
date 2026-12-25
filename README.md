# MVCLEEA

### Multi-View Hierarchical Contrastive Representation Learning for Enzyme Function Prediction

MVCLEEA combines **ESM-2 semantic features**, **PSSM evolutionary profiles**, and **one-hot residue identities** to predict Enzyme Commission (EC) numbers from protein sequences. Global-token cross-view attention and adaptive gated fusion integrate the three views. Hierarchical multilabel contrastive learning shapes a functional embedding space, and KNN-HPM assigns complete EC annotations.

This repository includes the current method implementation, feature-extraction code, and three external evaluation datasets from the manuscript.

[Framework](#framework) | [Experiments](#experiments) | [Installation](#installation) | [Datasets](#datasets) | [Usage](#usage)

## Framework

<p align="center">
  <a href="docs/assets/mvcleea_framework.png"><img src="docs/assets/mvcleea_framework.png" alt="MVCLEEA framework" width="100%"></a>
</p>

*Figure 1. Hierarchical enzyme function prediction framework of MVCLEEA.*

- **MVFI** initializes the ESM-2 semantic, PSSM evolutionary, and one-hot residue views.
- **VSFE** encodes the three views into 256-dimensional representations.
- **GTCAM** uses a learnable global-token query to aggregate a consensus representation through multi-head cross-view attention.
- **AGFM** computes per-protein softmax weights for the semantic, evolutionary, residue, and consensus representations, layer-normalizes their weighted sum, and projects it to a 128-dimensional embedding. The main configuration uses five epochs of uniform-fusion warmup and a `0.1x` learning rate for the fusion gate, with no ESM passthrough residual.
- **KNN-HPM** retrieves the `K = 10` nearest reference proteins by cosine similarity, filters to positive-similarity neighbors with known EC annotations, performs L1-L4 hierarchical prefix voting, and applies dual-gate selection to output complete EC labels.

See the [method outline](docs/METHOD.md) for the learning objective.

## Experiments

### Hierarchical prediction

<p align="center">
  <a href="docs/assets/mvcleea_hierarchical.svg"><img src="docs/assets/mvcleea_hierarchical.svg" alt="Hierarchical prediction on New-392, Price-149, and New-815" width="100%"></a>
</p>

*Figure 2. Hierarchical prediction performance of MVCLEEA and nine baseline methods on New-392, Price-149, and New-815.*

The manuscript reports Level 4 Precision / Recall / F1 scores of **0.647 / 0.759 / 0.652** on New-392, **0.590 / 0.605 / 0.568** on Price-149, and **0.739 / 0.792 / 0.747** on New-815. Metrics use category-frequency-weighted averaging.

### Feature ablation

<p align="center">
  <a href="docs/assets/mvcleea_feature_ablation.svg"><img src="docs/assets/mvcleea_feature_ablation.svg" alt="Single-view, two-view, and full MVCLEEA feature ablations" width="100%"></a>
</p>

*Figure 3. Feature ablation results on New-392, Price-149, and New-815 for seven view configurations: the three single views, their three pairwise combinations, and the complete three-view model.*

### Structural ablation

<p align="center">
  <a href="docs/assets/mvcleea_structural_ablation.svg"><img src="docs/assets/mvcleea_structural_ablation.svg" alt="Stepwise structural ablation of MVCLEEA" width="100%"></a>
</p>

*Figure 4. Stepwise model component ablation with padding mask (M), ESM-guided alignment (A), cross-view attention (C), and adaptive fusion (F). Bar-top labels report Level 4 F1 scores and incremental gains over the preceding configuration.*

### Parameter analysis

<p align="center">
  <a href="docs/assets/mvcleea_parameters.svg"><img src="docs/assets/mvcleea_parameters.svg" alt="Validation analysis of alignment weight, neighbor count, and voting threshold" width="100%"></a>
</p>

*Figure 7. Sensitivity analysis of the alignment-loss weight, number of neighbors, and vote threshold on New-392 around the validation-selected defaults `alpha = 0.1`, `K = 10`, and `threshold = 0.3`.*

All figures above are original images extracted from the manuscript. Click a figure to view it at full size.

## Installation

Reference environment: Python 3.10, PyTorch 2.5.1, CUDA 12.1, and NVIDIA RTX 3090. Commands use Bash and run from the repository root.

```bash
git clone https://github.com/AGI-FBHC/MVCLEEA.git
cd MVCLEEA
conda create -n mvcleea python=3.10 -y
conda activate mvcleea
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

ESM-2 extraction requires a CUDA GPU. PSSM extraction requires NCBI BLAST+ and a protein BLAST database; record their versions for reproducibility.

## Datasets

- [New-392](data/datasets/new.csv): 392 proteins, 177 complete EC categories.
- [Price-149](data/datasets/price.csv): 149 proteins, 56 complete EC categories.
- [New-815](data/datasets/new-815.csv): 815 proteins, 380 complete EC categories.

Files are TAB-separated with `Entry`, `EC number`, and `Sequence` columns. Multiple EC labels use semicolons. See [dataset sources and checksums](data/README.md).

Prepare training and validation tables separately. The paper uses a 5% validation holdout for parameter selection and reserves the three external test sets for final evaluation.

## Usage

### Feature extraction

The three feature views have shapes `1280` (ESM-2), `1024 x 20` (PSSM), and `1024 x 21` (one-hot) per protein.

```bash
python src/extract_esm2.py --data_dir data/datasets --datasets new price new-815 --gpu 0
python src/extract_pssm.py --datasets new price new-815 \
  --psiblast /path/to/psiblast --blast_db /path/to/protein_database
python src/extract_onehot.py --datasets new price new-815
```

Outputs go to `data/features/`. Prepare the same features for your training table; detailed commands and ID-mapping conventions are in the [usage guide](docs/USAGE.md#feature-extraction).

### Train

Place your training table at `data/splits/train.csv` and copy the included test tables into the same directory:

```bash
mkdir -p data/splits
cp data/datasets/*.csv data/splits/
python src/train.py --train_data train --test_data new \
  --epochs 100 --batch_size 128 --gpu 0 --seed 42 \
  --gate_warmup_epochs 5 --gate_lr_scale 0.1 \
  --experiment_name mvcleea_seed42 --retrain
```

The script saves weights to `models/mvcleea_seed42.pth` and metrics to `results/mvcleea_seed42.json`.

### Evaluate

```bash
python src/train.py --train_data train --test_data new \
  --experiment_name mvcleea_seed42 --gpu 0
```

Use an existing checkpoint; the entry point starts training if it is missing. Change `--test_data` to `price` or `new-815` for the other datasets, preserving the result JSON between evaluations.

See the [usage guide](docs/USAGE.md) for workspace layout, paper-protocol notes, and ablation options. Training tables, generated features, checkpoints, and run outputs remain outside Git.

## Paper

**Multi-View Hierarchical Contrastive Representation Learning for Enzyme Function Prediction**

Jie Ge, Zhihao Liu, Haijun Shi, Guanjin Wang, Zhaohong Deng, Dongxing Gu, Wanmeng Mu, Hailong Yang, and Wenli Zhang.

We use ESM-2 for semantic features and acknowledge [CLEAN](https://github.com/tttianhao/CLEAN) and [MAPred](https://github.com/Rongdingyi/MAPred) for the benchmark data.
