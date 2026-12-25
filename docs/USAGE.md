# MVCLEEA usage

Run the commands below from the repository root. [Return to the README](../README.md).

## Installation

The reference software environment uses Python 3.10, PyTorch 2.5.1 with CUDA 12.1, NumPy 2.2.6, scikit-learn 1.7.2, and fair-esm 2.0.0. The paper experiments use an NVIDIA RTX 3090. The shell commands below assume Bash and run from the repository root.

```bash
git clone https://github.com/AGI-FBHC/MVCLEEA.git
cd MVCLEEA

conda create -n mvcleea python=3.10 -y
conda activate mvcleea

pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

PSSM extraction also requires an NCBI BLAST+ installation containing `psiblast` and a protein BLAST database. Supply both paths when running the extractor. The ESM-2 extraction script requires a CUDA GPU and downloads the pretrained model on first use.

## Datasets

| Dataset | Proteins | Complete EC categories | Included file |
|---|---:|---:|---|
| New-392 | 392 | 177 | [new.csv](../data/datasets/new.csv) |
| Price-149 | 149 | 56 | [price.csv](../data/datasets/price.csv) |
| New-815 | 815 | 380 | [new-815.csv](../data/datasets/new-815.csv) |

The `.csv` files are **TAB-separated**, with a header and three columns:

```text
Entry    EC number    Sequence
```

Multiple EC labels for a protein are separated by semicolons. Dataset provenance and SHA-256 checksums are listed in [data/README.md](../data/README.md).

The repository includes the three external test sets. Prepare training and validation tables separately. The manuscript starts from 227,362 proteins, removes 37 records overlapping the external test sets by protein ID or full-length sequence, and stratifies the remaining 227,325 proteins into 11,367 validation samples and 215,958 training samples.

### Prepare a local workspace

The training entry point reads both reference and test tables from `data/splits/`. Copy the included test sets there and add your training table as `train.csv`:

```bash
mkdir -p data/splits data/features/esm2 data/features/pssm data/features/onehot
mkdir -p models results
cp data/datasets/*.csv data/splits/
```

Use the same dataset stem in the table and feature filenames. For example, `train.csv` corresponds to `train_pssm.npy`, `train_onehot.npy`, and their ID mappings.

```text
data/
  datasets/                  # Included external test tables
  splits/                    # Local tables consumed by train.py
    train.csv
    new.csv
    price.csv
    new-815.csv
  features/                  # Generated locally
    esm2/<protein_id>.pt
    pssm/<dataset>_pssm.npy
    pssm/<dataset>_ids.pkl
    onehot/<dataset>_onehot.npy
    onehot/<dataset>_ids.pkl
```

Training tables, generated features, checkpoints, and run outputs remain outside Git. Use `--project_root /path/to/workspace` when these runtime directories are stored elsewhere.

## Feature extraction

| View | Feature per protein | Extraction |
|---|---|---|
| Semantic | `1280` | Frozen `esm2_t33_650M_UR50D`, layer 33; mean over real residues |
| Evolutionary | `1024 x 20` | PSI-BLAST substitution scores followed by sigmoid normalization |
| Residue identity | `1024 x 21` | 20 standard amino acids plus one channel for non-standard residues |

PSSM and one-hot arrays use `float32` and include a leading protein dimension: `(N, 1024, 20)` and `(N, 1024, 21)`, respectively. Their ID files record the row order. ESM-2 stores one tensor per protein ID.

The following commands extract features for the included test sets. After preparing `data/splits/train.csv`, run the same commands with `--data_dir data/splits --datasets train` to generate the training features.

### ESM-2

```bash
python src/extract_esm2.py \
  --data_dir data/datasets \
  --output_dir data/features/esm2 \
  --datasets new price new-815 \
  --batch_size 2 \
  --gpu 0
```

Mean pooling excludes BOS, EOS, and batch-padding tokens. The script reuses existing `<protein_id>.pt` files; use a separate output directory when changing the model or pooling procedure.

### PSSM

```bash
python src/extract_pssm.py \
  --data_dir data/datasets \
  --output_dir data/features/pssm \
  --datasets new price new-815 \
  --psiblast /path/to/psiblast \
  --blast_db /path/to/protein_database \
  --num_iterations 3 \
  --evalue 1e-3 \
  --max_length 1024 \
  --workers 4
```

Replace the executable and database paths with your installation. The script writes `<dataset>_pssm.npy` and `<dataset>_ids.pkl`, and raises an error if PSI-BLAST fails. Record the BLAST+ version, source database release, and database-building command when preparing an experiment.

The parser applies sigmoid to a zero-initialized score matrix, so unused rows can contain `0.5`. The model derives valid positions from the one-hot view and masks PSSM padding before encoding. Generate both views from the same sequences and keep their ID mappings aligned.

### One-hot

```bash
python src/extract_onehot.py \
  --data_dir data/datasets \
  --output_dir data/features/onehot \
  --datasets new price new-815 \
  --max_length 1024
```

Channels 0-19 follow `ACDEFGHIKLMNPQRSTVWY`; channel 20 represents non-standard residues. The script truncates sequences to 1024 positions, pads shorter sequences with zeros, and writes `<dataset>_onehot.npy` and `<dataset>_ids.pkl`.

## Training and evaluation

Prepare all three feature types for the training reference set and the selected test set before running the model. Reference proteins and their EC annotations are required for KNN evaluation as well as for training.

### Train a model

```bash
python src/train.py \
  --project_root . \
  --train_data train \
  --test_data new \
  --epochs 100 \
  --batch_size 128 \
  --lr 0.0005 \
  --gate_lr_scale 0.1 \
  --gate_warmup_epochs 5 \
  --knn_k 10 \
  --knn_tau 0.3 \
  --lambda_weight 0.1 \
  --relative_threshold 0.1 \
  --prefix_weights 0.1 0.2 0.3 \
  --alpha 0.1 \
  --seed 42 \
  --gpu 0 \
  --experiment_name mvcleea_train_seed42 \
  --retrain
```

The script evaluates the trained model at EC levels L1-L4 and saves:

- Model weights: `models/mvcleea_train_seed42.pth`
- Metrics and run settings: `results/mvcleea_train_seed42.json`

The main configuration uses five warmup epochs with fixed uniform fusion
weights (0.25 per view), then trains the gating network at `0.1x` the backbone
learning rate (`--gate_lr_scale 0.1`, giving `5e-5` for the gate when `--lr` is
`5e-4`). The fused representation is `LayerNorm(sum_v beta_v z_v)`, without an
ESM passthrough residual.

The training loop selects weights using the lowest training loss from the
dynamic post-warmup epochs. It does not create a validation partition or tune
hyperparameters automatically. To follow the paper protocol, prepare the
training/validation separation first, select settings using validation data,
and keep the external test sets for final evaluation.

### Evaluate saved weights

```bash
python src/train.py \
  --project_root . \
  --train_data train \
  --test_data new \
  --experiment_name mvcleea_train_seed42 \
  --gpu 0
```

This loads `models/mvcleea_train_seed42.pth` when the file exists. If the checkpoint is absent, the current entry point starts training automatically. Change `--test_data` to `price` or `new-815` to evaluate the other datasets. Each call writes to the same experiment-named JSON file; preserve it under a dataset-specific name before evaluating the next test set.

Evaluation uses the full KNN-HPM protocol. It retrieves `K = 10` cosine
neighbors (`--knn_k`), keeps only neighbors with positive similarity and
known EC annotations, and accumulates similarity-weighted votes for complete
EC labels and their deduplicated L1-L4 prefixes. Gate 1 uses
`V_4(e) >= tau` (`--knn_tau 0.3`). Gate 2 keeps candidates with relative path
score at least `--relative_threshold 0.1`, where the path score uses
`--lambda_weight 0.1` and `--prefix_weights 0.1 0.2 0.3`; support values are
floored at `1e-8`. If Gate 1 has no candidate but the candidate set is
nonempty, the highest raw complete-EC vote is returned.

`--seed` controls one training run; repeat training with distinct seeds and
experiment names to collect repeated-run statistics.

### Ablations

Use `--ablation` together with a distinct `--experiment_name` to select a variant:

| Group | Available values |
|---|---|
| Full model | `full` |
| Individual views | `esm_only`, `pssm_only`, `onehot_only` |
| View pairs | `pssm_esm2`, `esm_onehot`, `pssm_onehot` |
| Component removal | `no_mask`, `no_alignment`, `no_cross_attention`, `no_dynamic_fusion`, `no_pssm`, `no_onehot` |
| Supervision | `single_label`, `l4_only` |
| Stepwise structure | `struct_basic`, `struct_mask`, `struct_align`, `struct_attn` |

For example, append `--ablation no_cross_attention` and set `--experiment_name no_cross_attention_seed42` in the training command. Keep the data, seed, and remaining settings consistent across variants.

For feature-view ablations, `esm_onehot` aligns only the available OneHot
convolutional view to ESM-2, and `pssm_esm2` aligns only PSSM to ESM-2; both
retain `alpha = 0.1`. `esm_only`, `pssm_only`, `onehot_only`, and `pssm_onehot`
disable view alignment because no valid teacher-student pair remains.

## Repository structure

```text
MVCLEEA/
  README.md
  requirements.txt
  data/
    README.md
    datasets/{new,price,new-815}.csv
  docs/
    METHOD.md
    assets/mvcleea_framework.png
  src/
    components.py            # View encoders, attention, projection head
    train.py                 # Model, loss, training, and KNN evaluation
    extract_esm2.py
    extract_pssm.py
    extract_onehot.py
```
