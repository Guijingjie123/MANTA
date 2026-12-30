# MANTA

MANTA predicts drug-target affinity by combining molecular and protein embeddings with evidence from similar drugs and proteins. We evaluate it on Davis and KIBA under cold-drug, cold-protein, scaffold, and UMAP splits.

## Installation

Use Python 3.10 and run the following command from the repository root.

```sh
python -m pip install -r requirements.txt
```

## Data

The raw Davis and KIBA tables are in `data/raw/`. To summarize the archived results without training, use the following command.

```sh
python summarize.py --reference
```

## Training

Training requires the separate `MANTA-inputs.zip` archive. Extract it at the repository root to populate `data/davis/` and `data/kiba/` with indexed tables, fixed group assignments, and features. The raw tables alone do not include these inputs.

Run a one-epoch check, then train MANTA on one six-fold split.

```sh
python train.py --model MANTA --dataset davis --split cold_drug6 --seed 42 --smoke
python train.py --model MANTA --dataset davis --split cold_drug6 --seed 42
```

To train MANTA and all four ablations across both datasets, four splits, and three seeds, use the following commands.

```sh
python train.py
python summarize.py
```

The full summary requires all 720 folds. Metrics and predictions are saved in `results/`.
