# MANTA

Reproduce MANTA and the four Fig. 4 comparisons on Davis and KIBA.
The complete run covers 5 models × 2 datasets × 4 OOD protocols × 3 seeds × 6 folds.

## Quick start

Use a fresh Python 3.10 environment. Run these commands from the directory containing this file.
The paper used PyTorch 2.4.1 with CUDA 12.4. For a compatible NVIDIA GPU, install
PyTorch first with `python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu124`.

```sh
python -m pip install -r requirements.txt
python summarize.py --reference
python train.py --smoke --dataset davis --split cold_drug6 --seed 42
```

The reference command aggregates archived scores in reference.csv without training.
The smoke command runs all five models for one epoch on the first fold under smoke/.
Training selects CUDA when available and otherwise uses CPU. Hardware and numerical
library differences can affect optimization and early stopping.

## Two ways to prepare inputs

Training prepares missing files automatically. Use one of the commands below
to check all inputs before training. Choose a single route per checkout.

* GitHub alone — run `python prepare.py`. The first run writes 144 partition
  files to data/splits and 152 similarity files to data/matrices. Normalized
  Smith–Waterman runs on CPU with Numba and can take several minutes.
* GitHub with Zenodo — extract forzenodo beside forgithub and run
  `python prepare.py --data ../forzenodo/data`. Expect 18 split files reused per
  protocol and 76 matrices reused per dataset. Pass the same --data option
  to train.py or merge the Zenodo data directory into data/ before first use.
  Results stay in the code directory. No Zenodo download is required by the code.

```sh
python train.py --data ../forzenodo/data --smoke --dataset davis --split cold_drug6 --seed 42
python train.py --data ../forzenodo/data
python summarize.py
```

Both routes use the same output names. Use separate copies for independent
comparisons to prevent completed runs from being skipped. Missing files are
filled individually. An incompatible existing file raises an error. Run
one preparation process per cache. If using --rebuilt, changed ESM-2 vectors
create a separate ESM-2 similarity file.

## Full reproduction

```sh
python train.py
python summarize.py
```

For a smaller run, use e.g.
`python train.py --model MANTA No-mask --dataset kiba --split umap6 --seed 123`.
Use `python train.py --help` for all selections. Run only one process per selection.
Each model/dataset/protocol/seed starts a new random stream and processes folds in order.
Rerunning skips completed six-fold runs and restarts incomplete ones from fold 0.
The last validation improvement exceeding 1e-12 determines the saved checkpoint.
Training stops after 30 stale epochs or 120 epochs. Test labels are used for evaluation.

Under results/MODEL/DATASET/PROTOCOL/SEED, each fold contains best.pt,
metrics.json and test_predictions.csv.gz. Join predictions to the drug and protein
tables using drug_idx and protein_idx. For evidence models, predictions include
base scores, support counts, gate weights and per-view contributions on the original
target scale. The full summary requires all 720 folds. It averages six folds within
each seed, then reports mean and sample SD over seeds 42, 123 and 2026.
Overall OOD gives the four protocols equal weight within each seed.
Compare results/summary.csv with results/reference_summary.csv.

## Partition reconstruction

Each data/DATASET/groups.json stores the original zero-based group assigned to
each entity, indexed by protein_idx for cold_protein6 and drug_idx for cold_drug6,
scaffold6 and umap6. The UMAP assignments use the Davis clusters and the balanced
KIBA clusters. These fixed assignments retain the original clustering and tie breaks.
splits.py maps each measured pair to its entity group. For fold i, group i is test,
group (i+1) modulo 6 is validation and the other four groups are training.
Run `python splits.py` to prepare only the compact pair_id lists under data/splits/.
The reader accepts the full Zenodo CSVs and compact lists, verifies membership
and order, and uses the indexed pairs.csv for labels.
The release starts from the published group assignments and does not rerun clustering.

## Inputs and models

The indexed tables contain the benchmark SMILES, sequences and affinity labels
(Davis pKd and KIBA scores). The original benchmark mapping is retained, including
the known Davis d28 identity discrepancy between CID 4908365 and the assay profile
of JNJ-28312141. See the [benchmark source](https://staff.cs.utu.fi/~aatapa/data/DrugTarget/)
and [DeepDTA datasets](https://github.com/hkmztrk/DeepDTA/tree/master/data).

features.npz contains frozen 300-D [GIN](https://github.com/snap-stanford/pretrain-gnns)
and 320-D [ESM-2](https://huggingface.co/facebook/esm2_t6_8M_UR50D) embeddings,
RDKit descriptors,
amino acid and dipeptide frequencies, structural contact descriptors and quality features.
Rows follow the corresponding entity indices. Reproduction starts from these static
inputs by default.

The four shared views are Morgan and Murcko scaffold Tanimoto (radius 2,
2,048 bits), normalized Smith–Waterman (+2/-1/-1) and ESM-2 cosine mapped
to [0,1]. Each fold stores RDKit2D RBF, physchem cosine and structural
contact cosine matrices separately. Scalers use only unique train entities.
The preparation code checks the training entity indices and descriptor
identity before reusing these matrices. The raw descriptors are included.

## Rebuild both embeddings offline

The included [SNAP GIN](https://github.com/snap-stanford/pretrain-gnns/tree/8b20528a83b8869ce16451305b32c827258d19a3/chem/model_gin)
is **supervised.pth** (Hu et al., *Strategies for Pre-training Graph Neural Networks*,
ICLR 2020). We identified it by comparing all 9 local checkpoints with the
archived embeddings of 68 Davis and 2,111 KIBA drugs. See
[elementwise RMSE](pretrained_models/comparison.csv). Only this checkpoint matched
both sets within 1e-4 maximum absolute error. The extraction code uses RDKit
and native PyTorch, five GIN layers and mean pooling over final atom states.
The SNAP license is bundled under pretrained_models/pretrain-gnns/.

The bundled facebook/esm2_t6_8M_UR50D uses the final hidden layer. Sequences
are uppercased and right-truncated to 1,024 tokens including CLS and EOS.
The masked mean includes both special tokens and excludes right padding.
We checked all 442 Davis and 229 KIBA rows. The local CPU comparison used
PyTorch 2.15.0, RDKit 2026.09.1 and Transformers 4.57.6. The requirements
target the Python 3.10 training environment. Numerical differences are possible.

SHA-256 of the bundled weights

    supervised.pth     e4ebd9fecfab674966d7c67125b028c55a4e423fba3db4e6ecb18e027f17b080
    model.safetensors  24c5fa474c48f3b754b86efe752d5f189d2bcd88190fa2270fc92b2ef3034189

After installing PyTorch, run the following from this directory.

```sh
python -m pip install -r requirements-encoders.txt
python extract_embeddings.py
python train.py --rebuilt --smoke --dataset davis --split cold_drug6 --seed 42
python train.py --rebuilt
python summarize.py --rebuilt
```

Extraction runs on CPU and checks each array against the archived embeddings
before saving it under rebuilt/. An absolute error above 1e-4 stops extraction.
Training with --rebuilt uses the two new arrays and retains all other static
inputs and fixed groups. Read rebuilt/results/difference_from_reference.csv
for new minus archived means and sample SDs. Without --rebuilt, the equivalent
file is under results/. Small changes in embeddings may affect early stopping.

## Training protocol

Standardization uses training entities for descriptors and training pairs for
tokens, reliability features and targets. Each view selects up to 20 training
neighbors on Davis or 50 on KIBA. DDT and DTT use training affinities only,
excluding the query edge for training examples.

| Model | Experimental condition |
| --- | --- |
| MANTA | Seven views, support masking and bounded correction |
| Embedding-only | Independently trained base predictor |
| No-affinity-values | Zero token coordinates 0–5 and 10, and context 14–18 |
| No-mask | Disable the hard zero-support mask and retrain |
| Mean-only | Retain weighted mean and zero-support flag, zero all context |

Coordinates are zero-based. Feature ablations apply after scaling to all three subsets.

## 中文运行说明

在 Python 3.10 环境按上面的命令安装依赖。运行 `python summarize.py --reference`
可从论文归档的逐折指标重算表格。运行 `python train.py` 训练全部五组模型，
完成后运行 `python summarize.py` 汇总新结果。中断后重复原命令可跳过已完成的六折组。
只下载 GitHub 时，运行 `python prepare.py` 可提前还原固定划分并计算矩阵。
直接训练也会自动补齐所选范围的缺失文件。分组来自论文归档，不重新聚类。
同时下载 Zenodo 时，将两个文件夹并排放置，在 prepare.py 和 train.py 命令
后加 `--data ../forzenodo/data` 即可读取预计算文件。两条路径分别测试时
应使用两份独立代码目录，以免跳过已完成的训练。

如需从权重验证，按上方 Rebuild both embeddings offline 的命令执行。
提取脚本会在 CPU 上重新生成 GIN 和 ESM-2 特征并与原缓存逐项比对。
使用 `--rebuilt` 后，训练和汇总结果单独写入 `rebuilt/results/`。
差值表中每项为本次结果减论文归档值。其他静态描述符和相似度仍取自发布包。
